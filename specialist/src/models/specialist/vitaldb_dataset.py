"""
vitaldb_dataset.py -- VitalDB arrhythmia VQA dataset (PPG / ECG)

Inputs:
  JSONL : {jsonl_dir}/{caseid}.jsonl  -> question, answer
  NPZ   : {npz_dir}/{id}.npz  -> signal (ppg/ecg), r_peaks

Example:
    from src.models.specialist.vitaldb_dataset import VitalDBArrhythmiaDataset, collate_fn_vitaldb, split_caseids
    from torch.utils.data import DataLoader

    train_ids, val_ids, test_ids = split_caseids(jsonl_dir, val_ratio=0.1, test_ratio=0.1)

    train_ds = VitalDBArrhythmiaDataset(caseids=train_ids)
    val_ds   = VitalDBArrhythmiaDataset(caseids=val_ids)
    test_ds  = VitalDBArrhythmiaDataset(caseids=test_ids)

    train_loader = DataLoader(train_ds, batch_size=4, collate_fn=collate_fn_vitaldb, shuffle=True)
"""

import os
import io
import json
import glob
import random
import numpy as np
import torch
from scipy.signal import find_peaks
from torch.utils.data import Dataset
from dataclasses import dataclass
from typing import List, Optional, Dict, Any


# -- on-the-fly waveform rendering ----------------------------------------------
# Render the signal plot on the fly and use it as the model input image (no pre-saved png).
# Keep the style identical to training -- do NOT change it: blue waveform + red peak dots.
_FIG = None   # persistent per-worker figure (reused to cut matplotlib overhead)


def render_signal(signal, peaks):
    """Build a PIL image from a 1D min-max-normalized signal and its peak indices."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import PIL.Image
    global _FIG
    if _FIG is None:
        _FIG = plt.figure(figsize=(8, 2), dpi=112)
    fig = _FIG; fig.clear(); ax = fig.add_subplot(111)
    ax.plot(signal, color='#4fa3e0', lw=1.0)
    if peaks:
        px = np.array(peaks, dtype=int); px = px[(px >= 0) & (px < len(signal))]
        if len(px):
            ax.scatter(px, signal[px], color='red', s=25, zorder=5)
    ax.set_xlim(0, len(signal) - 1); ax.set_ylim(-0.05, 1.1); ax.axis('off')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.02, facecolor='white')
    buf.seek(0)
    return PIL.Image.open(buf).convert('RGB')

# -- defaults ------------------------------------------------------------------
_HERE        = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, '..', '..', '..'))
JSONL_ROOT   = os.path.join(PROJECT_ROOT, 'outputs', 'llm_jsonl', 'windows')
NPZ_ROOT     = os.path.join(PROJECT_ROOT, 'data', 'vitaldb_datasets', 'series_data', 'windows')
FS           = 100   # Hz


def _detect_ecg_rpeaks(ecg_norm: np.ndarray) -> list:
    """Detect R-peaks on a min-max-normalized ECG. The stored r_peaks are PPG-derived and unsuitable for ECG."""
    try:
        x = ecg_norm - np.median(ecg_norm)
        sd = float(np.std(x))
        if sd < 1e-6:
            return []
        pk, _ = find_peaks(x, distance=int(0.3 * FS), prominence=sd * 1.0, height=0.2)
        return [int(p) for p in pk]
    except Exception:
        return []


# -- batch object --------------------------------------------------------------
@dataclass
class PPGBatch:
    """batch object expected by SpecialistCombinedModel.forward() / .generate()."""
    questions:      List[str]
    answers:        List[str]
    ori_timeseries: List[torch.Tensor]
    orig_lens:      List[int]
    r_peaks:        List[Optional[List[int]]]
    labels:         List[str] = None  # metadata.type (ground-truth label); evaluation only
    images:         List[Any] = None  # PIL images (None -> rendered on the fly)
    local_embeddings: Any = None      # stage1 encoder output (B, num_patches, d_proj); None -> run encoder
    features:       List[Any] = None  # CoT feature dicts; None -> extracted on the fly


# -- dataset -------------------------------------------------------------------
class VitalDBArrhythmiaDataset(Dataset):
    """VitalDB arrhythmia VQA dataset.

    Args:
        jsonl_dir:      directory of per-caseid JSONL files
        npz_dir:        directory of per-window NPZ signals
        caseids:        caseids to include (None -> all in jsonl_dir)
        max_per_caseid: max samples per caseid (None -> unlimited)
        classes:        filter by metadata.type (e.g. ["PVC", "PAC"])
        seed:           shuffle seed
    """

    def __init__(
        self,
        jsonl_dir:      str            = JSONL_ROOT,
        npz_dir:        str            = NPZ_ROOT,
        caseids:        Optional[List[int]] = None,
        max_per_caseid: Optional[int]  = None,
        classes:        Optional[List[str]] = None,
        seed:           int            = 42,
        channel:        str            = 'ppg',   # 'ppg' | 'ecg' -- which npz signal to use
        image_dir:      Optional[str]  = None,    # optional pre-rendered PNG dir ({id}.png)
        cache_dir:      Optional[str]  = None,    # optional cache (emb/{id}.npy, feat/{id}.json)
    ):
        self.npz_dir = npz_dir
        self.channel = channel
        self.image_dir = image_dir
        self.emb_dir  = os.path.join(cache_dir, 'emb')  if cache_dir else None
        self.feat_dir = os.path.join(cache_dir, 'feat') if cache_dir else None
        self.records: List[Dict[str, Any]] = []

        # target JSONL files
        if caseids is not None:
            jsonl_files = [
                os.path.join(jsonl_dir, f'{cid}.jsonl')
                for cid in sorted(caseids)
                if os.path.isfile(os.path.join(jsonl_dir, f'{cid}.jsonl'))
            ]
        else:
            jsonl_files = sorted(glob.glob(os.path.join(jsonl_dir, '*.jsonl')))

        target_classes = {c.lower() for c in classes} if classes else None

        for jsonl_path in jsonl_files:
            count = 0
            with open(jsonl_path, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if 'error' in rec:
                        continue
                    if not all(k in rec for k in ('id', 'question', 'answer')):
                        continue
                    # class filter
                    if target_classes:
                        rec_type = rec.get('metadata', {}).get('type', '').lower()
                        if rec_type not in target_classes:
                            continue
                    self.records.append(rec)
                    count += 1
                    if max_per_caseid is not None and count >= max_per_caseid:
                        break

        random.seed(seed)
        random.shuffle(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec       = self.records[idx]
        sample_id = rec['id']  # e.g. "1001_w0013"

        # load NPZ (selected channel + r_peaks)
        npz_path = os.path.join(self.npz_dir, f'{sample_id}.npz')
        try:
            npz    = np.load(npz_path)
            signal = npz[self.channel].astype(np.float32)   # 'ppg' or 'ecg'
            # min-max normalization (format expected by the model)
            sig_min, sig_max = float(signal.min()), float(signal.max())
            if sig_max > sig_min:
                signal = (signal - sig_min) / (sig_max - sig_min)
            if self.channel == 'ecg':
                # stored r_peaks are PPG peak positions (per-beat PAT) and misalign on ECG;
                # ECG needs R-peaks detected directly from the ECG signal.
                r_peaks = _detect_ecg_rpeaks(signal)
            else:
                # for PPG the npz r_peaks are the actual PPG peaks -> use as-is.
                r_peaks = npz['r_peaks'].tolist() if 'r_peaks' in npz else None
        except Exception:
            signal  = np.zeros(1000, dtype=np.float32)
            r_peaks = None

        # input image: load a pre-rendered png if present, else render from the signal on the fly.
        image = None
        if self.image_dir is not None:
            try:
                import PIL.Image
                image = PIL.Image.open(os.path.join(self.image_dir, f'{sample_id}.png')).convert('RGB')
                image.load()
            except Exception:
                image = None
        if image is None:
            try:
                image = render_signal(signal, r_peaks)
            except Exception:
                image = None

        # CoT feature: load from emb/feat cache if present, else None -> the model forward extracts it
        # on the fly (extract_ecg_features / extract_ppg_features by signal_type; see specialist.py).
        local_emb, feat = None, None
        if self.emb_dir is not None:
            try:
                local_emb = torch.from_numpy(np.load(os.path.join(self.emb_dir, f'{sample_id}.npy')).astype(np.float32))
            except Exception:
                local_emb = None
        if self.feat_dir is not None:
            try:
                feat = json.load(open(os.path.join(self.feat_dir, f'{sample_id}.json'), encoding='utf-8'))
            except Exception:
                feat = None

        return {
            'id':        sample_id,
            'question':  rec['question'],
            'answer':    rec['answer'],
            'signal':    torch.from_numpy(signal),
            'r_peaks':   r_peaks,
            'image':     image,
            'local_emb': local_emb,
            'feat':      feat,
            'metadata':  rec.get('metadata', {}),
        }


# -- collate fn ----------------------------------------------------------------
def collate_fn_vitaldb(batch: List[Dict[str, Any]]) -> PPGBatch:
    """DataLoader collate_fn -> PPGBatch."""
    imgs  = [b.get('image') for b in batch]
    embs  = [b.get('local_emb') for b in batch]
    feats = [b.get('feat') for b in batch]
    local_embeddings = None
    if all(e is not None for e in embs):
        try:
            local_embeddings = torch.stack(embs)   # (B, num_patches, d_proj)
        except Exception:
            local_embeddings = None
    return PPGBatch(
        questions      = [b['question'] for b in batch],
        answers        = [b['answer']   for b in batch],
        ori_timeseries = [b['signal']   for b in batch],
        orig_lens      = [int(b['signal'].shape[0]) for b in batch],
        r_peaks        = [b['r_peaks']  for b in batch],
        labels         = [b['metadata'].get('type', 'unknown') for b in batch],
        images         = imgs if any(im is not None for im in imgs) else None,
        local_embeddings = local_embeddings,
        features       = feats if any(f is not None for f in feats) else None,
    )


# -- train / val / test caseid split -------------------------------------------
def split_caseids(
    jsonl_dir:  str   = JSONL_ROOT,
    val_ratio:  float = 0.1,
    test_ratio: float = 0.1,
    seed:       int   = 42,
) -> tuple:
    """Split caseids in jsonl_dir into train / val / test.

    Returns:
        (train_ids, val_ids, test_ids), each List[int]

    Example:
        train_ids, val_ids, test_ids = split_caseids()
        train_ds = VitalDBArrhythmiaDataset(caseids=train_ids)
    """
    # prefer a fixed split file (label-aware, patient-level, window-balanced) if present
    fixed = os.path.join(PROJECT_ROOT, 'split_caseids.json')
    if os.path.isfile(fixed):
        with open(fixed, encoding='utf-8') as f:
            d = json.load(f)
        tr, va, te = d['train'], d['val'], d['test']
        print(f"[split_caseids] fixed split ({d.get('method','?')}): "
              f"train={len(tr)}, val={len(va)}, test={len(te)}")
        return tr, va, te

    all_ids = sorted({
        int(os.path.splitext(os.path.basename(p))[0])
        for p in glob.glob(os.path.join(jsonl_dir, '*.jsonl'))
    })
    random.seed(seed)
    random.shuffle(all_ids)

    n       = len(all_ids)
    n_test  = max(1, int(n * test_ratio))
    n_val   = max(1, int(n * val_ratio))
    n_train = n - n_val - n_test

    train_ids = all_ids[:n_train]
    val_ids   = all_ids[n_train:n_train + n_val]
    test_ids  = all_ids[n_train + n_val:]

    print(f"[split_caseids] total={n} -> train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    return train_ids, val_ids, test_ids
