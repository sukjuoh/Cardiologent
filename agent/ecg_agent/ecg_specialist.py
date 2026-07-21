"""Real ECG specialist: the fine-tuned stage-2 LLaVA-7B model.

Replaces the CSV mock — same contract as ``specialist.consult_specialist``:
one window id in, one free-text ``description`` out. The structured GT label is
returned SEPARATELY (``gt``) for benchmark scoring only; the graph must never
read it (the agent has to derive the class itself).

Preprocessing is delegated to the exact training dataset
(``VitalDBArrhythmiaDataset``) so the model sees byte-identical inputs to eval.
Generation uses the validated decoding config (greedy, min_new_tokens=100,
max_new_tokens=450) that fixed the premature-EOS truncation.

Descriptions are cached to disk (``ECG_SPEC_CACHE``) so the benchmark and repeated
agent runs do not re-invoke the 7B model.
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from typing import Dict, Optional

_REPO = os.environ.get("PPG_TRAIN_REPO", os.path.expanduser("~/cardiologent/specialist"))
_CKPT = os.environ.get("ECG_CKPT", os.path.join(_REPO, "saved_models/ecgLLM_llava_7B_best-v1.ckpt"))
_ENCODER = os.environ.get("ECG_ENCODER", os.path.join(_REPO, "saved_models/ecg_pretrained_07_03_07_32.ckpt"))
_CACHE = os.environ.get("ECG_SPEC_CACHE", os.path.join(_REPO, "ecg_specialist_cache.jsonl"))

_MODEL = None            # (exp,) singleton
_DATASETS: Dict[int, object] = {}
_DESC_CACHE: Optional[Dict[str, dict]] = None


class SpecialistError(KeyError):
    pass


# --------------------------------------------------------------------------- #
def _norm(window: str) -> str:
    b = os.path.basename(window.strip())
    for ext in (".png", ".npz"):
        if b.endswith(ext):
            b = b[: -len(ext)]
    return b


def _load_cache() -> Dict[str, dict]:
    global _DESC_CACHE
    if _DESC_CACHE is None:
        _DESC_CACHE = {}
        if os.path.exists(_CACHE):
            with open(_CACHE, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            r = json.loads(line)
                            _DESC_CACHE[r["window_id"]] = r
                        except (json.JSONDecodeError, KeyError):
                            pass
    return _DESC_CACHE


def _append_cache(rec: dict) -> None:
    _load_cache()[rec["window_id"]] = rec
    with open(_CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    import torch
    import yaml
    os.chdir(_REPO)                      # config uses repo-relative paths
    sys.path.insert(0, _REPO)
    from experiments.exp_ppg_stage2 import ExpStage2

    cfg = yaml.safe_load(open(os.path.join(_REPO, "experiments/configs/ppg_configs.yaml")))
    cfg["llm_config"]["signal_type"] = "ecg"
    cfg["vitaldb_data"].update(channel="ecg", jsonl_dir="outputs/ecg_jsonl/windows",
                               image_dir="outputs/images/ecg", cache_dir="outputs/stage2cache/ecg")
    cfg["pretrained_tsmodel_path"] = _ENCODER
    cfg["trainer_params"]["max_steps"] = {"stage2": 200000}

    exp = ExpStage2(cfg)
    ck = torch.load(_CKPT, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    exp.load_state_dict(sd, strict=False)
    del ck, sd
    exp = exp.cuda().eval()

    _orig = exp.model.axis.model.generate
    def _gen(*a, **kw):
        kw["num_beams"] = 1
        kw["max_new_tokens"] = 450
        kw["min_new_tokens"] = 100          # premature-EOS fix (validated)
        return _orig(*a, **kw)
    exp.model.axis.model.generate = _gen
    _MODEL = (exp,)
    return _MODEL


def _dataset(caseid: int):
    if caseid in _DATASETS:
        return _DATASETS[caseid]
    sys.path.insert(0, _REPO)
    from src.models.PPG_AXIS.vitaldb_dataset import VitalDBArrhythmiaDataset
    ds = VitalDBArrhythmiaDataset(
        caseids=[caseid], jsonl_dir=os.path.join(_REPO, "outputs/ecg_jsonl/windows"),
        npz_dir=os.path.join(_REPO, "data/vitaldb_datasets/series_data/windows"),
        channel="ecg", image_dir=os.path.join(_REPO, "outputs/images/ecg"),
        cache_dir=os.path.join(_REPO, "outputs/stage2cache/ecg"))
    _DATASETS[caseid] = ds
    return ds


def _generate(wid: str) -> dict:
    caseid = int(wid.split("_")[0])
    ds = _dataset(caseid)
    idx = next((i for i, r in enumerate(ds.records) if r["id"] == wid), None)
    if idx is None:
        raise SpecialistError(f"window {wid!r} not found for caseid {caseid}")
    import torch
    from torch.utils.data import DataLoader, Subset
    from src.models.PPG_AXIS.vitaldb_dataset import collate_fn_vitaldb
    (exp,) = _load_model()
    batch = next(iter(DataLoader(Subset(ds, [idx]), batch_size=1, collate_fn=collate_fn_vitaldb)))
    batch.ori_timeseries = [t.cuda() for t in batch.ori_timeseries]
    if getattr(batch, "local_embeddings", None) is not None:
        batch.local_embeddings = batch.local_embeddings.cuda()
    with torch.no_grad():
        gen = exp.model.generate(batch, attention_masks=None)
    gt = (ds.records[idx].get("metadata", {}) or {}).get("type")
    return {"window_id": wid, "description": (gen[0] or "").strip() or None, "gt": gt}


# --------------------------------------------------------------------------- #
def consult_specialist(window: str, use_cache: bool = True) -> dict:
    """Return ``{"window_id", "description", "gt"}`` for one ECG window.

    ``gt`` is for scoring only — do NOT feed it to the reasoning LLM.
    """
    wid = _norm(window)
    if use_cache:
        hit = _load_cache().get(wid)
        if hit and hit.get("description"):
            return {"window_id": wid, "description": hit["description"], "gt": hit.get("gt")}
    rec = _generate(wid)
    _append_cache(rec)
    return rec


def known_windows(limit: Optional[int] = None) -> list:
    """Window ids available in the description cache (handy for benchmark demos)."""
    ids = sorted(_load_cache().keys())
    return ids[:limit] if limit else ids
