"""Real PPG specialist: the fine-tuned stage-2 LLaVA-7B model.

This replaces the former CSV stand-in. The contract is unchanged -- one window
id in, one free-text ``description`` out -- so ``graph.py`` needs no edit.

The specialist's ONLY output is that free-text description. The structured
ground-truth label is deliberately NOT returned: leaking it would let the
orchestrator copy the answer instead of deriving the arrhythmia class itself
from the deterministic tools.

Preprocessing is delegated to the exact training dataset
(``VitalDBArrhythmiaDataset``) so the model sees byte-identical inputs to eval:
min-max normalised signal, the stored PPG ``r_peaks``, and the rendered
waveform image. Generation uses the validated decoding config (greedy,
min_new_tokens=100, max_new_tokens=450) that fixed premature-EOS truncation.

Descriptions are cached to disk (``PPG_SPEC_CACHE``) so repeated agent runs do
not re-invoke the 7B model.

Weights come from https://huggingface.co/sukju/cardiologent_ppg_specialist and
are expected at ``weights/ppg_specialist/`` (see README).

Environment overrides
---------------------
``PPG_CKPT`` ``PPG_ENCODER`` ``PPG_CONFIG`` ``PPG_RAW_DIR``
``PPG_SPECIALIST_QA`` (flat JSONL or per-caseid dir) ``PPG_SPEC_CACHE``
``SPECIALIST_REPO``
``PPG_SPECIALIST_BACKEND`` -- ``model`` (default) or ``csv`` (legacy lookup in
``extracted_data.csv``, for CPU-only demos). The CSV path is opt-in only; the
model backend never falls back to it silently.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from functools import lru_cache
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))          # repo root

_TRAIN_REPO = os.environ.get("SPECIALIST_REPO", os.path.join(_ROOT, "specialist"))
_WEIGHT_DIR = os.environ.get("PPG_WEIGHTS_DIR", os.path.join(_ROOT, "weights", "ppg_specialist"))
_CKPT = os.environ.get("PPG_CKPT", os.path.join(_WEIGHT_DIR, "stage2_llm.ckpt"))
_ENCODER = os.environ.get("PPG_ENCODER", os.path.join(_WEIGHT_DIR, "stage1_encoder.ckpt"))
_CONFIG = os.environ.get("PPG_CONFIG", os.path.join(_TRAIN_REPO, "experiments", "configs", "ppg_configs.yaml"))
_NPZ_DIR = os.environ.get("PPG_RAW_DIR", os.path.join(_ROOT, "data", "windows"))
_QA_PATH = os.environ.get("PPG_SPECIALIST_QA", os.path.join(_ROOT, "qa", "specialist_qa_ppg.jsonl"))
_CACHE = os.environ.get("PPG_SPEC_CACHE", os.path.join(_ROOT, "ppg_specialist_cache.jsonl"))
_BACKEND = os.environ.get("PPG_SPECIALIST_BACKEND", "model").strip().lower()

# The question the specialist was trained on; used for windows absent from the
# released QA file (e.g. a freshly recorded window at demo time).
_DEFAULT_QUESTION = (
    "Please analyze this PPG waveform for any signs of rhythm disturbance and "
    "characterize the affected region."
)

_MODEL = None                                   # (exp,) singleton
_DESC_CACHE: Optional[Dict[str, dict]] = None


class SpecialistError(KeyError):
    """Raised when the requested window cannot be assessed."""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _norm(window: str) -> str:
    """Accept ``1001_w0000``, ``1001_w0000.png``/``.npz``, or a full path."""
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


def _read_jsonl(path: str) -> Dict[str, dict]:
    index: Dict[str, dict] = {}
    if not os.path.exists(path):
        return index
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("id"):
                index[rec["id"]] = rec
    return index


@lru_cache(maxsize=1)
def _qa_index() -> Dict[str, dict]:
    """window id -> QA record, from the released flat ``specialist_qa_ppg.jsonl``."""
    return _read_jsonl(_QA_PATH)


@lru_cache(maxsize=64)
def _qa_index_caseid(caseid: str) -> Dict[str, dict]:
    """window id -> QA record, from a per-caseid ``{caseid}.jsonl`` directory."""
    return _read_jsonl(os.path.join(_QA_PATH, f"{caseid}.jsonl"))


def _qa_record(wid: str) -> Optional[dict]:
    """The training QA record for ``wid``, or None if the window is unseen.

    ``PPG_SPECIALIST_QA`` may point at the released flat JSONL or at the
    training tree's directory of per-caseid JSONL files. Only the question is
    used at inference; the answer is the training target and is sliced off
    after the prompt (see ``Specialist.generate``).
    """
    if os.path.isdir(_QA_PATH):
        return _qa_index_caseid(wid.split("_")[0]).get(wid)
    return _qa_index().get(wid)


def _import_specialist_module(name: str):
    """Import ``src.models.<pkg>.<name>`` under either package layout.

    The released tree uses ``src/models/specialist``; the training tree still
    carries the original ``src/models/PPG_AXIS``.
    """
    if _TRAIN_REPO not in sys.path:
        sys.path.insert(0, _TRAIN_REPO)
    last = None
    for pkg in ("specialist", "PPG_AXIS"):
        try:
            return __import__(f"src.models.{pkg}.{name}", fromlist=["*"])
        except ImportError as e:
            last = e
    raise ImportError(f"cannot import src.models.*.{name} from {_TRAIN_REPO}") from last


def _inner_llm(combined):
    """The wrapped LLaVA module of ``SpecialistCombinedModel``.

    Released tree calls the submodule ``specialist``; the training tree still
    calls it ``axis`` (from the original PPG-AXIS naming).
    """
    for attr in ("specialist", "axis"):
        sub = getattr(combined, attr, None)
        if sub is not None:
            return sub
    raise AttributeError("SpecialistCombinedModel has neither .specialist nor .axis")


def _load_stage2_weights(exp, sd) -> None:
    """Load the stage-2 state dict, bridging the ``axis`` -> ``specialist`` rename.

    Checkpoints were trained when the submodule was called ``axis``, so their
    keys read ``model.axis.*``. Loading those into the released tree with
    ``strict=False`` would silently drop every LLaVA and perceiver tensor and
    leave a base model that emits gibberish -- so remap first, then verify that
    the weights actually landed.
    """
    inner = "specialist" if hasattr(exp.model, "specialist") else "axis"
    if inner != "axis":
        sd = {(f"model.{inner}." + k[len("model.axis."):] if k.startswith("model.axis.") else k): v
              for k, v in sd.items()}
    res = exp.load_state_dict(sd, strict=False)
    unexpected = list(getattr(res, "unexpected_keys", []))
    loaded = len(sd) - len(unexpected)
    if loaded < 0.9 * len(sd):
        raise SpecialistError(
            f"stage-2 checkpoint did not fit the model: only {loaded}/{len(sd)} tensors loaded "
            f"(e.g. unexpected {unexpected[:3]}). The checkpoint and the code are out of sync."
        )
    print(f"[*] stage2 load: {loaded}/{len(sd)} tensors "
          f"(missing={len(getattr(res, 'missing_keys', []))}, unexpected={len(unexpected)})")


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    import torch
    import yaml

    for path, what in ((_CKPT, "stage-2 checkpoint"),
                       (_ENCODER, "stage-1 encoder"),
                       (_CONFIG, "config")):
        if not os.path.exists(path):
            raise SpecialistError(
                f"PPG specialist {what} not found at {path!r}. Download the weights from "
                "https://huggingface.co/sukju/cardiologent_ppg_specialist into "
                "weights/ppg_specialist/, or set PPG_CKPT / PPG_ENCODER / PPG_CONFIG."
            )

    if _TRAIN_REPO not in sys.path:
        sys.path.insert(0, _TRAIN_REPO)
    from experiments.exp_ppg_stage2 import ExpStage2

    with open(_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["llm_config"]["signal_type"] = "ppg"
    cfg["vitaldb_data"].update(channel="ppg", npz_dir=_NPZ_DIR)
    # absolute, so the agent process never has to chdir into the training repo
    cfg["pretrained_tsmodel_path"] = os.path.abspath(_ENCODER)

    exp = ExpStage2(cfg)
    ck = torch.load(_CKPT, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    _load_stage2_weights(exp, sd)
    del ck, sd
    exp = exp.cuda().eval() if torch.cuda.is_available() else exp.eval()

    llm = _inner_llm(exp.model)
    _orig = llm.model.generate

    def _gen(*a, **kw):
        kw["num_beams"] = 1
        kw["max_new_tokens"] = 450
        kw["min_new_tokens"] = 100          # premature-EOS fix (validated)
        return _orig(*a, **kw)

    llm.model.generate = _gen
    _MODEL = (exp,)
    return _MODEL


def _one_window_dataset(wid: str):
    """A ``VitalDBArrhythmiaDataset`` holding exactly the requested window."""
    ds_mod = _import_specialist_module("vitaldb_dataset")
    ds = ds_mod.VitalDBArrhythmiaDataset(
        jsonl_dir=os.path.dirname(_QA_PATH),
        npz_dir=_NPZ_DIR,
        caseids=[],                      # no globbing; records are set below
        channel="ppg",
        image_dir=None,                  # render the waveform on the fly
        cache_dir=None,                  # extract CoT features on the fly
    )
    rec = _qa_record(wid) or {"id": wid, "question": _DEFAULT_QUESTION, "answer": ""}
    ds.records = [rec]
    return ds


def _generate(wid: str) -> dict:
    npz = os.path.join(_NPZ_DIR, f"{wid}.npz")
    if not os.path.exists(npz):
        raise SpecialistError(f"window {wid!r}: signal not found at {npz!r} (set PPG_RAW_DIR)")

    import torch
    from torch.utils.data import DataLoader

    ds_mod = _import_specialist_module("vitaldb_dataset")
    (exp,) = _load_model()
    ds = _one_window_dataset(wid)
    batch = next(iter(DataLoader(ds, batch_size=1, collate_fn=ds_mod.collate_fn_vitaldb)))
    if torch.cuda.is_available():
        batch.ori_timeseries = [t.cuda() for t in batch.ori_timeseries]
        if getattr(batch, "local_embeddings", None) is not None:
            batch.local_embeddings = batch.local_embeddings.cuda()
    with torch.no_grad():
        gen = exp.model.generate(batch, attention_masks=None)
    return {"window_id": wid, "description": (gen[0] or "").strip() or None}


# --------------------------------------------------------------------------- #
# legacy CSV backend (opt-in: PPG_SPECIALIST_BACKEND=csv)
# --------------------------------------------------------------------------- #
_CSV_PATH = os.environ.get("PPG_EXTRACTED_CSV", os.path.join(os.path.dirname(_HERE), "extracted_data.csv"))


@lru_cache(maxsize=1)
def _csv_index() -> Dict[str, dict]:
    index: Dict[str, dict] = {}
    with open(_CSV_PATH, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            for key in (row.get("image_filename"), row.get("id")):
                if key:
                    index[key] = row
    return index


def _from_csv(wid: str) -> dict:
    index = _csv_index()
    row = index.get(wid) or index.get(f"{wid}.png")
    if row is None:
        raise SpecialistError(f"Unknown window: {wid!r}")
    return {"window_id": row.get("id") or wid,
            "description": (row.get("answer") or "").strip() or None}


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def consult_specialist(window: str, use_cache: bool = True) -> dict:
    """Return ``{"window_id", "description"}`` for one PPG window.

    Parameters
    ----------
    window:
        Window identifier -- ``1001_w0000``, ``1001_w0000.png``/``.npz``, or a
        full path. Only the basename is used.
    use_cache:
        Reuse a previously generated description from ``PPG_SPEC_CACHE``.
    """
    wid = _norm(window)
    if _BACKEND == "csv":
        return _from_csv(wid)
    if _BACKEND != "model":
        raise SpecialistError(
            f"unknown PPG_SPECIALIST_BACKEND={_BACKEND!r} (expected 'model' or 'csv')")

    if use_cache:
        hit = _load_cache().get(wid)
        if hit and hit.get("description"):
            return {"window_id": wid, "description": hit["description"]}
    rec = _generate(wid)
    _append_cache(rec)
    return rec


def known_windows(limit: Optional[int] = None) -> List[str]:
    """Window ids the specialist has a released question for (handy for demos)."""
    if _BACKEND == "csv":
        ids = sorted({r["id"] for r in _csv_index().values() if r.get("id")})
    else:
        ids = sorted(_load_cache().keys()) if os.path.isdir(_QA_PATH) else sorted(_qa_index().keys())
    return ids[:limit] if limit else ids
