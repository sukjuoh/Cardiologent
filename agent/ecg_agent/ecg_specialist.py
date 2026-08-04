"""Real ECG specialist: the fine-tuned stage-2 LLaVA-7B model.

Same contract as ``ppg_agent.specialist.consult_specialist``: one window id in,
one free-text ``description`` out. The structured GT label is returned
SEPARATELY (``gt``) for offline scoring only; the graph must never read it (the
agent has to derive the class itself).

Preprocessing is delegated to the exact training dataset
(``VitalDBArrhythmiaDataset``) so the model sees byte-identical inputs to eval.
Note the ECG branch re-detects R-peaks from the ECG itself -- the ``r_peaks``
stored in the NPZ are PPG peak positions and misalign on ECG. Generation uses
the validated decoding config (greedy, min_new_tokens=100, max_new_tokens=450)
that fixed premature-EOS truncation.

Descriptions are cached to disk (``ECG_SPEC_CACHE``) so repeated agent runs do
not re-invoke the 7B model.

Weights come from https://huggingface.co/sukju/cardiologent_ecg_specialist and
are expected at ``weights/ecg_specialist/`` (see README).

Environment overrides
---------------------
``ECG_CKPT`` ``ECG_ENCODER`` ``ECG_CONFIG`` ``ECG_RAW_DIR``
``ECG_SPECIALIST_QA`` (flat JSONL or per-caseid dir) ``ECG_SPEC_CACHE``
``SPECIALIST_REPO``
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))          # repo root

# ``PPG_TRAIN_REPO`` is the legacy name for the training tree; kept for compat.
_TRAIN_REPO = os.environ.get("SPECIALIST_REPO") or os.environ.get(
    "PPG_TRAIN_REPO", os.path.join(_ROOT, "specialist"))
_WEIGHT_DIR = os.environ.get("ECG_WEIGHTS_DIR", os.path.join(_ROOT, "weights", "ecg_specialist"))
_CKPT = os.environ.get("ECG_CKPT", os.path.join(_WEIGHT_DIR, "stage2_llm.ckpt"))
_ENCODER = os.environ.get("ECG_ENCODER", os.path.join(_WEIGHT_DIR, "stage1_encoder.ckpt"))
_CONFIG = os.environ.get("ECG_CONFIG", os.path.join(_TRAIN_REPO, "experiments", "configs", "ppg_configs.yaml"))
_NPZ_DIR = os.environ.get("ECG_RAW_DIR") or os.environ.get(
    "PPG_RAW_DIR", os.path.join(_ROOT, "data", "windows"))
_QA_PATH = os.environ.get("ECG_SPECIALIST_QA", os.path.join(_ROOT, "qa", "specialist_qa_ecg.jsonl"))
_CACHE = os.environ.get("ECG_SPEC_CACHE", os.path.join(_ROOT, "ecg_specialist_cache.jsonl"))

# The question the specialist was trained on; used for windows absent from the
# released QA file (e.g. a freshly recorded window at demo time).
_DEFAULT_QUESTION = (
    "Please analyze this ECG waveform for any signs of rhythm disturbance and "
    "characterize the affected region."
)

_MODEL = None            # (exp,) singleton
_DESC_CACHE: Optional[Dict[str, dict]] = None


class SpecialistError(KeyError):
    """Raised when the requested window cannot be assessed."""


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
    """window id -> QA record, from the released flat ``specialist_qa_ecg.jsonl``."""
    return _read_jsonl(_QA_PATH)


@lru_cache(maxsize=64)
def _qa_index_caseid(caseid: str) -> Dict[str, dict]:
    """window id -> QA record, from a per-caseid ``{caseid}.jsonl`` directory."""
    return _read_jsonl(os.path.join(_QA_PATH, f"{caseid}.jsonl"))


def _qa_record(wid: str) -> Optional[dict]:
    """The training QA record for ``wid``, or None if the window is unseen.

    ``ECG_SPECIALIST_QA`` may point at the released flat JSONL or at the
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
                f"ECG specialist {what} not found at {path!r}. Download the weights from "
                "https://huggingface.co/sukju/cardiologent_ecg_specialist into "
                "weights/ecg_specialist/, or set ECG_CKPT / ECG_ENCODER / ECG_CONFIG."
            )

    if _TRAIN_REPO not in sys.path:
        sys.path.insert(0, _TRAIN_REPO)
    from experiments.exp_ppg_stage2 import ExpStage2

    with open(_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["llm_config"]["signal_type"] = "ecg"
    cfg["vitaldb_data"].update(channel="ecg", npz_dir=_NPZ_DIR)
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
        channel="ecg",
        image_dir=None,                  # render the waveform on the fly
        cache_dir=None,                  # extract CoT features on the fly
    )
    rec = _qa_record(wid) or {"id": wid, "question": _DEFAULT_QUESTION, "answer": ""}
    ds.records = [rec]
    return ds


def _generate(wid: str) -> dict:
    npz = os.path.join(_NPZ_DIR, f"{wid}.npz")
    if not os.path.exists(npz):
        raise SpecialistError(f"window {wid!r}: signal not found at {npz!r} (set ECG_RAW_DIR)")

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
    gt = (ds.records[0].get("metadata", {}) or {}).get("type")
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


def known_windows(limit: Optional[int] = None) -> List[str]:
    """Window ids the specialist has a released question for (handy for demos)."""
    ids = sorted(_load_cache().keys()) if os.path.isdir(_QA_PATH) else sorted(_qa_index().keys())
    return ids[:limit] if limit else ids
