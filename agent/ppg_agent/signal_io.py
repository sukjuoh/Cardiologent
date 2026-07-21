"""Raw-signal access layer.

Every PPG window has a companion ``<window_id>.npz`` under ``raw_windows/``
containing the raw 1-D waveforms. Only the specialist and the *deterministic
tools* ever touch this raw signal -- the reasoning LLM never sees it (privacy by
construction). ECG is loaded too but unused for now (PPG-only agent).

npz schema (per window):
    ppg     float32 (T,)   raw photoplethysmogram
    ecg     float32 (T,)   raw ECG (reserved for the future ECG agent)
    mask    int8    (T,)   per-sample annotation (not exposed to tools/LLM)
    r_peaks int32   (P,)   stored peak indices (systolic), aligned to ppg
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

FS = 100  # Hz -- confirmed: stored r_peaks @100Hz reproduce ppg_features (HR/RR).

RAW_DIR = os.environ.get(
    "PPG_RAW_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw_windows"),
)


class SignalNotFound(FileNotFoundError):
    pass


@dataclass
class PPGWindow:
    window_id: str
    ppg: np.ndarray
    ecg: np.ndarray
    stored_peaks: np.ndarray
    fs: int = FS

    @property
    def duration_s(self) -> float:
        return len(self.ppg) / self.fs


def _path(window_id: str) -> str:
    base = os.path.basename(window_id)
    if base.endswith(".png"):
        base = base[:-4]
    if not base.endswith(".npz"):
        base = base + ".npz"
    return os.path.join(RAW_DIR, base)


@lru_cache(maxsize=256)
def load_window(window_id: str) -> PPGWindow:
    """Load the raw waveforms for a window id (e.g. ``1001_w0000``)."""
    p = _path(window_id)
    if not os.path.exists(p):
        raise SignalNotFound(f"No raw signal for {window_id!r} (looked at {p})")
    z = np.load(p, allow_pickle=False)
    wid = os.path.basename(p)[:-4]
    return PPGWindow(
        window_id=wid,
        ppg=z["ppg"].astype(np.float64),
        ecg=z["ecg"].astype(np.float64) if "ecg" in z.files else np.empty(0),
        stored_peaks=z["r_peaks"].astype(int) if "r_peaks" in z.files else np.empty(0, int),
    )


def has_signal(window_id: str) -> bool:
    return os.path.exists(_path(window_id))
