"""Specialist stand-in.

The real PPG anomaly specialist (which looks at the window image and decides
whether the waveform is abnormal) is still under development. Until it exists we
mock it by looking up the assessment it is *expected* to return, which is stored
in ``extracted_data.csv`` (the ``answer`` column and its companions).

The orchestrator brain (Qwen3) never touches this CSV directly -- it only ever
sees the dict returned by :func:`consult_specialist`, exactly as it will when the
real model is plugged in here. Swapping in the real specialist later means
replacing the body of :func:`consult_specialist` and nothing else.
"""

from __future__ import annotations

import csv
import os
from functools import lru_cache
from typing import Dict, Optional

CSV_PATH = os.environ.get(
    "PPG_EXTRACTED_CSV",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "extracted_data.csv"),
)


@lru_cache(maxsize=1)
def _index() -> Dict[str, dict]:
    """Build an in-memory index of expected specialist outputs.

    Keyed by both ``image_filename`` (e.g. ``1001_w0000.png``) and ``id``
    (e.g. ``1001_w0000``) so the orchestrator can refer to a window either way.
    """
    index: Dict[str, dict] = {}
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            for key in (row.get("image_filename"), row.get("id")):
                if key:
                    index[key] = row
    return index


def _normalise_key(window: str) -> str:
    window = window.strip()
    # Accept "1001_w0000", "1001_w0000.png", or a full path.
    return os.path.basename(window)


class SpecialistError(KeyError):
    """Raised when the requested window is not known to the specialist."""


def consult_specialist(window: str) -> dict:
    """Return the specialist's assessment of a single PPG window.

    The specialist's ONLY output is a free-text **description** -- exactly the
    ``answer`` column of ``extracted_data.csv``. The structured ground-truth
    columns (``has_anomaly``, ``type``, ``confidence``, ``reasoning``,
    ``ppg_features``) are deliberately NOT returned: they are labels, and leaking
    them would let the orchestrator copy the answer instead of deriving the
    arrhythmia class itself from the deterministic tools. The agent must reach its
    own verdict from the description + tool evidence.

    Parameters
    ----------
    window:
        Window identifier -- ``image_filename`` (``1001_w0000.png``) or
        ``id`` (``1001_w0000``). A path is accepted; only the basename is used.

    Returns
    -------
    dict
        ``{"window_id", "description"}`` -- the contract the real specialist
        (the fine-tuned model) must match: one window in, one description out.
    """
    key = _normalise_key(window)
    index = _index()
    row = index.get(key) or index.get(os.path.splitext(key)[0])
    if row is None:
        raise SpecialistError(f"Unknown window: {window!r}")

    return {
        "window_id": row.get("id") or key,
        "description": (row.get("answer") or "").strip() or None,
    }


def known_windows(limit: Optional[int] = None) -> list[str]:
    """List window ids the specialist can assess (handy for demos/tests)."""
    ids = sorted({r["id"] for r in _index().values() if r.get("id")})
    return ids[:limit] if limit else ids
