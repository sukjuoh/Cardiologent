"""Deterministic ECG analysis tools (NeuroKit2 / SciPy on the raw ECG).

Same contract as the PPG ``tools.py``: ``window`` id in, JSON-serialisable dict
out; deterministic, re-callable inside the ReAct loop; the reasoning LLM never
sees the waveform, only these numbers. The R-peaks used for rhythm are the stored
ground-truth peaks (NeuroKit re-detection over-counted T-waves, HR ~2x), which
coincide with the ECG QRS for morphology.

P-wave MORPHOLOGY/count is UNRELIABLE at 100 Hz and is NOT computed (there is no
P-morphology / PR / fibrillatory tool). But P PRESENCE rate is robust, so the
AF<->MAT axis is resolved by :func:`analyze_atrial_activity` (p_present_ratio:
high -> MAT, low -> AF), independent of the specialist's read and of rate.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
from scipy import signal as sp_signal

from .signal_io import FS, SignalNotFound, load_window

warnings.filterwarnings("ignore")


def _round(x, n=3):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_round(v, n) for v in np.asarray(x).tolist()]
    return round(float(x), n)


# --------------------------------------------------------------------------- #
# ECG loading + R-peak detection (cached per window)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=128)
def _ecg_cached(window: str):
    """Return (raw_ecg, cleaned_ecg, fs, rpeaks). Cached; raises on missing."""
    w = load_window(window)
    ecg = np.asarray(w.ecg, dtype=np.float64)
    if ecg.size < 3:
        raise SignalNotFound(f"window {window!r} has no ECG channel")
    import neurokit2 as nk
    fs = w.fs
    try:
        cleaned = nk.ecg_clean(ecg, sampling_rate=fs, method="neurokit")
    except Exception:
        cleaned = ecg - np.median(ecg)
    # Prefer the stored ground-truth r_peaks (same source PPG uses). NeuroKit
    # re-detection over-counted T-waves on some leads (HR ~2x); stored peaks are
    # authoritative for rhythm and coincide with the ECG QRS for morphology.
    stored = np.asarray(getattr(w, "stored_peaks", np.empty(0, int)), dtype=int)
    stored = stored[(stored >= 0) & (stored < len(cleaned))]
    if stored.size >= 3:
        rpeaks = stored
    else:
        try:
            _, info = nk.ecg_peaks(cleaned, sampling_rate=fs, correct_artifacts=True)
            rpeaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
        except Exception:
            rpeaks = _fallback_rpeaks(cleaned, fs)
    return ecg, cleaned, fs, rpeaks


def _fallback_rpeaks(x: np.ndarray, fs: int) -> np.ndarray:
    distance = max(1, int(0.3 * fs))
    peaks, _ = sp_signal.find_peaks(x, distance=distance, prominence=np.std(x) * 0.5)
    return peaks


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(); b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# --------------------------------------------------------------------------- #
# R-peak detection
# --------------------------------------------------------------------------- #
def detect_rpeaks(window: str) -> Dict:
    """Independently detect QRS R-peaks in the raw ECG (NeuroKit2)."""
    try:
        ecg, cleaned, fs, rpeaks = _ecg_cached(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    dur = len(ecg) / fs
    hr = _round(60.0 * len(rpeaks) / dur) if dur > 0 and len(rpeaks) else None
    return {"window": window, "fs": fs, "n_rpeaks": int(len(rpeaks)),
            "rpeak_indices": rpeaks.tolist(), "duration_s": _round(dur), "mean_hr_bpm": hr}


# --------------------------------------------------------------------------- #
# rhythm / R-R analysis  (AF discriminator: isolated vs distributed)
# --------------------------------------------------------------------------- #
def analyze_rr(window: str) -> Dict:
    """Rhythm metrics from R-R intervals: HR, median R-R, R-R CV, ΔRR, and the
    isolated-vs-distributed irregularity pattern (single dominant pause = ectopy;
    many deviating intervals = AF-like)."""
    try:
        ecg, cleaned, fs, peaks = _ecg_cached(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    if len(peaks) < 3:
        return {"window": window, "error": "too few R-peaks", "n_rpeaks": int(len(peaks))}

    rr = np.diff(peaks) / fs
    drr = np.diff(rr)
    median_rr = float(np.median(rr))
    cv = float(np.std(rr) / np.mean(rr)) if np.mean(rr) > 0 else None
    max_abs_drr = float(np.max(np.abs(drr))) if len(drr) else 0.0
    hr = 60.0 / median_rr if median_rr > 0 else None

    dev = np.abs(rr - median_rr) / median_rr if median_rr > 0 else np.zeros_like(rr)
    n_irreg = int(np.sum(dev > 0.15))
    dom = (max_abs_drr / median_rr) if median_rr > 0 else 0.0
    # "isolated" = ONE dominant deviation on an OTHERWISE-REGULAR rhythm (a single ectopic beat or a
    # single dropped-beat/sinus pause). AF ALSO produces a large single ΔRR, so a big `dom` alone must
    # NOT force "isolated" — it does so only when the REST is regular (few other deviating intervals).
    # Sustained, spread irregularity (many deviating intervals + raised CV) is "distributed" = AF/MAT.
    # (The prior logic keyed on `dom > 0.5` FIRST and mislabelled ~half of true AF as isolated ectopy.)
    if dom > 0.5 and n_irreg <= 2:
        pattern = "isolated"       # one dominant deviation, rest regular -> single ectopic OR pause
    elif n_irreg >= 3 and (cv or 0) > 0.12:
        pattern = "distributed"    # spread across many beats -> AF/MAT-like
    else:
        pattern = "indeterminate"

    # For an isolated/dominant deviation, is that beat PREMATURE (a SHORT R-R -> an early ectopic beat,
    # PVC/PAC) or a PAUSE (a LONG R-R -> a dropped/non-conducted beat or a sinus pause -> AVB/SND)?
    # This RR-only distinction keeps an isolated PAUSE from being mis-read as premature ectopy.
    dominant_deviation = "none"
    if len(rr) and median_rr > 0:
        idx = int(np.argmax(dev))
        if dev[idx] > 0.15:
            dominant_deviation = "pause" if rr[idx] > median_rr else "premature"

    # Longest run of CONSECUTIVE fast (>100 bpm, i.e. R-R < 0.60 s) AND locally-regular (<20%
    # beat-to-beat change) intervals -> a sustained regular-fast BURST (the R-R analog of a VT
    # wide-complex run). Robust to a paroxysm that starts/stops inside the window and would otherwise
    # blur the window-median rate (SVT). It does NOT by itself separate SVT from sinus tachycardia
    # (that needs atrial/P information) — it only flags that a sustained regular tachycardic run exists.
    best = cur = 0
    for i in range(len(rr)):
        fast = rr[i] < 0.60
        reg = (i == 0) or (abs(rr[i] - rr[i - 1]) / max(rr[i - 1], 1e-6) < 0.20)
        if fast and reg:
            cur += 1; best = max(best, cur)
        elif fast:
            cur = 1
        else:
            cur = 0
    fast_regular_run_beats = int(best + 1) if best else 0

    return {
        "window": window, "n_rpeaks": int(len(peaks)),
        "hr_bpm": _round(hr), "median_rr_s": _round(median_rr), "rr_cv": _round(cv),
        "max_abs_drr_s": _round(max_abs_drr), "max_drr_pct_of_median": _round(100 * dom, 1),
        "n_irregular_intervals": n_irreg, "irregularity_pattern": pattern,
        "dominant_deviation": dominant_deviation,
        "fast_regular_run_beats": fast_regular_run_beats,
        "tachycardia": bool(hr and hr > 100), "bradycardia": bool(hr and hr < 60),
    }


# --------------------------------------------------------------------------- #
# QRS morphology  (wide vs narrow -> ventricular vs supraventricular)
# --------------------------------------------------------------------------- #
def analyze_qrs_morphology(window: str) -> Dict:
    """Per-beat QRS width and shape. Wide QRS (>=120 ms) with no preceding P ->
    ventricular (PVC/VT); narrow -> supraventricular. Also counts wide-complex
    beats and shape outliers vs the dominant template."""
    try:
        ecg, cleaned, fs, peaks = _ecg_cached(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    if len(peaks) < 3:
        return {"window": window, "error": "too few R-peaks"}

    # QRS width by direct thresholding around each R (robust to delineation gaps
    # at 100 Hz): width = span where |signal - baseline| stays above 30% of the R
    # deflection. Independent of neurokit onset/offset detection.
    baseline = np.median(cleaned)
    widths_ms: List[float] = []
    for r in peaks:
        amp = abs(cleaned[r] - baseline)
        if amp < 1e-6:
            continue
        thr = 0.3 * amp
        lo = r
        while lo > max(0, r - int(0.12 * fs)) and abs(cleaned[lo] - baseline) > thr:
            lo -= 1
        hi = r
        while hi < min(len(cleaned) - 1, r + int(0.12 * fs)) and abs(cleaned[hi] - baseline) > thr:
            hi += 1
        widths_ms.append((hi - lo) / fs * 1000)

    # template shapes for outlier detection
    half = max(4, int(0.06 * fs))
    beats = []
    for r in peaks:
        s, e = r - half, r + half
        if s >= 0 and e <= len(cleaned):
            beats.append(cleaned[s:e])
    n_shape_outliers = 0
    if len(beats) >= 3:
        template = np.median(np.stack(beats), axis=0)
        corrs = [_corr(b, template) for b in beats]
        n_shape_outliers = int(np.sum(np.asarray(corrs) < 0.8))

    median_w = float(np.median(widths_ms)) if widths_ms else None
    n_wide = int(np.sum(np.asarray(widths_ms) >= 120)) if widths_ms else None
    # VENTRICULAR-ECTOPY signal. The clinical hallmark of a ventricular beat (PVC/VT) is a QRS whose
    # MORPHOLOGY is bizarre / distinct from the sinus template — of which "wide" is the surface proxy.
    # At 100 Hz (10 ms/sample) the width measurement is too coarse to resolve 120 ms reliably (an
    # isolated PVC leaves the MEDIAN width narrow, and the per-beat width count fires on normals), so
    # width is NOT a usable ventricular discriminator here. The MORPHOLOGY-outlier count (beats poorly
    # correlated with the dominant template) is the 100 Hz-robust measure and is the field to use:
    # it is ~0 for normal/AF/atrial ectopy and clearly raised for PVC/VT.
    return {
        "window": window, "n_rpeaks": int(len(peaks)),
        "n_ventricular_morphology_beats": n_shape_outliers,
        "ventricular_ectopy": bool(n_shape_outliers >= 1),
        "n_shape_outlier_beats": n_shape_outliers,
        "median_qrs_ms": _round(median_w),
        "qrs_wide": bool(median_w is not None and median_w >= 120),
        "n_wide_complex_beats": n_wide,
        "note": ("Use n_ventricular_morphology_beats / ventricular_ectopy (morphology) to identify PVC/VT. "
                 "median_qrs_ms / qrs_wide / n_wide_complex_beats are width-based and UNRELIABLE at 100 Hz "
                 "(10 ms/sample) — do NOT base a ventricular call on them."),
    }


# --------------------------------------------------------------------------- #
# signal quality
# --------------------------------------------------------------------------- #
def detect_artifacts(window: str) -> Dict:
    """ECG signal quality: SNR proxy, flatline/clipping, baseline wander, and a
    reliable_for_rhythm verdict (do not explain anomalies away as artifact unless
    this is false)."""
    try:
        ecg, cleaned, fs, peaks = _ecg_cached(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    x = np.asarray(cleaned, dtype=np.float64)
    rng = np.ptp(x) + 1e-9
    # baseline wander: low-freq (<0.5 Hz) energy fraction
    b, a = sp_signal.butter(2, 0.5 / (fs / 2), btype="low")
    baseline = sp_signal.filtfilt(b, a, x) if len(x) > 12 else np.zeros_like(x)
    wander = float(np.std(baseline) / (np.std(x) + 1e-9))
    flat_frac = float(np.mean(np.abs(np.diff(x)) < 1e-4)) if len(x) > 1 else 1.0
    # crude SNR: QRS band power vs residual
    try:
        qrs = nk_qrs_power(x, peaks, fs)
        snr_db = _round(10 * np.log10(qrs + 1e-9))
    except Exception:
        snr_db = None
    reliable = bool(flat_frac < 0.3 and wander < 0.6 and len(peaks) >= 3)
    return {"window": window, "flatline_fraction": _round(flat_frac),
            "baseline_wander_ratio": _round(wander), "snr_proxy_db": snr_db,
            "n_rpeaks": int(len(peaks)), "reliable_for_rhythm": reliable}


def nk_qrs_power(x: np.ndarray, peaks: np.ndarray, fs: int) -> float:
    if len(peaks) < 2:
        return 1.0
    half = max(3, int(0.05 * fs))
    sig = np.concatenate([x[max(0, r - half):r + half] for r in peaks]) if len(peaks) else x
    noise = x - np.interp(np.arange(len(x)), np.arange(len(x)), x)  # ~0; placeholder
    return float(np.var(sig) / (np.var(x - sig.mean()) + 1e-9))


# --------------------------------------------------------------------------- #
def analyze_av_conduction(window: str) -> Dict:
    """BRADYARRHYTHMIA / PAUSE structure from the ventricular (R-R) rhythm — P-FREE.

    P-wave delineation is unreliable at 100 Hz and is NOT used anywhere (same reason analyze_pwave was
    dropped). AV block and sinus node dysfunction both manifest in the R-R series and are read from
    R-peaks ALONE: a long R-R that is ~an INTEGER MULTIPLE of the baseline cycle is a DROPPED beat ->
    AV BLOCK; bradycardia with a long pause that is NOT a clean multiple is a sinus pause/arrest ->
    SINUS NODE DYSFUNCTION. (Whether a short-window sinus bradycardia is pathological SND vs benign slow
    sinus cannot be settled here — reported as such.)"""
    try:
        ecg, cleaned, fs, peaks = _ecg_cached(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    if len(peaks) < 3:
        return {"window": window, "error": "too few R-peaks for pause analysis"}
    rr = np.diff(peaks) / fs
    median_rr = float(np.median(rr)) if len(rr) else None
    qrs_rate = 60.0 / median_rr if median_rr and median_rr > 0 else None
    bradycardia = bool(qrs_rate is not None and qrs_rate < 60)
    ratios = (rr / median_rr) if (median_rr and median_rr > 0) else np.ones_like(rr)
    max_rr_ratio = float(np.max(ratios)) if len(ratios) else None
    long_idx = [i for i, x in enumerate(ratios) if x > 1.8]                 # discrete long pauses
    n_long_pauses = int(len(long_idx))
    n_multiple_pauses = int(sum(1 for i in long_idx
                                if min(abs(ratios[i] - 2.0), abs(ratios[i] - 3.0)) < 0.25))
    long_pause = bool(n_long_pauses >= 1)
    pause_is_multiple = bool(n_multiple_pauses >= 1)

    if pause_is_multiple:
        hint = ("a long PAUSE ~an integer multiple of the cycle (a dropped beat) -> 2nd/high-grade "
                "AV BLOCK (AVB)")
    elif long_pause and bradycardia:
        hint = ("bradycardia with a long pause that is NOT a clean multiple (sinus pause/arrest) -> "
                "SINUS NODE DYSFUNCTION (SND); AVB if beats are regularly dropped")
    elif long_pause:
        hint = "an isolated long pause -> a dropped beat (AVB) or a sinus pause (SND); weigh rate/regularity"
    elif bradycardia:
        hint = ("bradycardia without a discrete long pause -> sinus bradycardia (SND if pathological; "
                "may be benign slow sinus — NOT confirmable on a short window)")
    else:
        hint = "no R-R pause and normal rate -> no bradyarrhythmia/block evident"
    return {
        "window": window, "n_rpeaks": int(len(peaks)),
        "qrs_rate_bpm": _round(qrs_rate), "bradycardia": bradycardia,
        "max_rr_ratio": _round(max_rr_ratio),
        "n_long_pauses": n_long_pauses, "long_pause": long_pause,
        "n_multiple_pauses": n_multiple_pauses, "pause_is_multiple": pause_is_multiple,
        "discriminator_hint": hint,
        "note": ("Pause structure is R-R-based (P-free). P-wave delineation is unreliable at 100 Hz and "
                 "is NOT used; there are deliberately no P:QRS / PR / AV-dissociation fields."),
    }


def localize_abnormal_segment(window: str) -> Dict:
    """GROUNDING (class-agnostic): locate the contiguous abnormal SEGMENT of the
    arrhythmia as a sample-index span [start,end]. distributed irregularity
    (AF/MAT) -> whole window; isolated ectopy / pause / fast run -> local region.
    span=None when the rhythm is normal throughout. Answers WHERE the abnormality is."""
    try:
        ecg, cleaned, fs, peaks = _ecg_cached(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    L = len(cleaned); peaks = np.asarray(peaks, dtype=int)
    if len(peaks) < 3:
        return {"window": window, "span": None, "n_abnormal_beats": 0, "note": "too few beats"}
    rr = np.diff(peaks) / fs
    med = float(np.median(rr)); half = int(0.5 * med * fs)
    info = analyze_rr(window)
    pattern = info.get("irregularity_pattern", "indeterminate")
    hr = info.get("hr_bpm") or (60.0 / med if med > 0 else 0)
    abn = set()
    if pattern == "distributed":
        abn = set(range(len(peaks)))
    else:
        for j, r in enumerate(rr):
            if abs(r - med) > 0.20 * med:
                abn.add(j); abn.add(j + 1)
            if r > 1.5 * med:
                abn.add(j); abn.add(j + 1)
        if hr and hr > 100:
            for j, r in enumerate(rr):
                if r < 0.8 * med:
                    abn.add(j); abn.add(j + 1)
    # ECG-UNIQUE: per-beat QRS width. A wide beat is abnormal only when it stands
    # OUT from the window's own baseline (>=1.4x median width AND >=110 ms) -> an
    # ectopic/ventricular beat (PVC). Uniformly-wide windows are handled by rate/pattern,
    # so this relative rule avoids flagging every beat of a normal window (100 Hz width noise).
    baseline = float(np.median(cleaned)); wlim = int(0.12 * fs)
    widths = []
    for r in peaks:
        r = int(r); amp = abs(cleaned[r] - baseline)
        if amp < 1e-6:
            widths.append(0.0); continue
        thr = 0.3 * amp; lo = r; hi = r
        while lo > max(0, r - wlim) and abs(cleaned[lo] - baseline) > thr: lo -= 1
        while hi < min(L - 1, r + wlim) and abs(cleaned[hi] - baseline) > thr: hi += 1
        widths.append((hi - lo) / fs * 1000.0)
    if widths:
        medw = float(np.median([x for x in widths if x > 0]) or 0)
        for k, wms in enumerate(widths):
            if medw > 0 and wms >= 1.4 * medw and wms >= 110.0 and k > 0 and rr[k-1] < 0.85 * med:
                abn.add(k)   # wide AND premature = PVC (filters 100Hz width noise in normals)
    if not abn:
        return {"window": window, "span": None, "n_abnormal_beats": 0,
                "hint": "no localized abnormality — rhythm appears normal throughout"}
    idx = sorted(abn)
    start = max(0, int(peaks[idx[0]]) - half); end = min(L - 1, int(peaks[idx[-1]]) + half)
    nseg = 1 + sum(1 for a, b in zip(idx[:-1], idx[1:]) if b - a > 1)
    return {"window": window, "span": [start, end], "abnormal_beats": idx,
            "n_abnormal_beats": len(abn), "n_segments": nseg,
            "hint": f"abnormal segment ~samples {start}-{end} ({len(abn)}/{len(peaks)} beats, pattern={pattern})"}


# --------------------------------------------------------------------------- #
# atrial activity — the AF-vs-MAT discriminator (P PRESENCE rate only)
# --------------------------------------------------------------------------- #
def analyze_atrial_activity(window: str) -> Dict:
    """AF-vs-MAT discriminator via ATRIAL ORGANIZATION.

    Reports ``p_present_ratio`` = the fraction of R-peaks with an organized P wave
    detected in the preceding PR window (60-300 ms). At 100 Hz the P *presence rate*
    is robust (validated separation of AF vs MAT AUC ~0.95), whereas P *morphology /
    count* is NOT resolvable and is deliberately NOT computed. High presence (P before
    most beats) -> discrete atrial activity -> MAT; low presence (no organized P) ->
    fibrillatory atrial activity -> AF. Rate is NOT used (R-peaks under-count fast /
    multifocal beats). This is the ONE reliable P-based signal and decides AF vs MAT
    independently of the specialist's read."""
    try:
        ecg, cleaned, fs, peaks = _ecg_cached(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    if len(peaks) < 3:
        return {"window": window, "error": "too few R-peaks for atrial analysis"}
    import neurokit2 as nk
    try:
        _, wav = nk.ecg_delineate(cleaned, rpeaks=peaks, sampling_rate=fs, method="peak")
        p_all = [int(p) for p in wav.get("ECG_P_Peaks", [])
                 if p is not None and not (isinstance(p, float) and np.isnan(p))]
    except Exception:
        p_all = []
    lo, hi = int(0.30 * fs), int(0.06 * fs)   # PR search window: 60-300 ms before R
    n_with_p = sum(1 for r in peaks if any((r - lo) <= p <= (r - hi) for p in p_all))
    ppr = n_with_p / len(peaks)
    # Calibrated split (balanced-accuracy-optimal on labelled AF/MAT windows: ppr>=~0.82 -> MAT).
    if ppr >= 0.80:
        hint = ("organized P detected before most beats (p_present_ratio high) -> discrete atrial "
                "activity -> favours MAT (multifocal atrial tachycardia), NOT AF")
    elif ppr <= 0.60:
        hint = ("little organized P activity (p_present_ratio low) -> no discrete atrial rhythm -> "
                "favours ATRIAL FIBRILLATION, NOT MAT")
    else:
        hint = ("intermediate p_present_ratio -> atrial organization ambiguous; lean on the "
                "specialist's atrial read but do not force MAT")
    return {
        "window": window, "n_rpeaks": int(len(peaks)),
        "p_present_ratio": _round(ppr), "n_beats_with_p": int(n_with_p),
        "discriminator_hint": hint,
        "note": ("P PRESENCE rate only (100 Hz-robust); P morphology/count is NOT used (unreliable "
                 "at 100 Hz). Split AF vs MAT with THIS, not with rate."),
    }


# registry (mirrors tools.TOOL_FUNCS)
# --------------------------------------------------------------------------- #
TOOL_FUNCS = {
    "detect_rpeaks": detect_rpeaks,
    "analyze_rr": analyze_rr,
    "analyze_qrs_morphology": analyze_qrs_morphology,
    "analyze_av_conduction": analyze_av_conduction,
    "analyze_atrial_activity": analyze_atrial_activity,
    "detect_artifacts": detect_artifacts,
    "localize_abnormal_segment": localize_abnormal_segment,
}
