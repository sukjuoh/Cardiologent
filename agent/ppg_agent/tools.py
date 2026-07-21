"""Deterministic PPG analysis tools.

These run real signal processing (NeuroKit2 / SciPy / NumPy) on the raw PPG
waveform. They are *deterministic*: same window in, same numbers out, and they
can be re-called freely inside the ReAct loop. Their job is to let the reasoning
LLM independently verify (or contradict) the specialist's free-text description
without the LLM ever seeing the raw signal.

Every tool takes a ``window`` id and returns a JSON-serialisable dict.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import numpy as np
from scipy import signal as sp_signal

from .signal_io import FS, SignalNotFound, load_window

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _round(x, n=3):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_round(v, n) for v in np.asarray(x).tolist()]
    return round(float(x), n)


# --------------------------------------------------------------------------- #
# peak detection
# --------------------------------------------------------------------------- #
def detect_peaks(window: str, method: str = "elgendi") -> Dict:
    """Independently detect systolic peaks in the raw PPG (NeuroKit2).

    Returns detected peak sample indices, beat count, and how they compare to
    the peaks stored with the window (a cross-check on the specialist's input).
    """
    try:
        w = load_window(window)
    except SignalNotFound as e:
        return {"error": str(e)}

    import neurokit2 as nk

    try:
        cleaned = nk.ppg_clean(w.ppg, sampling_rate=w.fs)
        info = nk.ppg_findpeaks(cleaned, sampling_rate=w.fs, method=method)
        peaks = np.asarray(info["PPG_Peaks"], dtype=int)
    except Exception as e:  # NeuroKit can choke on very short/flat windows
        peaks = _fallback_peaks(w.ppg, w.fs)
        method = f"scipy_fallback ({type(e).__name__})"

    stored = np.asarray(w.stored_peaks, dtype=int)
    return {
        "window": w.window_id,
        "method": method,
        "fs": w.fs,
        "n_peaks_detected": int(len(peaks)),
        "peak_indices": peaks.tolist(),
        "n_peaks_stored": int(len(stored)),
        "matches_stored_within_50ms": _peak_agreement(peaks, stored, tol=int(0.05 * w.fs)),
        "duration_s": _round(w.duration_s),
    }


def _fallback_peaks(ppg: np.ndarray, fs: int) -> np.ndarray:
    x = ppg - np.median(ppg)
    distance = max(1, int(0.3 * fs))  # refractory ~300 ms (max ~200 bpm)
    peaks, _ = sp_signal.find_peaks(x, distance=distance, prominence=np.std(x) * 0.3)
    return peaks


def _peak_agreement(a: np.ndarray, b: np.ndarray, tol: int) -> Optional[float]:
    if len(a) == 0 or len(b) == 0:
        return None
    matched = sum(1 for p in a if np.min(np.abs(b - p)) <= tol)
    return _round(matched / max(len(a), len(b)))


# --------------------------------------------------------------------------- #
# rhythm / R-R analysis
# --------------------------------------------------------------------------- #
def analyze_rr(window: str, use_stored_peaks: bool = True) -> Dict:
    """Compute rhythm metrics from peak-to-peak intervals.

    Returns HR, median R-R, R-R CV, beat-to-beat ΔRR series and the largest
    |ΔRR| -- the quantities clinicians use to judge rhythm regularity.
    """
    try:
        w = load_window(window)
    except SignalNotFound as e:
        return {"error": str(e)}

    if use_stored_peaks and len(w.stored_peaks) >= 3:
        peaks = np.asarray(w.stored_peaks, dtype=int)
        src = "stored_peaks"
    else:
        d = detect_peaks(window)
        peaks = np.asarray(d.get("peak_indices", []), dtype=int)
        src = "detected_peaks"

    if len(peaks) < 3:
        return {"window": w.window_id, "error": "too few peaks for rhythm analysis", "n_peaks": int(len(peaks))}

    rr = np.diff(peaks) / w.fs  # seconds
    drr = np.diff(rr)
    median_rr = float(np.median(rr))
    cv = float(np.std(rr) / np.mean(rr)) if np.mean(rr) > 0 else None
    max_abs_drr = float(np.max(np.abs(drr))) if len(drr) else 0.0

    # Isolated vs distributed irregularity -- the key ectopy-vs-AF discriminator.
    # "isolated" = ONE dominant deviation on an OTHERWISE-REGULAR rhythm (a single ectopic beat OR a
    # single dropped-beat/pause). AF ALSO produces a large single ΔRR, so a big `dom` alone must NOT
    # force "isolated" -- it does so only when the REST is regular (few other deviating intervals);
    # sustained spread irregularity (many deviating intervals + raised CV) is "distributed" = AF-like.
    # (The prior logic keyed on `dom > 0.5` FIRST and mislabelled ~half of true AF as isolated ectopy.)
    dev = np.abs(rr - median_rr) / median_rr if median_rr > 0 else np.zeros_like(rr)
    n_irreg = int(np.sum(dev > 0.15))
    dom = (max_abs_drr / median_rr) if median_rr > 0 else 0.0  # dominant-deviation magnitude
    if dom > 0.5 and n_irreg <= 2:
        pattern = "isolated"          # one dominant deviation, rest regular -> single ectopic OR pause
    elif n_irreg >= 3 and (cv or 0) > 0.12:
        pattern = "distributed"       # spread across many beats -> AF-like
    else:
        pattern = "indeterminate"

    # For an isolated/dominant deviation: PREMATURE (short R-R -> an early ectopic) vs PAUSE (long R-R
    # -> a dropped/skipped beat). PPG cannot see QRS, so an ectopic stays merged PVC/PAC; a PAUSE with
    # bradycardia points to a bradyarrhythmia (SND / AV block) instead of premature ectopy.
    dominant_deviation = "none"
    if len(rr) and median_rr > 0:
        idx = int(np.argmax(dev))
        if dev[idx] > 0.15:
            dominant_deviation = "pause" if rr[idx] > median_rr else "premature"

    # RR-pause structure (a skipped pulse): a long R-R ~an integer multiple of the cycle = a dropped
    # beat (AV block); bradycardia with a non-multiple pause = sinus pause (SND). Read from pulse
    # intervals only (PPG cannot resolve P/QRS, so AVB vs SND stays a hedged bradyarrhythmia call).
    ratios = (rr / median_rr) if median_rr > 0 else np.ones_like(rr)
    max_rr_ratio = float(np.max(ratios)) if len(ratios) else None
    long_idx = [i for i, x in enumerate(ratios) if x > 1.8]
    long_pause = bool(len(long_idx) >= 1)
    pause_is_multiple = bool(any(min(abs(ratios[i] - 2.0), abs(ratios[i] - 3.0)) < 0.25 for i in long_idx))
    hr_val = 60.0 / median_rr if median_rr > 0 else None
    bradycardia = bool(hr_val is not None and hr_val < 60)

    # Longest run of CONSECUTIVE fast (>100 bpm, R-R < 0.60 s) AND locally-regular (<20% beat-to-beat
    # change) intervals -> a sustained regular-fast pulse RUN (SVT burst), robust to a paroxysm that
    # starts/stops inside the window. Does NOT separate SVT from sinus tachycardia on its own.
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
        "window": w.window_id,
        "peak_source": src,
        "n_beats": int(len(peaks)),
        "hr_bpm": _round(hr_val),
        "median_rr_s": _round(median_rr),
        "rr_std_s": _round(np.std(rr)),
        "rr_cv": _round(cv),
        "max_abs_drr_s": _round(max_abs_drr),
        "max_drr_pct_of_median": _round(100 * max_abs_drr / median_rr) if median_rr > 0 else None,
        "n_irregular_intervals": n_irreg,
        "irregularity_pattern": pattern,
        "dominant_deviation": dominant_deviation,
        "fast_regular_run_beats": fast_regular_run_beats,
        "max_rr_ratio": _round(max_rr_ratio),
        "long_pause": long_pause,
        "pause_is_multiple": pause_is_multiple,
        "bradycardia": bradycardia,
        "rr_intervals_s": _round(rr),
        "drr_series_s": _round(drr),
        "rr_histogram": _rr_histogram(rr),
    }


def _rr_histogram(rr: np.ndarray, bins: int = 6) -> Dict:
    counts, edges = np.histogram(rr, bins=bins)
    return {"counts": counts.tolist(), "bin_edges_s": _round(edges)}


# --------------------------------------------------------------------------- #
# beat morphology
# --------------------------------------------------------------------------- #
def analyze_morphology(window: str, beats: Optional[List[int]] = None) -> Dict:
    """Per-beat amplitude and pause analysis around (optionally specified) beats.

    Flags amplitude drops and compensatory pauses -- the PPG fingerprints of
    ectopic beats (e.g. a PVC: small/absent pulse + long following interval).
    """
    try:
        w = load_window(window)
    except SignalNotFound as e:
        return {"error": str(e)}

    peaks = np.asarray(w.stored_peaks, dtype=int)
    if len(peaks) < 3:
        return {"window": w.window_id, "error": "too few peaks", "n_peaks": int(len(peaks))}

    amps = w.ppg[np.clip(peaks, 0, len(w.ppg) - 1)]
    baseline_amp = float(np.median(amps))
    rr = np.diff(peaks) / w.fs
    median_rr = float(np.median(rr))

    # Always scan ALL beats for ectopy so a mis-specified beat index (e.g. 1- vs
    # 0-based confusion over "the 5th beat") can never hide a real finding.
    findings = []
    n = len(peaks)
    for i in range(n):
        amp = float(amps[i])
        amp_ratio = amp / baseline_amp if baseline_amp else None
        post_rr = float(rr[i]) if i < len(rr) else None      # interval AFTER this beat
        pre_rr = float(rr[i - 1]) if i >= 1 else None         # interval BEFORE this beat
        pause_ratio = (post_rr / median_rr) if (post_rr and median_rr) else None
        pre_ratio = (pre_rr / median_rr) if (pre_rr and median_rr) else None
        edge_beat = (i == 0 or i == n - 1)                    # first/last: missing pre/post context
        # 'premature' = the beat arrives EARLY (short preceding interval); a true ectopic is
        # premature THEN compensated. Edge beats cannot establish prematurity reliably.
        premature = pre_ratio is not None and pre_ratio < 0.85
        findings.append({
            "beat": i,
            "peak_index": int(peaks[i]),
            "amplitude": _round(amp),
            "amplitude_vs_baseline": _round(amp_ratio),
            "amplitude_drop": amp_ratio is not None and amp_ratio < 0.6,
            "pre_interval_s": _round(pre_rr),
            "pre_interval_vs_median": _round(pre_ratio),
            "premature": premature,
            "post_interval_s": _round(post_rr),
            "post_interval_vs_median": _round(pause_ratio),
            "compensatory_pause": pause_ratio is not None and pause_ratio > 1.25,
            "edge_beat": edge_beat,
        })

    flagged = [f["beat"] for f in findings if f["amplitude_drop"] or f["compensatory_pause"]]
    # Low-confidence flags: an edge beat (no pre/post context) or a beat flagged by a pause
    # but NOT actually premature -> prematurity can't be confirmed, may be an edge effect /
    # sinus variation rather than a true ectopic.
    low_conf = [b for b in flagged if findings[b]["edge_beat"]
                or (findings[b]["compensatory_pause"] and not findings[b]["premature"])]
    # If the caller asked about specific beats, surface just those for convenience
    # (0-based indices), but detection above is global.
    highlighted = None
    if beats is not None:
        highlighted = [findings[i] for i in beats if 0 <= i < len(findings)]

    if flagged:
        summary = (f"{len(flagged)} ectopic-like beat(s) flagged at beat-INDEX {flagged} "
                   f"(this is a list of indices, NOT a count; e.g. [0] = the first beat is flagged)")
    else:
        summary = "0 ectopic-like beats — NONE flagged (empty list [])"
    note = ""
    if low_conf:
        note = (f"LOW-CONFIDENCE: flagged beat(s) {low_conf} are edge beats (first/last) or pauses without "
                f"a confirmable premature (early) preceding interval — prematurity cannot be established, so "
                f"this may be an edge effect / sinus variation rather than a true ectopic. Do NOT treat as a "
                f"confident isolated ectopy on its own.")
    return {
        "window": w.window_id,
        "n_beats": int(len(peaks)),
        "indexing": "0-based; 'the Nth beat' = index N-1",
        "baseline_amplitude": _round(baseline_amp),
        "median_rr_s": _round(median_rr),
        "n_ectopic_like": len(flagged),
        "ectopic_like_beats": flagged,
        "ectopic_summary": summary,
        "ectopic_confidence_note": note,
        "low_confidence_beats": low_conf,
        "beats": findings,
        "requested_beats": highlighted,
    }


# --------------------------------------------------------------------------- #
# signal quality / artifact
# --------------------------------------------------------------------------- #
def detect_artifacts(window: str) -> Dict:
    """Estimate PPG signal quality: SNR, flatline, clipping, baseline wander.

    Low quality means ectopic-looking patterns may be motion artifact rather
    than true arrhythmia -- a reason to recommend re-measurement / ECG.
    """
    try:
        w = load_window(window)
    except SignalNotFound as e:
        return {"error": str(e)}

    x = w.ppg.astype(float)
    n = len(x)
    if n < w.fs:
        return {"window": w.window_id, "error": "window too short for quality estimate", "n_samples": n}

    # SNR / band powers from the PSD, with DC excluded (the raw PPG carries a
    # large DC offset that must NOT be counted as noise).
    f, pxx = sp_signal.welch(x, fs=w.fs, nperseg=min(n, 256), detrend="constant")
    pulse_band = (f >= 0.5) & (f <= 8.0)      # physiologic pulse
    high_band = f > 8.0                        # high-frequency noise
    low_band = (f > 0) & (f < 0.5)             # baseline wander
    p_pulse = float(np.trapz(pxx[pulse_band], f[pulse_band])) + 1e-12
    p_high = float(np.trapz(pxx[high_band], f[high_band])) + 1e-12
    p_low = float(np.trapz(pxx[low_band], f[low_band]))
    snr_db = 10.0 * np.log10(p_pulse / p_high)
    wander_ratio = p_low / p_pulse

    # Flatline = sustained near-constant *runs* (sensor dropout), not the normal
    # smooth diastolic decay. Segment into 0.2 s windows; a segment is flat if
    # its peak-to-peak is a tiny fraction of the global range.
    rng = np.ptp(x) + 1e-9
    seg = max(1, int(0.2 * w.fs))
    nseg = n // seg
    if nseg:
        segs = x[: nseg * seg].reshape(nseg, seg)
        seg_ptp = np.ptp(segs, axis=1)
        flat_frac = float(np.mean(seg_ptp < 0.02 * rng))
    else:
        flat_frac = 0.0
    clip_frac = float(np.mean((x >= x.max() - 0.005 * rng) | (x <= x.min() + 0.005 * rng)))

    # Quality verdict is SNR-dominant: a high-SNR window with a brief flat
    # segment is far more likely a physiologic low-amplitude/ectopic beat than a
    # motion artifact, so flatline alone must NOT downgrade a clean signal.
    reasons = []
    if snr_db < 8:
        quality = "poor"; reasons.append(f"low SNR {snr_db:.1f} dB")
    elif snr_db < 12:
        quality = "fair"; reasons.append(f"moderate SNR {snr_db:.1f} dB")
    else:
        quality = "good"
    if clip_frac > 0.15:
        quality = "poor"; reasons.append(f"clipping {clip_frac:.0%}")
    if flat_frac > 0.4 and snr_db < 12:
        quality = "poor"; reasons.append(f"sustained flatline {flat_frac:.0%}")
    if wander_ratio > 2:
        reasons.append(f"baseline wander x{wander_ratio:.1f}")
    # Report a brief flat fraction as a NOTE, not an artifact verdict.
    flat_note = (f"flat/low-amp segments {flat_frac:.0%} (may be ectopic beats, "
                 f"not necessarily artifact)") if flat_frac > 0.1 else None

    return {
        "window": w.window_id,
        "snr_db": _round(snr_db, 1),
        "flatline_fraction": _round(flat_frac),
        "clipping_fraction": _round(clip_frac),
        "baseline_wander_ratio": _round(wander_ratio),
        "quality": quality,
        "reliable_for_rhythm": snr_db >= 12 and clip_frac <= 0.15,
        "reasons": reasons or ["clean pulse band"],
        "note": flat_note,
    }


# --------------------------------------------------------------------------- #
# heart-rate variability
# --------------------------------------------------------------------------- #
def analyze_hrv(window: str) -> Dict:
    """Heart-rate-variability metrics (autonomic balance) from peak intervals.

    Time-domain (SDNN/RMSSD/pNN50) and Poincaré (SD1/SD2) are computed. NOTE:
    these PPG windows are short (~10-15 s), so values are indicative, not a
    substitute for the 5-min standard; frequency-domain LF/HF needs minutes of
    data and is therefore NOT reported. ``reliability`` flags this.
    """
    try:
        w = load_window(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    peaks = np.asarray(w.stored_peaks, dtype=int)
    if len(peaks) < 4:
        return {"window": w.window_id, "error": "too few beats for HRV", "n_beats": int(len(peaks))}

    rr_ms = np.diff(peaks) / w.fs * 1000.0
    diff = np.diff(rr_ms)
    # HRV is only interpretable on artifact-free SINUS rhythm. A dominant ectopic
    # interval or AF inflates SDNN/RMSSD and makes the autonomic read meaningless.
    med = np.median(rr_ms)
    confounded = bool(med > 0 and np.max(np.abs(diff)) / med > 0.4)
    sdnn = float(np.std(rr_ms, ddof=1))
    rmssd = float(np.sqrt(np.mean(diff ** 2)))
    pnn50 = float(np.mean(np.abs(diff) > 50) * 100)
    # Poincaré
    sd1 = float(np.sqrt(0.5) * np.std(diff, ddof=1))
    sd2 = float(np.sqrt(max(2 * sdnn ** 2 - 0.5 * np.std(diff, ddof=1) ** 2, 0.0)))
    ratio = float(sd1 / sd2) if sd2 > 0 else None

    if rmssd > 50:
        autonomic = "parasympathetic_dominant"   # high vagal tone
    elif rmssd < 20:
        autonomic = "sympathetic_dominant"        # low HRV / stress
    else:
        autonomic = "balanced"

    n = int(len(rr_ms))
    reliable = (not confounded) and n >= 30   # needs sinus rhythm AND adequate length
    if confounded:
        autonomic = "uninterpretable (ectopy/AF present)"
        reliability = "INVALID — ectopic/irregular beats inflate HRV; exclude ectopy first"
    elif n < 30:
        reliability = "low (short window; use a 5-min recording for clinical HRV)"
    else:
        reliability = "moderate"
    return {
        "window": w.window_id,
        "reliable": reliable,                 # ReAct should not report HRV values when False
        "reason": (None if reliable else
                   ("ectopic/irregular beats present" if confounded else "window too short (<30 beats)")),
        "n_rr": n,
        "sdnn_ms": _round(sdnn, 1),
        "rmssd_ms": _round(rmssd, 1),
        "pnn50_pct": _round(pnn50, 1),
        "sd1_ms": _round(sd1, 1),
        "sd2_ms": _round(sd2, 1),
        "sd1_sd2_ratio": _round(ratio),
        "autonomic_state": autonomic,
        "confounded_by_ectopy": confounded,
        "frequency_domain": "not reported (requires minutes of data)",
        "reliability": reliability,
    }


# --------------------------------------------------------------------------- #
# respiration (PPG baseline modulation, RIIV)
# --------------------------------------------------------------------------- #
def analyze_respiration(window: str) -> Dict:
    """Estimate respiratory rate from PPG respiratory-induced intensity
    variation (slow 0.1-0.5 Hz baseline modulation)."""
    try:
        w = load_window(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    x = w.ppg.astype(float)
    n = len(x)
    if n < 4 * w.fs:
        return {"window": w.window_id, "error": "window too short for respiration (<4 s)", "n_samples": n}

    sos = sp_signal.butter(2, [0.1, 0.5], btype="band", fs=w.fs, output="sos")
    resp = sp_signal.sosfiltfilt(sos, x - np.mean(x))
    # Count respiratory cycles directly (peak-to-peak), more robust than coarse
    # FFT bins on a short window.
    rpeaks, _ = sp_signal.find_peaks(resp, distance=int(1.5 * w.fs))  # >=1.5 s apart
    dur_s = n / w.fs
    if len(rpeaks) >= 2:
        cycle_s = float(np.mean(np.diff(rpeaks)) / w.fs)
        resp_rate = 60.0 / cycle_s
        regularity = _round(1.0 - np.std(np.diff(rpeaks)) / (np.mean(np.diff(rpeaks)) + 1e-9))
    else:
        resp_rate = len(rpeaks) / dur_s * 60.0
        regularity = None
    n_cycles = int(len(rpeaks))
    # honesty: a ~10-15 s window holds only ~2-4 breaths -> estimate is coarse.
    reliable = dur_s >= 30 and n_cycles >= 6
    return {
        "window": w.window_id,
        "resp_rate_bpm": _round(resp_rate, 1),
        "n_resp_cycles_observed": n_cycles,
        "window_duration_s": _round(dur_s, 1),
        "resp_regularity": regularity,
        "tachypnea": resp_rate > 20 if reliable else None,
        "bradypnea": resp_rate < 12 if reliable else None,
        "reliability": "moderate" if reliable else
                       f"low — only {n_cycles} breaths in {dur_s:.0f}s; estimate, not a clinical RR",
    }


# --------------------------------------------------------------------------- #
# pulse-wave analysis (arterial stiffness from morphology)
# --------------------------------------------------------------------------- #
def analyze_pulse_wave(window: str) -> Dict:
    """Arterial-stiffness pulse-wave analysis from PPG morphology.

    Per beat, locates the systolic peak (P1) and the reflected/diastolic peak
    (P2, after the dicrotic notch) and the SDPPG a/b waves, to derive:
      - Reflection Index   RI = P2/P1 x100        (peripheral reflection)
      - Augmentation Index AIx = (P2-P1)/P1 x100   (arterial stiffness; rises with age/HTN)
      - Stiffness Index    SI = height / ΔT(P1→P2) (m/s; needs patient height)
      - crest time, pulse width, SDPPG b/a ratio & aging index
    All are PPG surrogates, not calibrated tonometry. Most relevant in older /
    hypertensive / vascular patients.
    """
    try:
        w = load_window(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    x = w.ppg.astype(float)
    peaks = np.asarray(w.stored_peaks, dtype=int)
    if len(peaks) < 3 or len(x) < 2 * w.fs:
        return {"window": w.window_id, "error": "insufficient data for pulse-wave analysis"}

    sos = sp_signal.butter(4, 8.0, btype="low", fs=w.fs, output="sos")
    s = sp_signal.sosfiltfilt(sos, x)
    crest_times, widths, ba_ratios, aging_idx = [], [], [], []
    ri_list, aix_list, dt_list = [], [], []

    for i in range(1, len(peaks)):
        sysp = peaks[i]
        lo = max(peaks[i - 1], sysp - int(0.6 * w.fs))
        hi = min(len(s) - 1, sysp + int(0.6 * w.fs))
        if sysp - lo < int(0.1 * w.fs) or hi - sysp < int(0.1 * w.fs):
            continue
        foot = lo + int(np.argmin(s[lo:sysp + 1]))
        base = s[foot]
        p1 = float(s[sysp] - base)            # systolic amplitude from foot
        crest_times.append((sysp - foot) / w.fs * 1000.0)

        # pulse width at half systolic height
        beat = s[foot:hi + 1]
        half = base + p1 / 2.0
        above = np.where(beat >= half)[0]
        if len(above) >= 2:
            widths.append((above[-1] - above[0]) / w.fs * 1000.0)

        # P2 = diastolic/reflected peak: first local max after the dicrotic notch
        tail = s[sysp:hi + 1]
        p2_amp, dt_ms = None, None
        if len(tail) > 5:
            dtail = np.gradient(tail)
            notch = None
            for k in range(1, len(dtail) - 1):
                if dtail[k - 1] < 0 and dtail[k] >= 0:   # local minimum (notch)
                    notch = k
                    break
            if notch is not None:
                after = tail[notch:]
                if len(after) > 2:
                    j = int(np.argmax(after))
                    p2_idx = sysp + notch + j
                    p2_amp = float(s[p2_idx] - base)
                    dt_ms = (p2_idx - sysp) / w.fs * 1000.0
        if p2_amp is not None and p1 > 1e-6:
            ri_list.append(p2_amp / p1 * 100.0)
            aix_list.append((p2_amp - p1) / p1 * 100.0)
            if dt_ms and dt_ms > 0:
                dt_list.append(dt_ms)

        # SDPPG a/b waves (acceleration PPG)
        d2 = np.gradient(np.gradient(s[foot:min(len(s), sysp + int(0.5 * w.fs))]))
        if len(d2) > 3:
            a_amp = float(np.max(d2)); b_amp = float(np.min(d2))
            if abs(a_amp) > 1e-9:
                ba_ratios.append(b_amp / a_amp)
                aging_idx.append(b_amp / a_amp)

    if not crest_times:
        return {"window": w.window_id, "error": "no analysable beats"}

    # Stiffness Index from patient height (SI = height / ΔT)
    si_ms = None
    try:
        from .metadata import get_patient_meta
        h_cm = get_patient_meta(window).get("height_cm")
        if h_cm and dt_list:
            si_ms = (h_cm / 100.0) / (float(np.median(dt_list)) / 1000.0)
    except Exception:
        pass

    ba = float(np.median(ba_ratios)) if ba_ratios else None
    aix = float(np.median(aix_list)) if aix_list else None
    stiffness = "increased" if ((ba is not None and ba > -0.6) or (aix is not None and aix > 0)) else "normal"
    return {
        "window": w.window_id,
        "n_beats_analysed": len(crest_times),
        "crest_time_ms": _round(np.median(crest_times), 1),
        "pulse_width_ms": _round(np.median(widths), 1) if widths else None,
        "reflection_index_pct": _round(np.median(ri_list), 1) if ri_list else None,
        "augmentation_index_pct": _round(aix, 1) if aix is not None else None,
        "stiffness_index_ms": _round(si_ms, 2) if si_ms is not None else None,
        "p1_p2_dt_ms": _round(np.median(dt_list), 1) if dt_list else None,
        "sdppg_b_a_ratio": _round(ba),
        "aging_index": _round(np.median(aging_idx)) if aging_idx else None,
        "arterial_stiffness": stiffness,
        "n_beats_with_reflection": len(ri_list),
        "note": "PPG-derived surrogates (RI/AIx/SI), not calibrated tonometry; "
                "P2 detection is unreliable on short/noisy windows.",
    }


# --------------------------------------------------------------------------- #
# perfusion index
# --------------------------------------------------------------------------- #
def analyze_perfusion(window: str) -> Dict:
    """Perfusion Index (PI = AC/DC x100): peripheral circulation strength."""
    try:
        w = load_window(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    x = w.ppg.astype(float)
    peaks = np.asarray(w.stored_peaks, dtype=int)
    if len(peaks) < 3:
        return {"window": w.window_id, "error": "too few beats for perfusion"}

    dc = float(np.mean(x))
    # AC = median peak-to-trough amplitude across beats
    amps = []
    for i in range(len(peaks) - 1):
        seg = x[peaks[i]:peaks[i + 1]]
        if len(seg) > 1:
            amps.append(float(np.max(seg) - np.min(seg)))
    if not amps or dc == 0:
        return {"window": w.window_id, "error": "cannot compute perfusion"}
    ac = float(np.median(amps))
    pi = ac / abs(dc) * 100.0
    # Clinical PI bands (0.02-20%) assume a calibrated transmittance signal. This
    # stored PPG is filtered/rescaled, so absolute PI is NOT clinically classifiable
    # -- report the value + pulse-strength variability for trend use only.
    pulse_cv = float(np.std(amps) / (np.mean(amps) + 1e-9))
    return {
        "window": w.window_id,
        "perfusion_index_raw_pct": _round(pi, 2),
        "ac_amplitude": _round(ac, 2),
        "dc_level": _round(dc, 2),
        "pulse_amplitude_cv": _round(pulse_cv),
        "perfusion_status": "uncalibrated (absolute PI not clinically classifiable on this signal)",
        "note": "PI here is a relative/trend metric only; clinical low/normal/high bands require a "
                "calibrated raw optical signal and a known probe site.",
    }


def analyze_beat_morphology(window: str) -> Dict:
    """Per-beat WAVEFORM SHAPE analysis — orthogonal to peak timing/amplitude.

    Every other tool is a projection of the peak/interval series; this is the only
    deterministic tool that inspects the actual pulse CONTOUR. It aligns each beat to
    a duration-normalised, amplitude-z-scored template and reports how closely each
    beat's shape matches. That distinguishes a genuinely aberrant beat from a
    normally-shaped beat that is merely mistimed or at the window edge, and a uniform
    (sinus) morphology from a beat-to-beat-variable one (AF / poor signal). It does
    NOT assign an arrhythmia class — 'uncertain' downstream is fine; it only adds a
    shape observation for the reasoning/debate loop to act on.
    """
    try:
        w = load_window(window)
    except SignalNotFound as e:
        return {"error": str(e)}

    peaks = np.asarray(w.stored_peaks, dtype=int)
    if len(peaks) < 4:
        return {"window": w.window_id, "error": "too few beats for shape analysis", "n_beats": int(len(peaks))}
    ppg = np.asarray(w.ppg, dtype=float)
    n = len(ppg)
    med = int(np.median(np.diff(peaks)))
    if med < 4:
        return {"window": w.window_id, "error": "beats too close for shape analysis"}
    half_b, half_a = int(round(0.35 * med)), int(round(0.55 * med))
    L = half_b + half_a
    N = 64  # common resample length

    segs, partial = [], []
    for p in peaks:
        lo, hi = int(p) - half_b, int(p) + half_a
        seg = ppg[max(0, lo):min(n, hi)]
        is_partial = (lo < 0) or (hi > n) or (len(seg) < 0.6 * L)
        if len(seg) < 4:
            segs.append(None); partial.append(True); continue
        r = np.interp(np.linspace(0, 1, N), np.linspace(0, 1, len(seg)), seg)  # duration-normalise
        sd = r.std()
        r = (r - r.mean()) / sd if sd > 1e-9 else r - r.mean()                  # amplitude-normalise (shape only)
        segs.append(r.astype(float)); partial.append(is_partial)

    full = [s for s, pa in zip(segs, partial) if s is not None and not pa]
    pool = full if len(full) >= 3 else [s for s in segs if s is not None]
    if not pool:
        return {"window": w.window_id, "error": "no usable beats for shape analysis"}
    template = np.median(np.vstack(pool), axis=0)
    tnorm = template - template.mean()

    corrs = []
    for s in segs:
        if s is None:
            corrs.append(None); continue
        a = s - s.mean()
        denom = float(np.sqrt((a * a).sum() * (tnorm * tnorm).sum()))
        corrs.append(round(float((a * tnorm).sum() / denom), 3) if denom > 1e-9 else 0.0)

    THRESH = 0.85          # absolute: a contour this dissimilar is aberrant on any cohort
    valid = [(i, c) for i, c in enumerate(corrs) if c is not None]
    full_corrs = [c for i, c in valid if not partial[i]]
    edge_partial = [i for i, c in valid if partial[i]]

    mean_c = round(float(np.mean(full_corrs)), 3) if full_corrs else None
    min_c = round(float(np.min(full_corrs)), 3) if full_corrs else None
    std_c = round(float(np.std(full_corrs)), 3) if full_corrs else None
    med_c = float(np.median(full_corrs)) if full_corrs else None
    # outliers among NON-partial beats only (a clipped edge beat's low corr is NOT trustworthy --
    # same lesson as the morphology edge-beat caveat -> reported separately, not as aberrant).
    # A beat is aberrant if it is dissimilar in ABSOLUTE terms OR clearly below its own cohort
    # (so a mildly-but-clearly deviating ectopic on PPG is not missed by a fixed cut-off).
    outliers = [i for i, c in valid if (not partial[i]) and
                (c < THRESH or (med_c is not None and c < med_c - 0.06 and c < 0.95))]

    # NOTE: labels are deliberately SHAPE-specific (shape_uniform / shape_focal_aberrant /
    # shape_diffuse_aberrant) to NOT collide with analyze_rr's TIMING labels (isolated/distributed).
    # The two axes are different; conflating them caused a real AF false-negative.
    if not full_corrs:
        pattern = "indeterminate"
    elif not outliers and (std_c is not None and std_c < 0.05):
        pattern = "shape_uniform"
    elif len(outliers) <= 2 and (std_c is not None and std_c < 0.12):
        pattern = "shape_focal_aberrant"
    else:
        pattern = "shape_diffuse_aberrant"
    # HARD GUARD repeated everywhere this tool speaks: beat SHAPE is NOT an AF discriminator.
    AF_GUARD = ("SHAPE does NOT confirm or exclude AF: AF is irregular TIMING (see analyze_rr) with beats "
                "that are individually NORMAL-shaped, so uniform/focal shape is CONSISTENT with AF, not "
                "against it. Never argue 'shape is not distributed, therefore not AF' — that conflates the "
                "SHAPE axis with the rhythm TIMING axis.")
    interp = {
        "shape_uniform": "all beats share one pulse contour -> SHAPE is normal/consistent. This says the "
                         "irregularity (if any) is TIMING-only; it does NOT pick AF vs sinus arrhythmia. " + AF_GUARD,
        "shape_focal_aberrant": "uniform contour except 1-2 beats whose SHAPE deviates -> those specific beats "
                                "are genuinely aberrant (a localised morphological anomaly / possible ectopic, "
                                "not mere mistiming/edge). Does NOT specify PVC vs PAC, and does NOT bear on AF. " + AF_GUARD,
        "shape_diffuse_aberrant": "pulse contour varies across MANY beats -> beat-to-beat shape variability "
                                  "(multifocal ectopy or poor signal). Cross-check detect_artifacts. " + AF_GUARD,
        "indeterminate": "not enough clean beats to judge shape.",
    }[pattern]
    summary = (f"{len(outliers)} beat(s) with ABERRANT shape (corr<{THRESH}) at beat-INDEX {outliers}; "
               f"shape pattern={pattern} (SHAPE axis, NOT an AF discriminator)" if outliers
               else f"no aberrant-shape beats (all full beats corr>={THRESH}); shape pattern={pattern} "
                    f"(SHAPE axis, NOT an AF discriminator)")

    return {
        "window": w.window_id,
        "n_beats": int(len(peaks)),
        "segment": "peak-centred cycle, duration-normalised + amplitude z-scored (SHAPE only)",
        "template_corr_per_beat": corrs,              # aligned to beat index 0..n-1 (None if unusable)
        "mean_corr": mean_c, "min_corr": min_c, "corr_std": std_c,
        "n_shape_outliers": len(outliers),
        "shape_outlier_beats": outliers,
        "edge_partial_beats": edge_partial,           # clipped at window edge -> low corr here NOT trustworthy
        "shape_pattern": pattern,
        "shape_summary": summary,
        "interpretation": interp,
        "ppg_caveat": "PPG contour is peripheral and coarse: this leans aberrant-vs-normal and uniform-vs-"
                      "variable, but does NOT reliably separate PVC from PAC (ECG needed). Not a diagnosis.",
    }


def localize_abnormal_segment(window: str) -> Dict:
    """GROUNDING (class-agnostic): locate the contiguous abnormal SEGMENT of the
    arrhythmia as a sample-index span [start,end]. distributed irregularity
    (AF/MAT) -> whole window; isolated ectopy / pause / fast run -> local region.
    span=None when the rhythm is normal throughout. Answers WHERE the abnormality is."""
    try:
        w = load_window(window)
    except SignalNotFound as e:
        return {"error": str(e)}
    peaks = np.asarray(getattr(w, "stored_peaks", np.empty(0, int)), dtype=int)
    L = len(w.ppg); fs = w.fs
    if len(peaks) < 3:
        return {"window": window, "span": None, "n_abnormal_beats": 0, "note": "too few beats"}
    rr = np.diff(peaks) / fs
    med = float(np.median(rr)); half = int(0.5 * med * fs)
    info = analyze_rr(window)
    pattern = info.get("irregularity_pattern", "indeterminate")
    hr = info.get("hr_bpm") or (60.0 / med if med > 0 else 0)
    abn = set()
    if pattern == "distributed":
        abn = set(range(len(peaks)))                       # AF / MAT: whole rhythm abnormal
    else:
        for j, r in enumerate(rr):
            if abs(r - med) > 0.20 * med:
                abn.add(j); abn.add(j + 1)                 # clearly-deviating interval
            if r > 1.5 * med:
                abn.add(j); abn.add(j + 1)                 # pause
        if hr and hr > 100:
            for j, r in enumerate(rr):
                if r < 0.8 * med:
                    abn.add(j); abn.add(j + 1)             # fast run (SVT/VT)
    try:
        m = analyze_morphology(window)
        for b in (m.get("ectopic_like_beats") or []):
            if isinstance(b, int) and 0 <= b < len(peaks):
                abn.add(b)                                  # ectopic beat
    except Exception:
        pass
    if not abn:
        return {"window": window, "span": None, "n_abnormal_beats": 0,
                "hint": "no localized abnormality — rhythm appears normal throughout"}
    idx = sorted(abn)
    start = max(0, int(peaks[idx[0]]) - half); end = min(L - 1, int(peaks[idx[-1]]) + half)
    nseg = 1 + sum(1 for a, b in zip(idx[:-1], idx[1:]) if b - a > 1)
    return {"window": window, "span": [start, end], "abnormal_beats": idx,
            "n_abnormal_beats": len(abn), "n_segments": nseg,
            "hint": f"abnormal segment ~samples {start}-{end} ({len(abn)}/{len(peaks)} beats, pattern={pattern})"}


TOOL_FUNCS = {
    "detect_peaks": detect_peaks,
    "analyze_rr": analyze_rr,
    "analyze_morphology": analyze_morphology,
    "detect_artifacts": detect_artifacts,
    "analyze_respiration": analyze_respiration,
    "analyze_pulse_wave": analyze_pulse_wave,
    "analyze_perfusion": analyze_perfusion,
    "analyze_beat_morphology": analyze_beat_morphology,
    "localize_abnormal_segment": localize_abnormal_segment,
}
