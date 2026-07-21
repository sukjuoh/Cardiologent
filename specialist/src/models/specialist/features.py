# -*- coding: utf-8 -*-
"""features.py -- signal features + CoT (clinical reasoning) extraction (PPG / ECG).

Pure numpy/scipy (no transformers import); shared across the model and any offline precompute.
- extract_ppg_features: PPG morphology (dicrotic recovery) -> R-R + amplitude + recovery view.
- extract_ecg_features: ECG-specific -- R-R timing + **QRS width/shape** + **premature-beat** view.
  (PPG recovery morphology does not apply to ECG and is not used)
"""
import numpy as np
import scipy.signal

FS = 100  # sampling rate (Hz)


ARRHYTHMIA_DESCRIPTIONS = """Arrhythmia Reference:
- Normal: Regular rhythm, 60-100 BPM. R-R CV < 0.10.
- Atrial Fibrillation (AF): Highly irregular R-R intervals (R-R CV > 0.15), no consistent repeating pattern. Beat-to-beat amplitude variability common throughout.
- SVT (Supraventricular Tachycardia): Fast regular rhythm (>100 BPM) in the affected segment. Key marker: abrupt spacing change at onset/offset (compressed → normal intervals or vice versa).
- PVC (Premature Ventricular Contraction): Premature beat with reduced amplitude (amp-drop) followed by a large compensatory pause. Identify by the amp-drop + pause pair.
- PAC (Premature Atrial Contraction): Premature beat (early arrival) followed by a small post-beat pause (sinus node reset). Amplitude near-normal to moderately reduced. PAC vs PVC discriminator: magnitude of post-beat pause (PAC = small, PVC = large).
- Mixed: Two distinct arrhythmia types in separate segments."""

# ECG full 9-class (ungrouped): QRS morphology lets ECG separate PVC/PAC/VT/MAT
ECG_ARRHYTHMIA_DESCRIPTIONS = """Arrhythmia Reference (ECG, QRS morphology resolvable):
- Normal: Regular sinus rhythm, 60-100 BPM, narrow QRS, R-R CV < 0.10.
- Atrial Fibrillation (AF): Irregularly irregular R-R (R-R CV > 0.15), absent P waves, fibrillatory baseline; narrow QRS.
- SVT (Supraventricular Tachycardia): Fast regular narrow-QRS rhythm (>100 BPM), abrupt onset/offset.
- VT (Ventricular Tachycardia): Fast run of WIDE QRS complexes (≥3 consecutive), rate >100 BPM, AV dissociation possible.
- PVC (Premature Ventricular Contraction): Premature WIDE QRS, no preceding P wave, large compensatory pause.
- PAC (Premature Atrial Contraction): Premature NARROW QRS with abnormal/early P wave, small (non-compensatory) pause.
- SND (Sinus Node Dysfunction): Sinus bradycardia/pauses/arrest; slow rate or long sinus pauses.
- MAT (Multifocal Atrial Tachycardia): Irregular tachycardia with ≥3 distinct P-wave morphologies, varying P-P/PR.
- AVB (AV Block): PR prolongation (1st°), dropped QRS (2nd°), or P-QRS dissociation (3rd°).
Note: VT vs MAT and PVC vs PAC are distinguished by QRS width/morphology and P-wave relationship."""


def extract_ppg_features(signal: np.ndarray, labeled_peaks: list = None):
    """PPG features + CoT (min-max normalized, 100 Hz): R-R + amplitude + per-interval recovery morphology."""
    try:
        if labeled_peaks is not None and len(labeled_peaks) >= 2:
            peaks = np.array(labeled_peaks, dtype=int)
        else:
            peaks, _ = scipy.signal.find_peaks(
                signal, height=0.4, distance=int(FS * 60 / 200), prominence=0.15)
        peaks = peaks[(peaks >= 0) & (peaks < len(signal))]
        peak_coords = [(int(p), int(round(float(signal[p]) * 100))) for p in peaks]
        if len(peaks) < 2:
            return ("Detected beats: <2 (insufficient for R-R analysis)",
                    peak_coords, "Insufficient beats detected — cannot perform clinical reasoning.")

        rr        = np.diff(peaks).astype(float)
        rr_sec    = rr / FS
        median_rr = float(np.median(rr_sec)); std_rr = float(np.std(rr_sec))
        cv_rr     = std_rr / median_rr if median_rr > 0 else 0.0
        hr_bpm    = 60.0 / median_rr if median_rr > 0 else 0.0
        num_beats = len(peaks)
        delta_rr  = np.diff(rr_sec); abs_delta_rr = np.abs(delta_rr)
        max_idx   = int(np.argmax(abs_delta_rr)) if len(abs_delta_rr) > 0 else 0
        max_delta_rr  = float(abs_delta_rr[max_idx]) if len(abs_delta_rr) > 0 else 0.0
        rel_max_delta = max_delta_rr / median_rr if median_rr > 0 else 0.0

        rr_seq_str    = "[" + ", ".join(f"{v:.3f}" for v in rr_sec) + "]"
        delta_seq_str = "[" + ", ".join(f"{v:+.3f}" for v in delta_rr) + "]"
        amp_seq_str   = "[" + ", ".join(str(c[1]) for c in peak_coords) + "]"

        if len(abs_delta_rr) > 0:
            p_before = peak_coords[max_idx]; p_after = peak_coords[max_idx + 1]
            p_next = peak_coords[max_idx + 2] if max_idx + 2 < len(peak_coords) else None
            largest_change_str = (f"peak@{p_before[0]}(amp={p_before[1]}) → peak@{p_after[0]}(amp={p_after[1]}): "
                                  f"RR={rr_sec[max_idx]:.3f}s")
            if p_next:
                largest_change_str += (f", then peak@{p_next[0]}(amp={p_next[1]}): RR={rr_sec[max_idx+1]:.3f}s "
                                       f"(ΔRR={delta_rr[max_idx]:+.3f}s, {rel_max_delta*100:.1f}% of median)")
        else:
            largest_change_str = "N/A"

        feature_str = (f"Detected beats: {num_beats}, Est. HR: {hr_bpm:.1f} BPM, "
                       f"Median R-R: {median_rr:.3f} s, R-R std: {std_rr:.3f} s, R-R CV: {cv_rr:.3f}, "
                       f"Max |ΔRR|: {max_delta_rr:.3f} s ({rel_max_delta*100:.1f}% of median)")
        rr_min, rr_max = float(rr_sec.min()), float(rr_sec.max())

        interval_morphology = []
        for j in range(len(peaks) - 1):
            p0, p1 = int(peaks[j]), int(peaks[j + 1])
            segment = signal[p0:p1 + 1]
            trough_val = int(round(float(segment.min()) * 100))
            trough_idx = p0 + int(segment.argmin())
            peak0_amp = int(round(float(signal[p0]) * 100)); peak1_amp = int(round(float(signal[p1]) * 100))
            drop = peak0_amp - trough_val
            recovery_pct = int(round(drop / peak0_amp * 100)) if peak0_amp > 0 else 0
            interval_morphology.append(
                f"  beat{j+1}→beat{j+2}: peak@{p0}(amp={peak0_amp}) "
                f"→ trough@{trough_idx}(val={trough_val}, drop={drop}, recovery={recovery_pct}%) "
                f"→ peak@{p1}(amp={peak1_amp})  RR={rr_sec[j]:.3f}s")
        morphology_str = "\n".join(interval_morphology)

        clinical_reasoning = (
            f"R-R interval sequence (s): {rr_seq_str}\n"
            f"Consecutive ΔRR (s):       {delta_seq_str}\n"
            f"Peak amplitude sequence:   {amp_seq_str}\n\n"
            f"[Perspective A — Local/Relative analysis within this window]\n"
            f"  Largest beat-to-beat ΔRR: {max_delta_rr:.3f} s ({rel_max_delta*100:.1f}% of window median) at {largest_change_str}\n"
            f"  R-R CV (within-window):   {cv_rr:.3f}  (std={std_rr:.3f} s)\n\n"
            f"[Perspective B — Global/Absolute rate profile]\n"
            f"  Median R-R: {median_rr:.3f} s  (≈{hr_bpm:.1f} BPM over {num_beats} beats)\n"
            f"  R-R range:  [{rr_min:.3f} s, {rr_max:.3f} s]  (spread = {rr_max - rr_min:.3f} s)\n\n"
            f"[Perspective C — Waveform morphology per interval]\n"
            f"  (recovery = fraction of peak amplitude lost before next beat; low recovery = signal had not fully descended)\n"
            f"{morphology_str}\n\n"
            f"[Conclusion] Considering the R-R timing, global rate profile, and waveform recovery pattern, ")
        return feature_str, peak_coords, clinical_reasoning
    except Exception:
        return "Feature extraction failed", [], ""


def extract_ecg_features(signal: np.ndarray, labeled_peaks: list = None):
    """ECG features + CoT (min-max normalized, 100 Hz) -- fundamentally different view from PPG:
      - R-R timing + regularity
      - **QRS width** (R-peak half-height width proxy, ms): WIDE (>=120 ms -> ventricular VT/PVC) vs narrow (supraventricular)
      - **premature-beat detection**: short R-R (<0.8x median) followed by a compensatory pause
        -> wide+premature = PVC/VT, narrow+premature = PAC.
    (P-wave analysis is unreliable on a 100 Hz 1D signal; the GT-anchored answer handles that, features provide R-R/QRS evidence)
    """
    try:
        if labeled_peaks is not None and len(labeled_peaks) >= 2:
            peaks = np.array(labeled_peaks, dtype=int)
        else:
            peaks, _ = scipy.signal.find_peaks(
                signal, height=0.4, distance=int(FS * 60 / 200), prominence=0.2)
        peaks = peaks[(peaks >= 0) & (peaks < len(signal))]
        peak_coords = [(int(p), int(round(float(signal[p]) * 100))) for p in peaks]
        if len(peaks) < 2:
            return ("Detected beats: <2 (insufficient for R-R analysis)",
                    peak_coords, "Insufficient beats detected — cannot perform clinical reasoning.")

        rr_sec    = np.diff(peaks).astype(float) / FS
        median_rr = float(np.median(rr_sec)); std_rr = float(np.std(rr_sec))
        cv_rr     = std_rr / median_rr if median_rr > 0 else 0.0
        hr_bpm    = 60.0 / median_rr if median_rr > 0 else 0.0
        num_beats = len(peaks)
        delta_rr  = np.diff(rr_sec); abs_delta = np.abs(delta_rr)
        max_delta = float(abs_delta.max()) if len(abs_delta) else 0.0
        rel_max   = max_delta / median_rr if median_rr > 0 else 0.0
        rr_min, rr_max = float(rr_sec.min()), float(rr_sec.max())

        # QRS width: R-peak half-height (rel_height=0.5) width -> ms. (An R-wave proxy, so absolute ms runs small ->
        #  judge wide/narrow **relative to the window median**. Wider-than-normal beat = ventricular.)
        try:
            widths, _, _, _ = scipy.signal.peak_widths(signal, peaks, rel_height=0.5)
            qrs_ms = [int(round(float(w) * 1000 / FS)) for w in widths]
            median_qrs = int(np.median(qrs_ms)) if qrs_ms else 0
        except Exception:
            qrs_ms, median_qrs = [], 0
        wide_thr = 1.4 * median_qrs if median_qrs > 0 else 1e9   # 40% over median = relatively wide
        n_wide = sum(1 for w in qrs_ms if w > wide_thr)

        # premature: R-R < 80% of median. A following R-R above median indicates a compensatory pause.
        premature = []
        for j in range(len(rr_sec)):
            if median_rr > 0 and rr_sec[j] < 0.80 * median_rr:
                comp = (j + 1 < len(rr_sec)) and (rr_sec[j + 1] > 1.15 * median_rr)
                w = qrs_ms[j + 1] if (j + 1) < len(qrs_ms) else median_qrs
                is_w = w > wide_thr
                premature.append(
                    f"beat{j+2}@peak{int(peaks[j+1])} (RR={rr_sec[j]:.3f}s, "
                    f"QRS≈{w}ms {'wide vs median' if is_w else 'narrow'}, "
                    f"{'compensatory pause after' if comp else 'no full pause'})")
        prem_str = "; ".join(premature) if premature else "none"

        rr_seq  = "[" + ", ".join(f"{v:.3f}" for v in rr_sec) + "]"
        qrs_seq = ("[" + ", ".join(str(w) for w in qrs_ms) + "]") if qrs_ms else "N/A"
        amp_seq = "[" + ", ".join(str(c[1]) for c in peak_coords) + "]"

        feature_str = (
            f"Detected beats: {num_beats}, Est. HR: {hr_bpm:.1f} BPM, "
            f"Median R-R: {median_rr:.3f} s, R-R CV: {cv_rr:.3f}, "
            f"Max |ΔRR|: {max_delta:.3f} s ({rel_max*100:.1f}% of median), "
            f"Median QRS ~{median_qrs} ms, {n_wide} beat(s) notably wider, "
            f"Premature beats: {len(premature)}")
        clinical_reasoning = (
            f"R-R interval sequence (s): {rr_seq}\n"
            f"QRS width per beat (ms):   {qrs_seq}\n"
            f"R-peak amplitude sequence: {amp_seq}\n\n"
            f"[Perspective A — Rhythm regularity]\n"
            f"  R-R CV: {cv_rr:.3f} (std={std_rr:.3f} s); Max |ΔRR|: {max_delta:.3f} s ({rel_max*100:.1f}% of median). "
            f"CV>0.15 with no repeating pattern → AF; sudden ΔRR at onset/offset → SVT run.\n\n"
            f"[Perspective B — Rate profile]\n"
            f"  Median R-R {median_rr:.3f} s (≈{hr_bpm:.1f} BPM over {num_beats} beats); "
            f"R-R range [{rr_min:.3f}, {rr_max:.3f}] s. >100 BPM → tachy(SVT/VT/MAT); <60 or pauses → brady/SND.\n\n"
            f"[Perspective C — QRS morphology (ECG-specific; R-wave half-width proxy, relative to window)]\n"
            f"  Per-beat QRS widths vs window median (~{median_qrs} ms): {n_wide} beat(s) notably wider (>1.4x median). "
            f"Relatively wide beats → ventricular morphology (isolated wide+premature = PVC; sustained wide fast run = VT); "
            f"uniformly narrow → supraventricular.\n\n"
            f"[Perspective D — Premature beats]\n"
            f"  Premature (RR<0.8×median): {prem_str}.\n"
            f"  Wide QRS + compensatory pause → PVC; narrow QRS + small pause → PAC. "
            f"≥3 consecutive wide fast beats → VT.\n\n"
            f"[Conclusion] Combining R-R regularity, rate profile, QRS width, and premature-beat morphology, ")
        return feature_str, peak_coords, clinical_reasoning
    except Exception:
        return "Feature extraction failed", [], ""
