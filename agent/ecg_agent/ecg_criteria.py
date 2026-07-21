"""Canonical ECG rhythm criteria — the single source of clinical rules the ECG
agent reasons against (mirrors the PPG graph's DIAGNOSTIC_CRITERIA). Every rule
is phrased in terms of the RELIABLE deterministic ECG tools' fields so the reasoning
LLM cannot invent thresholds:
    analyze_rr             -> hr_bpm, rr_cv, irregularity_pattern, dominant_deviation,
                              fast_regular_run_beats, tachycardia, bradycardia
    analyze_qrs_morphology -> n_ventricular_morphology_beats, ventricular_ectopy  (morphology, 100Hz-robust)
    analyze_av_conduction  -> bradycardia, long_pause, pause_is_multiple, max_rr_ratio  (all R-R-based, P-free)
    analyze_atrial_activity-> p_present_ratio  (P PRESENCE rate; the AF-vs-MAT discriminator, 100Hz-robust)
    detect_artifacts       -> reliable_for_rhythm
NOTE: at 100 Hz P-wave MORPHOLOGY/count is UNRELIABLE and is NOT used (no P:QRS / PR / AV-dissociation /
fibrillatory / P-morphology fields exist). But P PRESENCE rate (analyze_atrial_activity.p_present_ratio) IS
robust and is the AF-vs-MAT discriminator. Other atrial nuance is read from the fine-tuned SPECIALIST's
beat-level observations. Ventricular ectopy is read from QRS MORPHOLOGY outliers (width is too coarse at 100 Hz).
"""

CANDIDATE_CLASSES = ["normal", "atrial fibrillation", "MAT", "SVT", "VT",
                     "PVC", "PAC", "AVB", "SND", "uncertain"]

DIAGNOSTIC_CRITERIA = """CANONICAL ECG CRITERIA — use ONLY these; do NOT invent thresholds. P-waves are NOT
resolvable at 100 Hz and are NOT used: read atrial activity from the SPECIALIST's observations, and resolve
the class from RATE + REGULARITY pattern + PAUSE structure + QRS MORPHOLOGY (all R-R / morphology based).

R-PEAK RELIABILITY GUARD (read FIRST): rate (hr_bpm), bradycardia, and the PAUSE fields (long_pause,
pause_is_multiple, max_rr_ratio) are all derived from R-peak detection, which UNDER-counts fast / multifocal /
low-amplitude beats. A true tachyarrhythmia can therefore read as a slow rate with false "pauses" (e.g. a MAT
detected at ~55 bpm with a 2x "pause"). CONSEQUENCE: do NOT demote or overturn the SPECIALIST's arrhythmia
hypothesis — ESPECIALLY a tachyarrhythmia (MAT / SVT / VT / fast AF) — into a bradyarrhythmia (SND / AVB) or a
different class on the basis of rate / bradycardia / pause signals ALONE. Override the specialist ONLY with
confident INDEPENDENT evidence — e.g. ventricular_ectopy QRS morphology (-> VT/PVC), or
analyze_atrial_activity.p_present_ratio for AF vs MAT (a LOW ratio makes a specialist MAT actually AF; this is
a P-PRESENCE signal, NOT a rate signal, so it is a valid override) — or when the specialist itself is
uncertain. When only the rate/pause evidence conflicts with the specialist's call, KEEP the specialist's class.

RATE (analyze_rr.hr_bpm): 60-100 normal; <60 bradycardia; >100 tachycardia.

REGULARITY (analyze_rr.irregularity_pattern) — the isolated-vs-AF discriminator:
- "distributed": irregularity spread across MANY beats (>=3 deviating intervals, rr_cv>0.12) -> sustained
  irregularly-irregular rhythm -> AF or MAT. (A large single ΔRR does NOT by itself mean ectopy — in AF many
  beats vary AND one ΔRR is large; that is still distributed.)
  EXCEPTION: if analyze_rr.fast_regular_run_beats is LARGE (a sustained regular fast run covers most of the
  window), that run EXCLUDES AF/MAT (neither can sustain a regular run) — a "distributed" reading is then just
  R-peak drop-out at a fast rate faking irregularity, and the rhythm is a REGULAR NARROW TACHYCARDIA (SVT).
- "isolated": ONE dominant deviation on an OTHERWISE-REGULAR rhythm. Read analyze_rr.dominant_deviation:
    * "premature" (a SHORT R-R, an early beat)  -> a single PREMATURE beat -> PVC vs PAC (see MORPHOLOGY).
    * "pause"     (a LONG R-R, a missing beat)  -> a dropped beat or sinus pause -> AVB vs SND (see BRADY/PAUSE).
  Do NOT default an isolated PAUSE to PVC/PAC — a pause is a bradyarrhythmia sign, not premature ectopy.
- "indeterminate"/regular: consistent with sinus, SVT, VT (all regular) — separate by rate + morphology + run.

AF vs MAT (both distributed + narrow; the discriminator is ATRIAL ORGANIZATION, read from
analyze_atrial_activity.p_present_ratio — the ONE reliable atrial signal at 100 Hz. P MORPHOLOGY / count is
NOT resolvable and is NOT used, but P PRESENCE rate is robust):
- HIGH p_present_ratio (~>=0.8): an organized P wave precedes most beats -> discrete multifocal atrial
  activity -> MAT.
- LOW p_present_ratio (~<=0.6): no organized P before the beats -> fibrillatory atrial activity -> ATRIAL
  FIBRILLATION.
- This decides AF vs MAT REGARDLESS of the specialist's read AND regardless of rate: a specialist MAT with LOW
  p_present_ratio is AF; a specialist AF with HIGH p_present_ratio is MAT. Do NOT use the R-peak rate to split
  them (it under-counts fast/multifocal beats and reads falsely low). Overturn to VT only on a sustained QRS
  ventricular-morphology run. An intermediate p_present_ratio (~0.6-0.8) is ambiguous — lean on the
  specialist's atrial read, do not force MAT.

VENTRICULAR ECTOPY (analyze_qrs_morphology.ventricular_ectopy / n_ventricular_morphology_beats) — the QRS
hallmark of a ventricular beat is a MORPHOLOGY distinct from the sinus template (width is too coarse at 100 Hz,
so do NOT use median_qrs_ms / qrs_wide / n_wide_complex_beats for the call):
- PVC: dominant_deviation="premature" WITH a ventricular-morphology beat (n_ventricular_morphology_beats>=1)
  -> a wide/bizarre early beat. A premature beat with NO ventricular-morphology outlier is a PAC (atrial).
- VT: SEVERAL ventricular-morphology beats (n_ventricular_morphology_beats>=3) at rate >100 -> a run of
  ventricular beats. Ventricular morphology + fast + regular run -> VT.

REGULAR NARROW TACHYCARDIA (fast + few/no ventricular-morphology beats):
- SVT: a SUSTAINED regular fast run that covers MOST of the window -> analyze_rr.fast_regular_run_beats is a
  LARGE FRACTION of n_rpeaks (~>=0.7) with a NARROW QRS (no ventricular_ectopy). Such a sustained regular run
  EXCLUDES AF and MAT (both are irregularly irregular), so read it as a REGULAR NARROW TACHYCARDIA even if
  rr_cv / irregularity_pattern say "distributed" or the median rate reads <100 — at fast rates R-peak drop-outs
  corrupt rr_cv and HALVE the median rate, so TRUST THE RUN over rr_cv / pattern / median. Then split SVT vs
  SINUS TACHYCARDIA with analyze_atrial_activity.p_present_ratio: LOW (~<=0.6, little organized / retrograde P)
  -> SVT; HIGH (~>=0.8, organized P before most beats) -> SINUS TACHYCARDIA = NORMAL, not SVT. Do NOT defer a
  clear sustained regular narrow run to the specialist's AF read. A SHORT run (fast_regular_run_beats a small
  fraction of the beats) does NOT qualify — that is a coincidental stretch in an otherwise irregular rhythm;
  keep AF/MAT.

BRADY / PAUSE — SND vs AVB by PAUSE STRUCTURE (analyze_av_conduction, all R-R-based, P-free):
- AVB (AV block): a long pause that is ~an INTEGER MULTIPLE of the cycle (pause_is_multiple=true) -> a dropped
  conducted beat.
- SND (sinus node dysfunction): bradycardia and/or a sinus pause/arrest that is NOT a clean multiple
  (long_pause=true, pause_is_multiple=false). SND REQUIRES a POSITIVE sinus pause/arrest: EITHER long_pause=true (pause_is_multiple=false) OR the SPECIALIST explicitly describing a sinus pause/arrest in its beat-level read. The R-R pause tool is blunt (1.8x threshold, R-R-only) and MISSES the short/incomplete pauses the specialist reads from the waveform, so WHEN THE SPECIALIST REPORTS A SINUS PAUSE/ARREST, KEEP SND even if long_pause=false. Conversely, bradycardia ALONE (slow but regular sinus, NO pause and NO specialist-reported pause/arrest) is BENIGN SINUS BRADYCARDIA = normal, NOT SND. AVB when the
  pause is a clean multiple. A pure short-window sinus bradycardia with NO pause may be benign slow sinus and
  is NOT confirmable as SND — say so. A pause/dropped beat is significant; do not call it benign.

SIGNAL QUALITY (detect_artifacts.reliable_for_rhythm): treat the window as artifact-driven ONLY when this is
false. Do NOT explain away a real anomaly as artifact when reliable_for_rhythm=true.

GROUNDING: cite ONLY values/flags that appear in the tool outputs or the specialist's observations. When the
distinction genuinely cannot be made from rate/regularity/morphology/pause-structure + the specialist's read,
say so and keep the live differential — 'uncertain' is an acceptable conclusion."""
