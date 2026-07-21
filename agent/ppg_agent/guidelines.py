"""Guideline knowledge base + retrieval (RAG-lite).

A small, curated set of PPG/arrhythmia interpretation criteria. Retrieval is
TF-IDF cosine over the snippets -- zero training, zero external service, fully
deterministic. The reasoning LLM calls :func:`lookup_guideline` when the
specialist's description raises a question (e.g. "is CV 0.37 abnormal?").

This is intentionally a thin, swappable stand-in: replacing ``GUIDELINES`` with
a real vector store over clinical documents requires no change elsewhere.
"""

from __future__ import annotations

from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Each entry: id, topic, text. Text holds the actual criterion.
GUIDELINES: List[Dict[str, str]] = [
    {
        "id": "rr_cv_threshold",
        "topic": "R-R interval variability (CV) thresholds",
        "text": (
            "R-R interval coefficient of variation (CV) measures rhythm regularity. "
            "CV < 0.05 indicates a regular rhythm (normal sinus). "
            "CV 0.05-0.15 suggests mild irregularity warranting attention. "
            "CV > 0.15 strongly suggests an irregular rhythm such as atrial fibrillation, "
            "especially when sustained across the whole window with no repeating pattern."
        ),
    },
    {
        "id": "afib_ppg",
        "topic": "Atrial fibrillation on PPG",
        "text": (
            "Atrial fibrillation (AF) on PPG appears as irregularly irregular pulse "
            "intervals with no repeating pattern, high R-R CV (typically > 0.15), "
            "and beat-to-beat amplitude variation. Unlike ectopy, AF irregularity is "
            "continuous rather than isolated premature beats. CAVEAT: FREQUENT or patterned "
            "ectopy (atrial/ventricular bigeminy or trigeminy, runs of PACs/PVCs) is the main "
            "cause of PPG AF FALSE POSITIVES — it inflates R-R CV and mimics irregular-irregularity; "
            "wearable PPG specificity drops markedly when premature contractions are frequent "
            "(PMID 35463751; 37363094). Look for a repeating short-long pattern (suggests bigeminy, "
            "NOT AF). PPG can suggest but not confirm AF; ECG is required for diagnosis."
        ),
    },
    {
        "id": "pvc_ppg",
        "topic": "Premature ventricular contraction (PVC) on PPG",
        "text": (
            "A PVC on PPG shows as a premature, often low-amplitude pulse followed by a longer "
            "(commonly > 1.25x median R-R) pause, on an otherwise regular rhythm; a large isolated "
            "max-|delta-RR| at one beat is the classic premature-beat fingerprint. IMPORTANT: this "
            "identifies a premature/ectopic beat but does NOT prove it is ventricular. PPG CANNOT "
            "reliably separate PVC from PAC: (a) reduced pulse amplitude follows ANY premature beat "
            "(shortened diastolic filling -> lower stroke volume), so amplitude drop occurs in BOTH "
            "PVC and PAC and does not discriminate; (b) the full-compensatory- vs non-compensatory-pause "
            "rule is an ECG concept (SA-node reset, judged from P-waves) and on pulse timing alone is "
            "only a SOFT lean with large overlap (interpolated PVCs have no pause; some PACs reset with "
            "a near-compensatory pause). Smartwatch PPG algorithms can flag PAC/PVC (PMID 33028000) but "
            "ECG is required for definitive ventricular-vs-atrial classification. Report 'isolated "
            "ectopy (PVC vs PAC)', state any lean with explicit uncertainty, and recommend ECG."
        ),
    },
    {
        "id": "pac_ppg",
        "topic": "Premature atrial contraction (PAC) on PPG",
        "text": (
            "A PAC is a supraventricular premature beat. On ECG it tends to a shorter "
            "(non-compensatory) pause, but on PPG this and the amplitude change OVERLAP heavily with "
            "PVC and CANNOT reliably separate the two (see PVC entry) — PPG sees pulse timing/amplitude, "
            "not P-waves. An ISOLATED, rare PAC in a young, structurally normal heart is usually benign. "
            "However FREQUENT PACs are NOT a purely benign finding: they are associated with atrial "
            "cardiomyopathy, incident atrial fibrillation and stroke (PMID 35388889), so do not "
            "over-reassure when ectopy is frequent — recommend ECG/ambulatory monitoring."
        ),
    },
    {
        "id": "hr_ranges",
        "topic": "Heart rate normal ranges and brady/tachycardia",
        "text": (
            "Resting heart rate 60-100 BPM is normal. HR < 60 BPM is bradycardia "
            "(often benign in athletes or sleep; clinically significant if symptomatic). "
            "HR > 100 BPM is tachycardia. Per the 2015 ACC/AHA/HRS SVT guideline (PMID 26409259), "
            "SVT is defined by a rate > 100 BPM, NOT > 150; the 150-250 range is only the typical "
            "rate of paroxysmal SVT, while atrial tachycardia often runs ~130-150 BPM. A fast, REGULAR "
            "pulse with low R-R CV therefore warrants an SVT-vs-sinus-tachycardia differential even at "
            "100-150 BPM. Interpret borderline values (e.g. ~50 BPM) in clinical context."
        ),
    },
    {
        "id": "svt_ppg",
        "topic": "Supraventricular tachycardia (SVT) on PPG",
        "text": (
            "SVT on PPG shows a fast, sustained, REGULAR pulse (low R-R CV) with abnormally short "
            "R-R, classically abrupt in onset/offset. Typical paroxysmal SVT is 150-250 BPM, but SVT "
            "(especially atrial tachycardia) frequently presents at ~130-150 BPM, so a >150 cutoff "
            "MISSES real SVT — SVT is defined by rate >100 BPM (2015 ACC/AHA/HRS, PMID 26409259). "
            "Regularity distinguishes SVT from AF. The harder separation is SVT vs SINUS TACHYCARDIA: "
            "PPG cannot resolve P-waves, so favour SVT on very low beat-to-beat variability, abrupt "
            "onset/offset and absence of a physiological trigger; sinus tachycardia keeps some "
            "R-R/respiratory variation and has a plausible cause (fever, pain, exertion). PPG-based "
            "smartwatch/clinical studies report feasible SVT detection (PMID 40440816; multiclass PPG "
            "arrhythmia classification PMID 35322685), but ECG is required to confirm and localise mechanism."
        ),
    },
    {
        "id": "signal_quality",
        "topic": "PPG signal quality and motion artifact",
        "text": (
            "PPG is susceptible to motion artifact that can mimic ectopy or irregular "
            "rhythm. Low SNR (< 10 dB), flatline/dropout segments, or clipping reduce "
            "reliability. When suspected anomalies coincide with poor signal quality, "
            "do not over-call arrhythmia; recommend re-measurement or ECG confirmation."
        ),
    },
    {
        "id": "ppg_limits",
        "topic": "Limitations of PPG for arrhythmia diagnosis",
        "text": (
            "PPG measures peripheral pulse, not cardiac electrical activity. It cannot "
            "distinguish ventricular from supraventricular origin and cannot definitively "
            "diagnose arrhythmia. Any PPG-based anomaly suggestion should be framed as "
            "warranting ECG/cardiology confirmation. PPG-ECG discordance can arise from "
            "peripheral artifact or hemodynamically subtle ectopy."
        ),
    },
    {
        "id": "pvc_burden",
        "topic": "PVC frequency / burden clinical significance",
        "text": (
            "PVCs are very common and increase with age; significance scales with BURDEN, "
            "expressed as % of total beats over 24h (NOT from a single short recording). High "
            "burden (commonly cited > ~10%, risk rising at higher burdens) is associated with a "
            "largely reversible PVC-induced cardiomyopathy (PMID 31122375; AHA statement PMID 32339046); "
            "structural heart disease or heart failure lowers the threshold for concern. CRITICAL "
            "PPG LIMIT: a single ~10-15 s window CANNOT establish hourly count or % burden — do NOT "
            "assign a burden category (or call ectopy 'rare/frequent') from one window. If ectopy is "
            "seen, recommend 24h Holter to quantify burden; flag the count here as window-local only."
        ),
    },
    {
        "id": "hrv_ranges",
        "topic": "Heart-rate variability (HRV) normal ranges and interpretation",
        "text": (
            "HRV reflects autonomic balance. On a standard 5-min recording, SDNN ~50 ms and "
            "RMSSD ~25-40 ms are typical for healthy adults; both DECLINE with age and are "
            "lower in diabetes, heart failure and under beta-blockade. High RMSSD/pNN50 = "
            "parasympathetic (vagal) dominance; low values = sympathetic dominance/stress. "
            "HRV is only valid on artifact-free SINUS rhythm: ectopic beats or atrial "
            "fibrillation inflate SDNN/RMSSD and make the autonomic reading invalid. Short "
            "(~10-15 s) windows give indicative values only."
        ),
    },
    {
        "id": "respiration_ranges",
        "topic": "Respiratory rate normal ranges (from PPG RIIV)",
        "text": (
            "Normal adult resting respiratory rate is 12-20 breaths/min. <12 = bradypnea, "
            ">20 = tachypnea. PPG estimates respiration from baseline (RIIV) modulation; a "
            "short window holding only a few breaths gives a coarse estimate, not a clinical "
            "RR. In ventilated/anaesthetised patients the rate may be machine-set."
        ),
    },
    {
        "id": "pulse_wave_stiffness",
        "topic": "Pulse-wave analysis and arterial stiffness",
        "text": (
            "PPG morphology (second-derivative SDPPG a,b,c,d,e waves) yields arterial-stiffness "
            "surrogates. A less-negative b/a ratio and higher aging index indicate stiffer "
            "vessels / higher vascular age; stiffness rises with age, hypertension and diabetes. "
            "Crest time (foot-to-systolic-peak) lengthens with increased stiffness. These are "
            "PPG surrogates, not calibrated tonometry."
        ),
    },
    {
        "id": "perfusion_index",
        "topic": "Perfusion Index (PI) interpretation",
        "text": (
            "Perfusion Index = AC/DC x100 reflects peripheral perfusion strength. On a "
            "calibrated pulse oximeter PI is typically 1-5% (range 0.02-20%); <0.5% suggests "
            "poor perfusion (vasoconstriction, hypotension, cold, hypovolaemia). On a "
            "filtered/rescaled signal the absolute PI is not clinically classifiable; use it as "
            "a relative/trend metric and watch pulse-amplitude variability."
        ),
    },
    {
        "id": "ecg_urgency",
        "topic": "When ECG / further work-up is urgent vs routine for a PPG-suggested arrhythmia",
        "text": (
            "A PPG-suggested anomaly should be confirmed with ECG, but the URGENCY depends on the "
            "picture. Routine / outpatient evaluation is appropriate for an isolated ectopic beat "
            "(single PVC/PAC) in a stable, asymptomatic patient. Urgent or same-day ECG is warranted "
            "when there is sustained or fast arrhythmia, syncope or pre-syncope, chest pain or "
            "suspected ischaemia, haemodynamic instability, or a high frequency/burden of ectopy. "
            "Do not assign a specific timeframe (e.g. '24 hours') unless the clinical picture meets "
            "one of these urgent criteria. Mild asymptomatic bradycardia (HR ~50-60) is often benign "
            "and does not by itself create urgency."
        ),
    },
    {
        "id": "patient_context_risk",
        "topic": "Patient context: age and comorbidity adjustment of arrhythmia risk",
        "text": (
            "The same PPG finding carries different weight by patient context. Age >=65, "
            "hypertension, diabetes, structural heart disease/heart failure, and high ASA raise "
            "the clinical concern of any anomaly and lower the threshold for ECG/Holter/cardiology "
            "referral. In heart failure or structural disease, even modest PVC burden warrants "
            "follow-up; new AF in an older hypertensive patient raises stroke risk (assess "
            "CHA2DS2-VASc, anticoagulation). In a young healthy patient an isolated ectopic is "
            "usually benign. Anaesthesia and vasoactive drugs (e.g. beta-blockers) alter HR/HRV."
        ),
    },
]


class _Index:
    def __init__(self, docs: List[Dict[str, str]]):
        self.docs = docs
        corpus = [f"{d['topic']}. {d['text']}" for d in docs]
        self.vec = TfidfVectorizer(stop_words="english")
        self.mat = self.vec.fit_transform(corpus)

    def search(self, query: str, k: int = 2) -> List[Dict]:
        q = self.vec.transform([query])
        sims = cosine_similarity(q, self.mat).ravel()
        order = sims.argsort()[::-1][:k]
        out = []
        for i in order:
            if sims[i] <= 0:
                continue
            d = self.docs[i]
            out.append({"id": d["id"], "topic": d["topic"], "text": d["text"], "score": round(float(sims[i]), 3)})
        return out


_INDEX = _Index(GUIDELINES)


def lookup_guideline(query: str, k: int = 2) -> Dict:
    """Retrieve the most relevant guideline snippet(s) for a query.

    Example queries: "CV threshold for arrhythmia", "PVC compensatory pause",
    "is HR 50 abnormal", "PPG motion artifact reliability".
    """
    hits = _INDEX.search(query, k=k)
    if not hits:
        return {"query": query, "results": [], "note": "no matching guideline"}
    return {"query": query, "results": hits}
