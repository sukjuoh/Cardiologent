"""Patient-level reasoning AGENT — mirrors the window-level pipeline at patient scale, with
DELIBERATION at every stage (not single readouts) and an explicit CLINICAL-SEVERITY principle.

Hierarchy (per patient):
  Stage 1a  ECG single-agent : 2 lensed analysts (dominant-rhythm, danger-severity) -> synth -> patient ECG state
  Stage 1b  PPG single-agent : 2 lensed analysts -> synth                                    -> patient PPG state
  Stage 2   outer fuse       : 2 cross-modal analysts + devil -> referee -> OVERALL state (NO metadata)
  Stage 3   reasoning        : 3 lensed analysts + devil -> referee -> P1/P2/P3 (+ metadata)

The agent reasons over its OWN grounded per-window diagnoses (not raw signals). Output matches
patient_baseline.py so the judge compares apples-to-apples.
"""
import os, sys, json, csv, argparse, threading, re
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuse_agent import ask, jparse, clinicalize
try:                                        # RAG: local TF-IDF clinical-guideline index (offline, citation-backed)
    from ppg_agent.guidelines import lookup_guideline
except Exception:
    def lookup_guideline(q, k=2): return {"results": []}
try:                                        # optional live literature (graceful fallback if offline)
    from ppg_agent.pubmed import search_pubmed
except Exception:
    def search_pubmed(q, max_results=3): return {"results": []}
try:                                        # rich patient-context metadata (CHA2DS2-VASc, comorbidity-adjusted risk)
    from ppg_agent.metadata import get_patient_meta as _gpm, meta_summary as _msum
except Exception:
    _gpm = _msum = None

# ---------- clinical severity principle (injected everywhere) ----------
SEVERITY = ("Rank findings by danger, not by how often they appear. Life-threatening: sustained VT, high-grade AVB, "
            "symptomatic pauses (SND), or any rapid unstable tachyarrhythmia. Significant: AF (stroke/anticoagulation "
            "risk). Usually benign: isolated PVC/PAC, though a high PVC burden is not fully benign. The most important "
            "finding to ACT ON is the most dangerous one present; do not over-escalate benign ectopy. "
            "CLAIM STRENGTH must match the evidence: the DOMINANT rhythm is the one SUSTAINED across most windows. A "
            "dangerous rhythm (VT, AF, high-grade AVB) is stated as the ESTABLISHED dominant diagnosis ONLY when it is "
            "sustained (present in multiple windows or a clear continuous episode). When a dangerous finding appears in "
            "only a SINGLE window amid other rhythms, a single 10-second window can reflect a per-window detection "
            "artifact — so raise it as a SUSPICION ('possible/suspected X in one window, cannot exclude, recommend "
            "confirmation/monitoring'): flag it for attention but do NOT assert or over-claim it as the dominant diagnosis.")

# complementary fusion: ECG for morphology/chamber, PPG for sustained irregularity/hemodynamics; AF resolved by pattern.
MODALITY = ("ECG and PPG are complementary — PPG is NOT a lesser ECG. ECG decides morphology and chamber: QRS width "
            "(VT vs SVT/MAT) and premature-beat origin (PVC vs PAC). PPG is the stronger signal for SUSTAINED "
            "irregularity and hemodynamics: a continuous irregularly-irregular pulse reliably indicates AF, which the "
            "ECG's beat-by-beat read often MISSES (mislabeling it MAT or PVC). On an AF-vs-ectopy disagreement, decide "
            "by the PPG's own confidence and irregularity pattern: high-confidence, continuous, NO-repeating-pattern "
            "irregularity = real AF (accept it even over an ECG 'MAT/PVC' call); moderate/low-confidence AF with a "
            "REPEATING short-long / bigeminy pattern = a false-positive from frequent ectopy (take the ECG's PAC/PVC). "
            "Both modalities are provided — resolve to ONE class and never recommend obtaining an ECG you already have.")

# ---------- metadata (same fields as baselines) ----------
META_FIELDS = [("age", "Age"), ("sex", "Sex"), ("bmi", "BMI"), ("preop_htn", "Hypertension"), ("preop_dm", "Diabetes")]
_YESNO = {"preop_htn", "preop_dm"}
def meta_text(META, caseid):
    m = META.get(caseid, {}); parts = []
    for k, lab in META_FIELDS:
        v = (m.get(k) or "?").strip()
        if k in _YESNO: v = {"1": "yes", "0": "no"}.get(v, v)
        parts.append("%s=%s" % (lab, v))
    return "; ".join(parts)

def rich_meta(caseid, wins, META):
    # prefer the rich clinical summary (age/comorbidities/surgery + CHA2DS2-VASc + comorbidity-adjusted risk)
    if _gpm and _msum and wins:
        try:
            s = _msum(_gpm(wins[0]))
            if s and s.strip(): return s
        except Exception: pass
    return meta_text(META, caseid)   # fallback: basic demographics

QSPEC = (
    'P1 (INTEGRATED DIAGNOSIS): Across ALL windows, the patient\'s arrhythmia profile — which arrhythmia(s) appear '
    'in which window(s), and the DOMINANT rhythm, which is the one SUSTAINED across most windows. Match claim strength to '
    'the evidence: state a dangerous rhythm (VT/AF/high-grade AVB) as the established dominant diagnosis only if sustained; '
    'if it appears in only one window amid other rhythms, report it as SUSPECTED (possible, cannot exclude, to confirm), '
    'not as the dominant diagnosis. Cite features.\n'
    'P2 (CLINICAL SIGNIFICANCE): State THIS patient\'s specifics (age, sex, comorbidities, surgery, and CHA2DS2-VASc if '
    'given), then what the arrhythmia profile means FOR THIS PATIENT and the SINGLE most important finding to act on — '
    'name the concrete risk it carries (e.g. incident AF and stroke for frequent atrial ectopy; PVC-induced '
    'cardiomyopathy for high ventricular burden; stroke for AF) and support it with the retrieved guideline evidence, '
    'citing the PMID(s) or guideline name.\n'
    'P3 (MANAGEMENT): A SPECIFIC plan for THIS arrhythmia in THIS patient — NOT a generic line that would fit any rhythm. '
    'Name the concrete next step and WHY it is indicated for THIS specific class (e.g. for frequent PAC: ambulatory ECG / '
    'extended Holter to quantify atrial-ectopy burden AND screen for occult AF — not merely "get a Holter"), the '
    'anticoagulation decision stated CORRECTLY: anticoagulation is NOT indicated for ectopy alone nor on a CHA2DS2-VASc '
    'score alone WITHOUT documented AF — state that it is not currently indicated, and that IF ambulatory monitoring '
    'documents AF THEN the CHA2DS2-VASc score (give the value) guides anticoagulation. Also give the peri-operative '
    'provokers to correct (electrolytes such as potassium/magnesium, sympathetic drive/pain, rate-controlling or '
    'arrhythmogenic drugs), the urgency level, and the single finding that would escalate management. EVERY management '
    'and risk claim MUST cite the supporting guideline by its PMID(s) or guideline name, drawn ONLY from the retrieved '
    'guidelines above — never invent a citation. Match each citation to the claim it actually supports: cite the '
    'atrial-ectopy/PAC evidence for an atrial-ectopy or AF/stroke-risk claim, and the PVC-burden evidence for a '
    'ventricular-burden/cardiomyopathy claim — do NOT cite a PVC-burden PMID for an atrial or AF claim.')

# ---------- generic mini-debate: N lensed analysts (+optional devil) -> referee(JSON) ----------
def debate(ctx, analyst_syslist, ref_sysp, ref_maxtok, endpoint, model, devil_sysp=None, trace=None):
    views = [jparse(ask(endpoint, model, s, ctx + "Give your assessment.", 0.3, 320)).get("view", "") for s in analyst_syslist]
    vv = "\n".join("Analyst %d: %s" % (i + 1, v) for i, v in enumerate(views))
    devil = ""
    if devil_sysp:
        devil = ask(endpoint, model, devil_sysp, ctx + "Panel:\n" + vv + "\n\nAttack the weakest or mis-prioritized claim.", 0.4, 220).strip()
    fin = jparse(ask(endpoint, model, ref_sysp,
                     ctx + "Panel:\n" + vv + (("\nDEVIL:\n" + devil) if devil else "") + "\n\nProduce the FINAL synthesis.", 0.2, ref_maxtok))
    if trace is not None: trace.append({"views": views, "devil": devil})
    return fin

def _win_lines(wins, D):
    out = []
    for i, w in enumerate(wins):
        d = D.get(w, {})
        r = clinicalize((d.get("final_answer") or d.get("debate_rationale") or "").strip())
        out.append("Window %d [%s]: dx=%s — %s" % (i + 1, w, d.get("pred_class"), r))
    return "\n".join(out)

# ---------- Stage 1a: ECG single-agent patient aggregation (deliberated) ----------
ECG_LENSES = [
    "DOMINANT / UNDERLYING RHYTHM & BURDEN: the underlying rhythm across windows and how much of the record is abnormal (which windows, ectopy frequency, pauses).",
    "COMPLETE ABNORMALITY PROFILE: faithfully list EVERY distinct arrhythmia/finding and in which window(s) — omit nothing; note any high-acuity finding present (VT, high-grade AVB, pauses) as an observation (do NOT rank/prioritize — that is a later stage).",
]
def ecg_stage(wins, ECG, endpoint, model, trace=None):
    # Stage 1 is DESCRIPTIVE only: faithfully aggregate what the ECG windows show. No severity ranking here.
    ctx = ("You reason ONLY over this patient's per-window ECG agent findings (9-class). ECG-only; ground every claim. "
           "Your job is a FAITHFUL SUMMARY of what is observed across the windows — do NOT judge clinical importance/"
           "severity (that happens later).\nECG per-window findings (%d windows):\n" % len(wins) + _win_lines(wins, ECG) + "\n")
    al = ["You are ECG Patient Analyst. YOUR LENS: " + l + " Clinical language. Reply ONLY JSON {\"view\":\"1-3 sentences\"}." for l in ECG_LENSES]
    ref = ("You are the ECG agent REFEREE. From the panel, write a FAITHFUL PATIENT-LEVEL ECG summary: the dominant/"
           "underlying rhythm, which window(s) show which arrhythmia, and the ECG-observable burden (QRS morphology, "
           "pauses/conduction, ectopy). Describe ALL findings; do NOT rank by severity. Reply ONLY JSON {\"view\":\"4-5 sentences\"}.")
    return debate(ctx, al, ref, 450, endpoint, model, trace=trace).get("view", "")

# ---------- Stage 1b: PPG single-agent patient aggregation (deliberated) ----------
PPG_LENSES = [
    "DOMINANT / UNDERLYING PULSE RHYTHM & BURDEN: underlying pulse rhythm across windows, rate/regularity trend, ectopy frequency.",
    "COMPLETE PULSE-ABNORMALITY PROFILE: faithfully list every distinct pulse finding and in which window(s), plus amplitude/perfusion; note any sustained fast/irregular run as an observation — but do NOT name a specific atrial rhythm the pulse cannot confirm, and do NOT rank/prioritize.",
]
def ppg_stage(wins, PPG, endpoint, model, trace=None):
    # Stage 1 DESCRIPTIVE only. Keep the pulse-can't-confirm-AF caution (faithfulness, not severity); no severity ranking.
    ctx = ("Faithfully summarize this patient's per-window PPG findings (7-class; VT/MAT and PVC/PAC merged; P-waves and "
           "QRS not visible on pulse). Do not judge severity. For any window flagged AF or irregular, RECORD the PPG's "
           "own confidence and whether the irregularity is continuous (no repeating pattern) or a repeating short-long / "
           "bigeminy pattern — this is what later distinguishes real AF from ectopy.\n"
           "PPG per-window findings (%d windows):\n" % len(wins) + _win_lines(wins, PPG) + "\n")
    al = ["You are PPG Patient Analyst. YOUR LENS: " + l + " Pulse-only, no P/QRS claims. Reply ONLY JSON {\"view\":\"1-3 sentences\"}." for l in PPG_LENSES]
    ref = ("You are the PPG agent REFEREE. From the panel, write a FAITHFUL PATIENT-LEVEL PPG summary: dominant pulse "
           "rhythm, per-window abnormality, rate/regularity trend, amplitude/perfusion. Describe ALL findings; do NOT "
           "rank by severity and do NOT assert a specific atrial rhythm. Pulse-only. Reply ONLY JSON {\"view\":\"4-5 sentences\"}.")
    return debate(ctx, al, ref, 450, endpoint, model, trace=trace).get("view", "")

# ---------- Stage 2: outer cross-modal fuse -> OVERALL (deliberated, devil) ----------
OVERALL_LENSES = [
    "INTEGRATION: reconcile the ECG and PPG states — where they agree, and where they genuinely conflict (defer to ECG for QRS morphology / P-waves; use PPG for pulse regularity and perfusion).",
    "SEVERITY & HEMODYNAMICS: the most dangerous SUSTAINED rhythm and its hemodynamic impact. Foreground a dangerous rhythm (AF/VT/high-grade AVB) as the dominant finding only when it is sustained across windows; a dangerous rhythm seen in a SINGLE window is raised as a suspicion to confirm, not asserted as the dominant rhythm.",
]
def overall_stage(ecg_state, ppg_state, endpoint, model, trace=None):
    ctx = ("You integrate a patient's ECG and PPG patient-level states into ONE overall cross-modal state. Do NOT use "
           "metadata yet. The PPG state may say the exact rhythm needs ECG confirmation — you HAVE the ECG state right "
           "here, so resolve it now: report the ECG's actual finding. The integrated state must never say an ECG is "
           "needed.\n" + MODALITY + "\n" + SEVERITY +
           "\n\nPATIENT-LEVEL ECG STATE:\n%s\n\nPATIENT-LEVEL PPG STATE:\n%s\n" % (ecg_state, ppg_state))
    al = ["You are a Cross-modal Analyst. YOUR LENS: " + l + " Reply ONLY JSON {\"view\":\"1-3 sentences\"}." for l in OVERALL_LENSES]
    devil = ("You are the DEVIL'S ADVOCATE. No verdict. In 1-3 sentences attack: a PPG-only rhythm (e.g. 'AF' seen only on "
             "pulse) elevated over the ECG's atrial call; escalation to AF/VT/high-grade AVB the ECG does not support; a "
             "single alarming outlier window treated as the dominant rhythm; or benign ectopy over-escalated.")
    ref = ("You are the REFEREE. Write the OVERALL integrated patient state (4-6 sentences): dominant rhythm, arrhythmia "
           "burden across windows, hemodynamic impact, and the most important finding. Apply MODALITY AUTHORITY first, "
           "then severity. The DOMINANT rhythm is the one the ECG shows across MOST windows; do not let a PPG-only AF, "
           "or a dangerous rhythm seen in just one window, become the dominant call. If the ECG's per-window findings are "
           "dominantly ectopy (PVC/PAC) while only the PPG flags AF, state the PPG AF is a false positive from frequent "
           "ectopy and report the ectopy as dominant. " + MODALITY + " " + SEVERITY + " Reply ONLY JSON {\"view\":\"4-6 sentences\"}.")
    return debate(ctx, al, ref, 500, endpoint, model, devil_sysp=devil, trace=trace).get("view", "")

# ---------- Stage 3: reasoning debate -> P1/P2/P3 (metadata added) ----------
LENSES = [
    "RHYTHM PROFILE: which arrhythmia(s) in which window(s) and the DOMINANT rhythm (the one sustained across most windows); a dangerous rhythm seen in only one window is a suspicion to confirm, not the dominant call.",
    "CLINICAL RISK given the metadata (age, comorbidities): significance and the single most dangerous finding to act on.",
    "BURDEN & URGENCY: how sustained the dangerous finding is and the appropriate urgency (do not over-escalate benign ectopy).",
]
# ---------- RAG: retrieve citation-backed guidelines (+ optional pubmed) for the patient's rhythm/risk ----------
def rag_retrieve(overall, meta, endpoint, model, use_pubmed=False):
    # queries target the ARRHYTHMIA (condition) + patient CONTEXT — clinical significance/management/risk,
    # NOT modality signal-reading (the diagnosis is already made upstream).
    q = jparse(ask(endpoint, model,
        'From the patient state, extract 2-3 CLINICAL search queries about the ARRHYTHMIA(s) present — their clinical '
        'SIGNIFICANCE, MANAGEMENT, prognosis, and RISK given THIS patient (age, comorbidities, surgery). Focus on the '
        'condition and patient context, NOT on how the signal looks on ECG/PPG. Reply ONLY JSON {"queries":["..."]}.',
        "PATIENT STATE:\n" + overall + "\nPATIENT CONTEXT: " + meta, 0.2, 150))
    qs = q.get("queries") or [overall[:160]]
    hits = []
    for qq in list(qs)[:3]:
        for h in (lookup_guideline(str(qq), k=2) or {}).get("results", []):
            txt = h.get("text", "")
            pmids = list(dict.fromkeys(re.findall(r"PMID\s*(\d+)", txt)))          # surface citations explicitly
            cite = (" [CITE: %s]" % "; ".join("PMID " + p for p in pmids)) if pmids else ""
            s = ("%s: %s%s" % (h.get("topic", ""), txt, cite)).strip()
            if s and s not in hits: hits.append(s)
        if use_pubmed:
            for h in (search_pubmed(str(qq), max_results=1) or {}).get("results", []):
                s = ("PubMed: %s — %s" % (h.get("title", ""), (h.get("abstract") or ""))).strip()
                if s and s not in hits: hits.append(s)
    return "\n".join("- " + h for h in hits[:5]) or "(no matching guideline retrieved)"

def reasoning_stage(overall, ecg_state, ppg_state, meta, rag, endpoint, model, trace=None):
    ctx = ("PATIENT METADATA: %s\n\nOVERALL INTEGRATED STATE:\n%s\n\nECG STATE:\n%s\nPPG STATE:\n%s\n"
           "\nRETRIEVED CLINICAL GUIDELINES (ground management/risk in these; cite when used):\n%s\n" % (meta, overall, ecg_state, ppg_state, rag)
           + MODALITY + "\n" + SEVERITY + "\n")
    al = ["You are a Patient-level Cardiac Analyst. YOUR LENS: " + l + " Ground ONLY in the states + metadata. Reply ONLY JSON {\"view\":\"1-3 sentences\"}." for l in LENSES]
    devil = ("You are the DEVIL'S ADVOCATE on a patient panel. No verdict. In 1-3 sentences attack the least-supported or "
             "mis-prioritized claim: benign ectopy called most important over a present AF/VT, a dangerous finding ignored, "
             "or an urgency level not matching the evidence.")
    ref = ("You are the REFEREE producing the FINAL patient assessment, grounded ONLY in the states + metadata, prioritizing "
           "by clinical severity. Clinical language, no internal variable names. " + SEVERITY +
           " P2 and P3 MUST ground every management/risk claim in the RETRIEVED CLINICAL GUIDELINES and cite the specific "
           "PMID(s) or guideline name inline; use ONLY citations that appear in the retrieved guidelines — never fabricate "
           "a PMID. P3 must be SPECIFIC to this arrhythmia class: a recommendation that would read identically for any "
           "rhythm is unacceptable." +
           '\nOutput ONLY JSON {"P1":"...","P2":"...","P3":"..."}:\n' + QSPEC)
    fin = debate(ctx, al, ref, 1300, endpoint, model, devil_sysp=devil, trace=trace)
    return {"P1": clinicalize(fin.get("P1", "")), "P2": clinicalize(fin.get("P2", "")), "P3": clinicalize(fin.get("P3", ""))}

# ---------- Critic: LAST check before output — verify draft vs rules + guidelines, correct if needed ----------
def critic_review(pred, overall, ecg_state, ppg_state, meta, rag, endpoint, model, trace=None):
    draft = "P1: %s\nP2: %s\nP3: %s" % (pred.get("P1", ""), pred.get("P2", ""), pred.get("P3", ""))
    sysp = ("You are the critic — the last check before output. Fix any violation of these rules, otherwise keep the "
            "draft unchanged:\n" + MODALITY + "\n" + SEVERITY + "\nEvery claim must be grounded in the states (no invented "
            "finding), and management must match the retrieved guidelines and the patient's risk. You are the integrating "
            "reader and you HAVE the ECG: if the draft anywhere recommends obtaining/confirming/getting an ECG, delete "
            "that and state the ECG's actual finding instead. P2 and P3 must each cite the retrieved guideline evidence "
            "(PMID or guideline name) that supports the stated risk/management, using ONLY PMIDs present in the retrieved "
            "guidelines; if a citation is missing, add the correct one, and if a PMID is fabricated (not in the retrieved "
            "guidelines) remove it. Each citation must MATCH its claim (atrial-ectopy/AF/stroke -> the atrial-ectopy PMID; "
            "PVC burden/cardiomyopathy -> the PVC-burden PMID); fix any mismatched citation. If the draft recommends or "
            "'considers' anticoagulation without DOCUMENTED AF, correct it: anticoagulation is not indicated for ectopy "
            "or on CHA2DS2-VASc alone, and applies only IF monitoring documents AF. P3 must be specific to the diagnosed "
            "class — reject and rewrite any generic line that would fit any rhythm. "
            'Output ONLY the corrected JSON {"P1":"...","P2":"...","P3":"..."}.')
    user = ("METADATA: %s\nOVERALL:\n%s\nECG STATE:\n%s\nPPG STATE:\n%s\nRETRIEVED GUIDELINES:\n%s\n\nDRAFT:\n%s\n\n"
            "Return the FINAL corrected JSON." % (meta, overall, ecg_state, ppg_state, rag, draft))
    raw = ask(endpoint, model, sysp, user, 0.2, 1300)
    fin = jparse(raw)
    if trace is not None: trace.append({"critic_raw": raw[:600]})
    if all((fin.get(k) or "").strip() for k in ("P1", "P2", "P3")):
        return {k: clinicalize(fin.get(k, "")) for k in ("P1", "P2", "P3")}
    return {k: pred.get(k, "") for k in ("P1", "P2", "P3")}   # fallback: keep draft if critic output malformed

def run_patient(caseid, wins, ECG, PPG, META, endpoint, model):
    meta = rich_meta(caseid, wins, META)   # rich clinical context (CHA2DS2-VASc, comorbidity-adjusted risk, surgery)
    ecg_state = ecg_stage(wins, ECG, endpoint, model)                       # Stage 1a
    ppg_state = ppg_stage(wins, PPG, endpoint, model)                       # Stage 1b
    overall = overall_stage(ecg_state, ppg_state, endpoint, model)          # Stage 2 (MODALITY+SEVERITY gating)
    rag = rag_retrieve(overall, meta, endpoint, model)                      # Stage RAG
    draft = reasoning_stage(overall, ecg_state, ppg_state, meta, rag, endpoint, model)   # Stage 3 (debate)
    final = critic_review(draft, overall, ecg_state, ppg_state, meta, rag, endpoint, model)  # Stage 4 (critic)
    final.update({"overall_state": overall, "ecg_state": ecg_state, "ppg_state": ppg_state, "rag": rag, "draft": draft})
    return final

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ecg", default="agent_ecg_5win_v2.jsonl")
    ap.add_argument("--ppg", default="agent_ppg_5win.jsonl")
    ap.add_argument("--meta", default="vitaldb_cases.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://localhost:8001/v1/chat/completions")
    ap.add_argument("--model", default="qwen2.5-vl-72b")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--patients", default="")   # restrict to caseids in this file (for splitting across GPUs)
    a = ap.parse_args()
    ECG = {json.loads(l)["window_id"]: json.loads(l) for l in open(a.ecg)}
    PPG = {json.loads(l)["window_id"]: json.loads(l) for l in open(a.ppg)}
    META = {r["caseid"]: r for r in csv.DictReader(open(a.meta))}
    PAT = {}
    for w in ECG: PAT.setdefault(w.split("_")[0], []).append(w)
    for c in PAT: PAT[c].sort(key=lambda x: int(x.split("_w")[1]))
    patients = sorted(PAT.keys(), key=int)
    if a.patients:
        keep = set(x.strip() for x in open(a.patients) if x.strip())
        patients = [c for c in patients if c in keep]
    if a.limit: patients = patients[:a.limit]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                r = json.loads(l)
                if (r.get("pred") or {}).get("P1", "").strip(): done.add(r["patient"])
            except Exception: pass
    todo = [c for c in patients if c not in done]
    print("patients=%d todo=%d model=%s" % (len(patients), len(todo), a.model), flush=True)
    lock = threading.Lock(); f = open(a.out, "a", encoding="utf-8"); n = [0]
    def work(c):
        try: pred = run_patient(c, PAT[c], ECG, PPG, META, a.endpoint, a.model)
        except Exception as e: return {"patient": c, "error": repr(e)[:200]}
        return {"patient": c, "n_windows": len(PAT[c]), "windows": PAT[c], "model": a.model, "pred": pred}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for fut in as_completed([ex.submit(work, c) for c in todo]):
            out = fut.result()
            with lock:
                f.write(json.dumps(out, ensure_ascii=False) + "\n"); f.flush(); n[0] += 1
                print(n[0], "/", len(todo), out["patient"], flush=True)
    f.close(); print("DONE", a.out, flush=True)

if __name__ == "__main__":
    main()
