"""Unified OUTER reasoning agent (replaces coordinator + readout) for BOTH and PPG settings.
Runs a REAL debate (3 lensed analysts + devil, 2 rounds -> referee) over the agent's
grounded findings and emits the class AND T1/T2/T3 DIRECTLY from the deliberation
(no readout summariser). The evidence already carries the deterministic tool outputs,
so the debate reasons over tool-grounded values rather than a baked rule table.
  --setting both : fuse ECG-agent + PPG-agent, 9-class.
  --setting ppg  : PPG-agent only, 7-class (VT/MAT and PVC/PAC stay merged).
Output = judge-ready {window_id, setting, pred:{class,T1,T2,T3,span}} + provenance."""
import os, sys, json, re, argparse, threading, requests, time
from concurrent.futures import ThreadPoolExecutor, as_completed

CLASSES = {
    "both": ["normal", "atrial fibrillation", "MAT", "SVT", "VT", "PVC", "PAC", "AVB", "SND"],
    "ppg":  ["normal", "atrial fibrillation", "VT/MAT", "SVT", "PVC/PAC", "AVB", "SND"],
}
PPG_BUCKET = {"vt/mat": {"vt", "mat"}, "pvc/pac": {"pvc", "pac"}}
LENSES = {
    "both": [
        "RATE & RHYTHM regularity — reconcile ECG R-R irregularity with PPG pulse-to-pulse regularity; do they agree?",
        "ATRIAL activity — P-wave presence/absence is ECG-only (p_present_ratio); state what the PPG can and CANNOT corroborate.",
        "VENTRICULAR morphology — QRS width is ECG-ONLY and AUTHORITATIVE for VT(wide) vs MAT/SVT(narrow); the PPG's VT/MAT bucket cannot see this. Weigh PPG pulse amplitude/perfusion for hemodynamic significance.",
    ],
    "ppg": [
        "RATE & pulse-to-pulse RHYTHM regularity — sustained irregular vs regular vs isolated irregularity.",
        "PREMATURE / ectopic pulses — the pulse CANNOT distinguish PVC vs PAC, so keep them merged as PVC/PAC.",
        "AMPLITUDE / perfusion & hemodynamic significance — the pulse CANNOT see QRS width, so VT vs MAT stays merged as VT/MAT.",
    ],
}

def compatible(e, p):
    e = (e or "").lower().strip(); p = (p or "").lower().strip()
    if e in ("", "uncertain"): return False
    if p in PPG_BUCKET: return e in PPG_BUCKET[p]
    return e == p

H = {"Content-Type": "application/json"}
def ask(endpoint, model, sysp, user, temp, max_tokens=1200):
    for _ in range(4):
        try:
            r = requests.post(endpoint, headers=H, json={"model": model, "temperature": temp,
                "max_tokens": max_tokens, "messages": [{"role": "system", "content": sysp},
                {"role": "user", "content": user}]}, timeout=180)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            time.sleep(3)
        except Exception:
            time.sleep(2)
    return ""

def jparse(t):
    m = re.search(r"\{.*\}", t or "", re.S)
    if m:
        try: return json.loads(m.group(0))
        except Exception: return {}
    return {}

def _union(x, y):
    xs = []
    for sp in (x, y):
        if sp and len(sp) == 2:
            s, e = int(sp[0]), int(sp[1]); s, e = (e, s) if e < s else (s, e); xs += [s, e]
    return [min(xs), max(xs)] if xs else None

def analyst_sys(i, setting):
    cand = "Candidate classes (best_fit_class MUST be EXACTLY one): " + ", ".join(CLASSES[setting])
    if setting == "both":
        head = (f"You are Cross-modal Cardiac Analyst {i+1} fusing an ECG-agent and a PPG-agent assessment of the "
                f"SAME window. YOUR LENS: {LENSES['both'][i % 3]}\n{cand}\n"
                "Weigh BOTH modalities by how well each is grounded in ITS OWN evidence; neither is automatically right. "
                "When the PPG merged bucket conflicts with a CLEAR ECG morphology call, defer to the ECG for the "
                "ventricular-vs-supraventricular distinction — but only when the ECG evidence is actually clear.")
    else:
        head = (f"You are PPG Pulse Analyst {i+1} assessing a PPG pulse window. YOUR LENS: {LENSES['ppg'][i % 3]}\n{cand}\n"
                "The pulse CANNOT see QRS width or P-waves: keep VT/MAT merged and PVC/PAC merged — never split them. "
                "Ground every claim in the PPG deterministic evidence.")
    return (head + "\nReply ONLY JSON: "
            '{"best_fit_class":"<one candidate>","rationale":"1-2 sentences citing SPECIFIC evidence values",'
            '"main_differential":"the most important alternative you rule out and the exact feature that excludes it",'
            '"flip_condition":"the single change that would flip your diagnosis"}')

def devil_sys(setting):
    if setting == "both":
        return ("You are the DEVIL'S ADVOCATE on a cross-modal panel. Give NO verdict. Attack the MOST WEAKLY grounded "
                "position — especially trusting a PPG merged bucket over a clear ECG QRS reading, letting a noisy ECG "
                "override strong consistent PPG, or an exclusion citing a feature the modality cannot measure. 1-3 sentences.")
    return ("You are the DEVIL'S ADVOCATE on a PPG pulse panel. Give NO verdict. Attack the MOST WEAKLY grounded position "
            "— especially any attempt to SPLIT VT vs MAT or PVC vs PAC on pulse (impossible), or an exclusion using a "
            "feature the pulse cannot measure. 1-3 sentences.")

def ref_sys(setting):
    if setting == "both":
        return ("You are the REFEREE synthesizing a cross-modal cardiac panel into the FINAL answer over 9 classes: "
                + ", ".join(CLASSES["both"]) + ".\n"
                "Ground every claim in the ECG/PPG evidence. Respect sensor physics: QRS width (ECG) decides VT(wide) vs "
                "MAT/SVT(narrow); the PPG cannot see it, so a PPG 'VT/MAT' never turns a clearly-narrow ECG into VT. "
                "Do not invent findings.\n"
                "SND (sinus node dysfunction) requires POSITIVE ECG evidence — sinus bradycardia with NORMAL SINUS P-waves, "
                "and/or sinus pauses/arrest. A slow / irregular / pausing PULSE is NOT sufficient for SND: the PPG cannot "
                "distinguish SND from AF, MAT, or artifact. Therefore NEVER downgrade a clear ECG atrial arrhythmia (MAT or AF, "
                "shown by the p_present_ratio and RR irregularity) to SND just because the PPG looks slow/pausing, and NEVER "
                "output SND when the ECG is normal sinus rhythm. Only choose SND if the ECG itself positively shows sinus-node failure.\n"
                "Use EXACTLY these class labels verbatim (no expanded names): " + ", ".join(CLASSES["both"]) + ".\n"
                'Reply ONLY JSON: {"class":"<one of the 9>",'
                '"T1":"the diagnosis and KEY supporting features, citing specific ECG AND PPG values",'
                '"T2":"the plausible differentials and why EACH is excluded (especially the most dangerous), using both modalities",'
                '"T3":"the SINGLE change that would most likely FLIP the diagnosis, and to what"}')
    return ("You are the REFEREE for a PPG-only pulse panel over 7 classes: " + ", ".join(CLASSES["ppg"]) + ".\n"
            "The pulse CANNOT see QRS width or P-waves, so VT/MAT and PVC/PAC stay MERGED — never split them. Ground every "
            "claim in the PPG evidence. Do not invent findings.\n"
            "If an ESTABLISHED DIAGNOSIS is stated in the context, your \"class\" MUST equal it verbatim and you produce "
            "ONLY the T1/T2/T3 reasoning justifying/stress-testing it.\n"
            'Reply ONLY JSON: {"class":"<one of the 7>",'
            '"T1":"the diagnosis and KEY supporting PULSE features, citing specific values",'
            '"T2":"the plausible differentials and why each is excluded; for pairs NOT distinguishable on pulse (VT vs MAT, '
            'PVC vs PAC) KEEP them merged and DEFER to ECG rather than excluding",'
            '"T3":"the SINGLE PULSE-observable change (rate, peak-to-peak regularity, amplitude) that would flip the diagnosis"}')

# ----- reasoning debate (T1/T2/T3 produced by a real proposer->devil->referee loop,
#       NOT a readout of the class debate). Enforces: dangerous differential mandatory,
#       flip must be a DIFFERENT class + a not-yet-present change, clinical language only. -----
JARGON = ("p_present_ratio, shape_outlier_beats, n_ventricular_morphology_beats, rr_cv, R-R CV, dRR, "
          "drr_series, delta_rr, outlier_beats, rpeak_indices, _ratio, _beats, indices")
_CLIN = ("Speak in CLINICAL LANGUAGE ONLY. NEVER write internal tool/variable names (" + JARGON + "); "
         "translate them: organized P-waves before each QRS, wide/broad QRS, full compensatory pause, "
         "regular vs irregular R-R, pulse-to-pulse regularity, pulse amplitude, etc.")
# translate internal tool/variable names -> clinical language (applied to evidence INPUT and final OUTPUT)
_CLIN_SUBS = [
    (r"p_present_ratio", "P-wave-presence fraction"),
    (r"n_ventricular_morphology_beats", "ventricular-morphology beat count"),
    (r"shape_outlier_beats", "abnormally-shaped-beat list"),
    (r"rpeak_indices", "R-peak positions"),
    (r"\brr_cv\b", "R-R variability"),
    (r"R[-\s]?R\s*(?:CV|coefficient of variation)", "R-R variability"),
    (r"coefficient of variation", "variability"),
    (r"drr_series_s?|delta_rr|\bd[rR]{2}\b|ΔRR", "R-R interval change"),
    (r"rr_intervals_s", "R-R intervals"),
    (r"_beats\b", " beats"), (r"_ratio\b", " fraction"), (r"_indices\b", " positions"),
]
import re as _re
def clinicalize(text):
    t = text or ""
    for pat, rep in _CLIN_SUBS:
        t = _re.sub(pat, rep, t, flags=_re.IGNORECASE)
    return t

def _modality(setting):
    return ("" if setting == "both" else
            " This is PPG-ONLY: never claim to see P-waves or QRS width (impossible on pulse); "
            "keep VT/MAT merged and PVC/PAC merged; where a call needs atrial/ventricular detail say ECG is required.")

def reason_panel_sys(setting, cls):
    return (f"You are the REASONING PANEL justifying an ALREADY-SETTLED diagnosis: {cls}. Do NOT change the class."
            + _modality(setting) + " " + _CLIN +
            "\nReason over the tool-grounded evidence and output ONLY JSON:\n"
            '{"T1_features":["key features that support the diagnosis"],'
            '"differentials":[{"alt":"<alternative diagnosis>","exclude":"the single discriminating CLINICAL feature that rules it out"}],'
            '"flip":{"to":"<a DIFFERENT class>","change":"the single clinical change, NOT currently present, that would convert this window to that class"}}\n'
            "MANDATORY: differentials MUST include the most DANGEROUS plausible alternative (VT for any wide/ectopic/"
            "broad-complex or ventricular pattern; AF or atrial flutter for an irregular rhythm; high-grade AVB for "
            "bradycardia/pauses; VT/SVT for a fast rhythm) and rule it out with a REAL discriminating feature. "
            f'The flip "to" MUST be a class DIFFERENT from {cls}, and "change" MUST NOT restate a feature already present.')

def reason_devil_sys(setting, cls):
    return (f"You are the DEVIL'S ADVOCATE auditing a reasoning draft for the diagnosis {cls}. Give NO new diagnosis. "
            "In 1-3 sentences flag ONLY concrete defects: (a) a DANGEROUS or plausible differential that is missing, or "
            "excluded by a feature that does not actually discriminate; (b) a flip that is CIRCULAR (restates a current "
            f"feature) or names {cls} itself; (c) any internal variable name / non-clinical jargon that leaked in. "
            "If the draft is clean, reply exactly 'OK'.")

def reason_final_sys(setting, cls):
    return (f"You are the REFEREE writing the FINAL reasoning for the settled diagnosis {cls}, incorporating the devil's "
            "critique." + _modality(setting) + " " + _CLIN +
            '\nOutput ONLY JSON {"T1":"...","T2":"...","T3":"..."}:\n'
            f"T1 = the diagnosis ({cls}) and its KEY supporting features, citing specific clinical observations.\n"
            "T2 = FIRST state the primary diagnosis and its single key supporting feature, THEN the plausible differentials "
            "and why EACH is excluded, EXPLICITLY including the most dangerous alternative, each by a discriminating feature.\n"
            f"T3 = the SINGLE clinical change that would flip the diagnosis to a NAMED class DIFFERENT from {cls}; that "
            "change must NOT already be present in this window (no circular restatement of current features).")

def reason_debate(setting, cls, ctx, panel_hint, endpoint, model):
    base = clinicalize(ctx) + "\nSettled diagnosis: " + str(cls) + "\n" + clinicalize(panel_hint) + "\n"
    draft = ask(endpoint, model, reason_panel_sys(setting, cls), base + "Produce the structured reasoning draft.", 0.3, 900)
    devil = ask(endpoint, model, reason_devil_sys(setting, cls), base + "DRAFT:\n" + draft + "\n\nAudit it.", 0.4, 250).strip()
    fin = jparse(ask(endpoint, model, reason_final_sys(setting, cls),
                     base + "DRAFT:\n" + draft + "\nDEVIL:\n" + devil + "\n\nWrite the FINAL T1/T2/T3.", 0.2, 1000))
    return {"T1": clinicalize(fin.get("T1", "")), "T2": clinicalize(fin.get("T2", "")),
            "T3": clinicalize(fin.get("T3", "")), "reason_devil": devil[:300]}

def build_ctx(w, setting, ECG, PPG):
    p = PPG[w]
    if setting == "ppg":
        est = p.get("pred_class")
        anchor = (est or "").strip().lower() not in ("", "uncertain", "none") and est in CLASSES["ppg"]
        ctx = ("PPG-agent assessment (pulse only; VT/MAT and PVC/PAC merged):\n"
               f"  class: {est}\n  evidence: {p.get('evidence') or ''}\n"
               f"  rationale: {p.get('final_answer') or p.get('debate_rationale') or ''}\n")
        if anchor:
            ctx = (f"ESTABLISHED DIAGNOSIS (from the full PPG classifier — do NOT change it): {est}.\n"
                   "Your job is to produce the reasoning that JUSTIFIES and STRESS-TESTS this diagnosis "
                   "(supporting pulse evidence for T1, differentials to exclude for T2, what would flip it for T3) "
                   "— NOT to re-classify. Keep best_fit_class = the established diagnosis.\n\n" + ctx)
        # anchor flag returned as 2nd value (True => class is fixed to the PPG-agent's call)
        return ctx, anchor
    e = ECG[w]
    conflict = not compatible(e.get("pred_class"), p.get("pred_class"))
    ctx = ("ECG-agent (finer resolution: QRS morphology + atrial P-presence; 9-class):\n"
           f"  class: {e.get('pred_class')}\n  evidence: {e.get('evidence') or ''}\n  rationale: {e.get('debate_rationale') or ''}\n\n"
           "PPG-agent (pulse only; merges VT/MAT and PVC/PAC; adds perfusion):\n"
           f"  class: {p.get('pred_class')}\n  evidence: {p.get('evidence') or ''}\n  rationale: {p.get('final_answer') or ''}\n")
    if conflict:
        ctx += "\n*** NOTE: ECG and PPG DISAGREE — weigh which is better grounded in its own evidence before deciding. ***\n"
    return ctx, conflict

def run_window(w, setting, ECG, PPG, endpoint, model):
    p = PPG[w]; e = ECG.get(w, {}) if setting == "both" else {}
    ctx, flag = build_ctx(w, setting, ECG, PPG)   # both: flag=conflict ; ppg: flag=anchored
    r1 = [jparse(ask(endpoint, model, analyst_sys(i, setting), ctx + "\nGive your INDEPENDENT verdict (ignore peers).", 0.4, max_tokens=500)) for i in range(3)]
    peer = "\n".join(f"  Analyst {j+1}: {x.get('best_fit_class')} — {x.get('rationale','')}" for j, x in enumerate(r1))
    devil = ask(endpoint, model, devil_sys(setting), ctx + f"\nAnalyst positions:\n{peer}\n\nAttack the most weakly-grounded one.", 0.4, max_tokens=350).strip()
    r2 = [jparse(ask(endpoint, model, analyst_sys(i, setting), ctx + f"\nPeers:\n{peer}\n\nDEVIL:\n{devil}\n\nReconsider; change ONLY if the devil cites a specific value you misread.", 0.3, max_tokens=500)) for i in range(3)]
    fp = "\n".join(f"  Analyst {j+1}: class={x.get('best_fit_class')} | rat={x.get('rationale','')} | diff={x.get('main_differential','')} | flip={x.get('flip_condition','')}" for j, x in enumerate(r2))
    # --- CLASS decision (referee only decides the class here; reasoning is debated separately) ---
    ref = jparse(ask(endpoint, model, ref_sys(setting), ctx + f"\nFinal analyst positions:\n{fp}\n\nDEVIL raised:\n{devil}\n\nSynthesize the FINAL class + T1/T2/T3.", 0.2, max_tokens=1400))
    if setting == "ppg" and flag:            # anchored: keep the PPG-agent's class, reasoning only
        cls = p.get("pred_class")
    else:                                    # both (fusion) or ppg-uncertain: debate decides
        cls = ref.get("class") or (r2[0].get("best_fit_class") if r2 and r2[0] else None) or p.get("pred_class")
    # --- REASONING debate (proposer -> devil -> referee) produces the FINAL T1/T2/T3 ---
    panel_hint = "Analyst positions (differentials/flips they raised):\n" + fp + "\nClass-debate devil:\n" + devil
    rz = reason_debate(setting, cls, ctx, panel_hint, endpoint, model)
    span = _union(e.get("pred_span"), p.get("pred_span")) if setting == "both" else p.get("pred_span")
    out = {"window_id": w, "setting": setting,
           "pred": {"class": cls, "T1": rz["T1"], "T2": rz["T2"], "T3": rz["T3"], "span": span},
           "ppg_class": p.get("pred_class"), "devil": devil[:400], "reason_devil": rz["reason_devil"]}
    if setting == "both":
        out["ecg_class"] = e.get("pred_class"); out["conflict"] = flag
    else:
        out["anchored"] = flag
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["both", "ppg"])
    ap.add_argument("--ecg", default="agent_ecg_pred.jsonl")
    ap.add_argument("--ppg", default="agent_ppg_pred.jsonl")
    ap.add_argument("--windows", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://localhost:8004/v1/chat/completions")
    ap.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct-AWQ")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    PPG = {json.loads(l)["window_id"]: json.loads(l) for l in open(a.ppg)}
    ECG = {json.loads(l)["window_id"]: json.loads(l) for l in open(a.ecg)} if a.setting == "both" else {}
    if a.windows:
        wins = [x.strip() for x in open(a.windows) if x.strip()]
    else:
        wins = list(ECG.keys()) if a.setting == "both" else list(PPG.keys())
    wins = [w for w in wins if w in PPG and (a.setting == "ppg" or w in ECG)]
    if a.limit: wins = wins[:a.limit]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try: done.add(json.loads(l)["window_id"])
            except Exception: pass
    wins = [w for w in wins if w not in done]
    print(f"setting={a.setting} todo {len(wins)} workers {a.workers}", flush=True)
    lock = threading.Lock(); f = open(a.out, "a", encoding="utf-8"); n = [0]
    def work(w):
        try: return run_window(w, a.setting, ECG, PPG, a.endpoint, a.model)
        except Exception as ex: return {"window_id": w, "error": repr(ex)[:200]}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for fut in as_completed([ex.submit(work, w) for w in wins]):
            out = fut.result()
            with lock:
                f.write(json.dumps(out, ensure_ascii=False) + "\n"); f.flush(); n[0] += 1
                if n[0] % 5 == 0 or n[0] == len(wins): print(n[0], "/", len(wins), flush=True)
    f.close(); print("DONE", a.out, flush=True)

if __name__ == "__main__":
    main()
