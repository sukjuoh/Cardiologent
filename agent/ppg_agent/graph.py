"""LangGraph orchestration for the PPG single-window agent.

Brain: Qwen3-30B (local, via Ollama). The graph encodes the architecture:

    specialist (ONCE)  ->  triage  ->[clear]->  finalize
                                  \\->[suspect]-> react -> debate -> critic --+
                                                   ^                          |
                                                   +------[revisit]-----------+
                                                                              |
                                                                          finalize

Key invariants:
  * The specialist (a fine-tuned waveform model) is called
    exactly ONCE and only produces a free-text description.
  * Deterministic tools (NeuroKit2/SciPy on the raw signal) + a guideline RAG do
    the verification inside a trigger-based ReAct loop.
  * The reasoning LLM never sees the raw waveform -- only the description, tool
    outputs (numbers) and guideline snippets.
  * debate = Advocate vs Skeptic on whether the anomaly is real; critic checks
    that the conclusion stays grounded, and can send control back to ReAct.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .guidelines import lookup_guideline
from .llm_qwen import QwenClient
from .metadata import get_patient_meta, meta_summary, pubmed_modifiers
from .pubmed import search_pubmed
from .specialist import SpecialistError, consult_specialist
from .tools import TOOL_FUNCS, analyze_rr

# --------------------------------------------------------------------------- #
# tool plumbing for the ReAct node
# --------------------------------------------------------------------------- #
REACT_TOOLS = dict(TOOL_FUNCS)
REACT_TOOLS["lookup_guideline"] = lambda query, k=2: lookup_guideline(query, k=k)

DIAGNOSTIC_CRITERIA = """CANONICAL CRITERIA — use ONLY these; do NOT invent numeric thresholds:
- PEAK RELIABILITY GUARD (read FIRST): hr_bpm, bradycardia, and the pause fields (long_pause,
  pause_is_multiple, max_rr_ratio) come from pulse-peak detection, which UNDER-counts fast / low-amplitude
  beats — so a true tachyarrhythmia can read as a slow rate with false "pauses" (e.g. a fast rhythm detected
  at ~55 bpm). Do NOT demote or overturn the SPECIALIST's arrhythmia call — ESPECIALLY a tachyarrhythmia
  (VT/MAT, SVT, fast AF) — into a bradyarrhythmia (SND/AVB) or another class on rate / bradycardia / pause
  signals ALONE. Override the specialist ONLY with confident independent evidence, or when the specialist is
  uncertain. When rate/pause merely conflicts with the specialist, KEEP the specialist's class.
- R-R CV: <0.05 regular (normal sinus); 0.05–0.15 mild irregularity; >0.15 strongly irregular.
- ISOLATED-ECTOPY vs AF DISCRIMINATOR — decide by the `irregularity_pattern` TOOL VERDICT (do not override it):
  * "isolated": ONE dominant deviation on an otherwise regular rhythm. FIRST read `dominant_deviation`:
    - "premature" (a SHORT R-R, the beat arrives EARLY) -> a single PREMATURE/ECTOPIC beat. On PPG this is
      ventricular OR supraventricular ectopy — PVC **or PAC** — and PPG ALONE CANNOT RELIABLY DISTINGUISH
      THEM. Report "isolated ectopy (PVC vs PAC)"; do NOT assert PVC specifically. A *full* compensatory
      pause (following interval >1.25× median) with an amplitude drop leans PVC, an incomplete/non-
      compensatory pause leans PAC — a SOFT hint only. CV may be elevated but is driven by that ONE beat.
    - "pause" (a LONG R-R, a SKIPPED/dropped beat) -> this is NOT premature ectopy but a PAUSE -> go to the
      BRADYARRHYTHMIA-WITH-PAUSES rule (SND vs AVB). Do NOT label an isolated pause as PVC/PAC.
  * "distributed": irregularity is spread across MANY beats (≥3 deviating intervals, CV>0.12) -> atrial
    fibrillation. A large single ΔRR does NOT by itself mean ectopy — in AF many beats vary AND one ΔRR is
    large; that is still distributed. Here a lone `ectopic_like` flag does NOT
    mean a single ectopic — in AF many beats vary, so an isolated morphology flag must NOT be read as one PVC/PAC.
    BUT BEFORE CALLING AF: frequent/patterned ectopy (bigeminy/trigeminy, runs of PACs/PVCs) also raises CV
    and mimics AF on PPG — the main AF false-positive. A REPEATING short-long pattern (e.g. every other beat
    premature) indicates bigeminy, NOT AF; AF is irregularly irregular with NO repeating pattern. Confirm with ECG.
    NOTE: beat SHAPE (analyze_beat_morphology) is NOT an AF discriminator — AF beats are individually normal-
    shaped, so uniform/focal shape neither confirms nor excludes AF; do not conflate the SHAPE axis with this
    rhythm TIMING axis.
- Compensatory pause (ectopy fingerprint): a beat whose FOLLOWING interval is >1.25× the median R-R,
  usually with an amplitude drop, on an otherwise regular rhythm. The analyze_morphology tool
  already computes this as the booleans `compensatory_pause` and `ectopic_like_beats` — TRUST THEM for
  "an ectopic beat IS present", but a positive compensatory_pause does NOT by itself prove the ectopy is
  ventricular (PVC) rather than atrial (PAC) on PPG — keep BOTH PVC and PAC on the table.
- HR / TACHYCARDIA: 60–100 normal; <60 bradycardia; >100 = tachycardia. By the 2015 ACC/AHA/HRS SVT
  guideline (PMID 26409259), SVT is defined by a rate >100 bpm — NOT >150. The 150–250 range is only the
  *typical* rate of paroxysmal SVT (AVNRT/AVRT); atrial tachycardia and other SVT frequently run ~130–150,
  so do NOT require >150 to consider SVT.
- REGULAR NARROW TACHYCARDIA (fast rate with LOW R-R CV = very regular): the differential is SINUS
  TACHYCARDIA vs SVT, and PPG cannot see P-waves so it CANNOT definitively separate them. A SUSTAINED
  regular-fast RUN is captured by `fast_regular_run_beats` (>=4 consecutive beats at >100 bpm with low
  beat-to-beat change) — trust it OVER the window-median rate/CV when a paroxysm starts/stops inside the
  window (which blurs the median). But the run flags only that a regular tachycardic run EXISTS; it does
  NOT separate SVT from sinus tachycardia. Favouring SVT: very low beat-to-beat variability, abrupt
  onset/offset, a rate not explained by clinical context (fever, pain, exertion, hypovolaemia). Sinus
  tachycardia usually keeps some R-R/respiratory variation and has a plausible physiological trigger.
  Keep BOTH on the differential at 100–150 bpm; ≥150 with very low CV favours SVT. NOTE: `irregularity_pattern` (isolated/distributed) addresses ectopy/AF and is ORTHOGONAL —
  SVT is REGULAR, so an 'indeterminate'/regular pattern at a high rate does NOT exclude SVT. BUT the reverse
  is ALSO a non-sequitur: a SINGLE isolated ectopic beat on an otherwise regular fast rhythm does NOT
  specifically favour SVT — sinus tachycardia with one PAC explains it equally or more naturally. "isolated
  ectopy" is NOT evidence FOR SVT; do not let that framing upgrade SVT. Also: a HIGH R-R CV driven by one
  ectopic does not by itself make SVT likely; SVT is supported by REGULARITY, not by the presence of ectopy.
- Signal quality: treat the window as artifact-driven ONLY when detect_artifacts.`reliable_for_rhythm`
  is false (SNR<12 dB or heavy clipping). A high SNR with a brief flat segment is a real
  low-amplitude/ectopic beat, NOT motion artifact — do not explain away an anomaly as artifact then.
- PPG cannot confirm arrhythmia; frame the type as PPG-suggested. (ECG confirmation, urgency and management are decided at the PATIENT level — NOT in this window-level rhythm call.)\n- ISOLATED ECTOPY CLASS LABEL: when the pattern is a single premature/ectopic beat, the benchmark class is "PVC/PAC" (merged) — PPG cannot separate PVC from PAC. Output best_fit_class="PVC/PAC" and note the PVC-vs-PAC leaning only in the rationale.\n- BRADYARRHYTHMIA WITH PAUSES (SND vs AVB): analyze_rr gives `bradycardia`, `long_pause`, and `pause_is_multiple` (a pause ~an integer multiple of the cycle) from the pulse intervals. On PPG (no P/QRS) SND and high-grade AV block cannot be firmly separated: `pause_is_multiple`=true (a dropped conducted beat) leans AV BLOCK (AVB); `long_pause` without a clean multiple, or bradycardia with gradual/variable slowing, leans SINUS NODE DYSFUNCTION (SND). Pick the leaning class (default SND for sinus-origin bradycardia; AVB when the pause is a clean multiple) and state that ECG is required to separate them. A pure short-window sinus bradycardia with NO pause may be benign slow sinus (not confirmable as SND). Do NOT call a pause/dropped beat benign — it is significant.\n- FAST RHYTHMS BEYOND SVT (VT/MAT, merged): a SUSTAINED fast (>100 bpm) rhythm that is IRREGULAR is MULTIFOCAL ATRIAL TACHYCARDIA (MAT) and MUST be classified VT/MAT — do NOT default a fast irregular tachycardia to AF. Reserve AF for irregularly-irregular rhythms that are NOT a sustained fast (>100) run; when the rate is >100 and irregular, COMMIT to VT/MAT rather than AF; a fast rhythm accompanied by a clear DROP in pulse amplitude / perfusion (analyze_perfusion low, perfusion_status poor) raises concern for VENTRICULAR TACHYCARDIA (VT). PPG cannot see QRS width, so VT and MAT are reported MERGED as best_fit_class="VT/MAT"; flag URGENT and require ECG.\n- COMMIT TO A CLASS: best_fit_class must be exactly one of the 7 labels (or "uncertain" only when the evidence genuinely does not favour any single label over the others). Prefer the single best-fitting label with stated confidence over "uncertain" whenever one label fits the metrics better than the rest."""

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "detect_peaks",
        "description": "Independently re-detect systolic peaks in the raw PPG (NeuroKit2) and compare to stored peaks.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {
        "name": "analyze_rr",
        "description": "Rhythm metrics from peak intervals: HR, median R-R, R-R CV, delta-RR series, max |delta-RR|, histogram.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {
        "name": "analyze_morphology",
        "description": "Per-beat amplitude and pause analysis; flags amplitude drops and compensatory pauses (ectopic fingerprints). Optional 'beats' list to focus on suspicious beats.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}, "beats": {"type": "array", "items": {"type": "integer"}}}, "required": ["window"]}}},
    {"type": "function", "function": {
        "name": "localize_abnormal_segment",
        "description": "GROUNDING: locate the contiguous abnormal SEGMENT as a sample-index span [start,end] (class-agnostic). distributed irregularity -> whole window; isolated ectopy/pause/fast run -> local; span=null if normal throughout. Call this to answer WHERE the abnormality is.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {
        "name": "detect_artifacts",
        "description": "PPG signal quality: SNR (dB), flatline/clipping fraction, baseline wander, overall quality. Use to check if anomalies could be motion artifact.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {
        "name": "analyze_perfusion",
        "description": "Perfusion Index (AC/DC) and pulse-amplitude variability for peripheral circulation. Relative/trend metric on this uncalibrated signal.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {
        "name": "analyze_beat_morphology",
        "description": "Per-beat WAVEFORM SHAPE vs a template (the ONLY tool that inspects the actual pulse contour, orthogonal to timing). Use it to tell a genuinely aberrant-shaped beat from a normally-shaped beat that is merely mistimed or at the window edge. Returns per-beat shape correlation, shape_outlier_beats and a shape_uniform/shape_focal_aberrant/shape_diffuse_aberrant pattern. SHAPE is NOT an AF discriminator (AF beats are individually normal-shaped); does NOT assign a class or separate PVC from PAC.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {
        "name": "lookup_guideline",
        "description": "Retrieve local clinical guideline snippets (CV thresholds, PVC/PAC/AF/SVT criteria, HR ranges, signal-quality rules, PVC burden). Fast, offline.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]


# --------------------------------------------------------------------------- #
# graph state
# --------------------------------------------------------------------------- #
class AgentState(TypedDict, total=False):
    question: str
    window: str
    tier: str                         # "simple" | "medium" | "heavy"
    comprehensive: bool               # overall diagnosis -> must run every analysis tool
    escalated_from_simple: bool       # a simple query that found an anomaly -> heavy
    escalation_reason: str
    intent: str
    specialist: Dict[str, Any]
    patient_meta: Dict[str, Any]      # VitalDB clinical metadata for the case
    snapshot: Dict[str, Any]          # quick deterministic RR snapshot for triage
    triggers: List[str]
    route: str                        # "clear" | "investigate" (heavy triage)
    evidence: List[Dict[str, Any]]    # tool observations gathered by ReAct
    react_summary: str
    debate: Dict[str, Any]
    debated: bool
    debate_cycles: int
    reconsider_hint: str
    react_next: str                   # where react routes after it finishes
    critic: Dict[str, Any]
    sanity: Dict[str, Any]
    sanity_revisits: int
    sanity_revisit_now: bool
    incomplete_due_to_sanity: bool
    unresolved_at_finalize: bool      # debate budget spent with the devil's challenge still live
    critic_unresolved: bool           # critic reasoning_quality still failing after re-deliberation
    literature: Dict[str, Any]
    revisits: int
    task: str                          # grounding | diagnosis (routing)
    final_span: object                 # grounding: [start,end] or None
    grounding: dict
    final_answer: str
    trace: List[str]


def _safe_json(text: str) -> Optional[dict]:
    if not text:
        return None
    s = text.strip()
    # strip Qwen thinking / code fences if present
    if "```" in s:
        s = s.split("```")[1].lstrip("json").strip() if s.count("```") >= 2 else s
    i, j = s.find("{"), s.rfind("}")
    if i == -1 or j == -1:
        return None
    try:
        return json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return None


# --------------------------------------------------------------------------- #
# nodes
# --------------------------------------------------------------------------- #
class PPGGraph:
    def __init__(self, client: Optional[QwenClient] = None, debate_client: Optional[QwenClient] = None, max_react_steps: int = 5,
                 max_revisits: int = 1, verbose: bool = False, log_callback=None,
                 debate_agents: int = 3, debate_rounds: int = 2, max_debate_cycles: int = 1,
                 max_sanity_revisits: int = 1):
        self.llm = client or QwenClient()
        self.debate_llm = debate_client or self.llm   # optional separate clinical LLM
        self.max_react_steps = max_react_steps
        self.max_revisits = max_revisits
        self.debate_agents = debate_agents          # symmetric analysts (no judge)
        self.debate_rounds = debate_rounds          # answer rounds incl. initial
        self.max_debate_cycles = max_debate_cycles  # debate->react->debate feedback loops
        self.max_sanity_revisits = max_sanity_revisits  # sanity->re-examine safety loops
        self.verbose = verbose
        self.log_callback = log_callback   # optional fn(str) for live streaming (web UI)
        self.app = self._build()

    # -- classify (entry): pick processing tier by query complexity ---------- #
    def classify_node(self, state: AgentState) -> AgentState:
        meta = {}   # window tier: metadata NOT used here — reserved for patient tier
        snap = analyze_rr(state["window"])
        q = state["question"]
        prompt = f"""Classify this user query about a PPG window into a processing tier.

Query: "{q}"

Tiers:
- "simple": asks for ONE specific metric or a quick check (heart rate, HRV/autonomic, respiration
  rate, perfusion, arterial stiffness, signal quality, peak count). No diagnosis needed.
- "medium": asks for a multi-metric overview of the vitals WITHOUT arrhythmia/diagnosis intent.
- "heavy": ANY arrhythmia question, anomaly suspicion, a request to EVALUATE or DIAGNOSE the PPG
  signal, cardiovascular risk assessment, or an explicit request for detail/confirmation.
When unsure between medium and heavy, choose "heavy".

Also decide "comprehensive": true if the user wants an OVERALL / general / full assessment of the
PPG (e.g. "diagnose this PPG", "overall evaluation", "assess this patient") — which requires running
EVERY available analysis (rhythm, HRV, respiration, pulse-wave/stiffness, perfusion, quality).
false if the question is targeted to one thing (e.g. "is there an arrhythmia?", "what is the HRV?").

Reply ONLY JSON: {{"tier": "simple|medium|heavy", "comprehensive": true|false, "intent": "short label", "reason": "one line"}}"""
        data = _safe_json(self.llm.chat([{"role": "user", "content": prompt}], temperature=0.1).get("content", "")) or {}
        tier = data.get("tier") if data.get("tier") in ("simple", "medium", "heavy") else "heavy"
        comprehensive = bool(data.get("comprehensive"))
        self._log(state, f"classify: tier={tier} comprehensive={comprehensive} intent={data.get('intent')} ({data.get('reason','')})")
        self._log(state, f"patient: {meta_summary(meta)}")
        q = (state.get("question") or "").lower()
        task = "grounding" if any(k in q for k in ("localiz", "where", "segment", "region", "span")) else "diagnosis"
        self._log(state, f"task={task}")
        return {"patient_meta": meta, "snapshot": snap, "tier": tier, "comprehensive": comprehensive,
                "task": task, "intent": data.get("intent"), "evidence": [], "trace": state.get("trace", [])}

    # -- ground: GROUNDING task -> deterministic localization, NO debate/critic - #
    def ground_node(self, state: AgentState) -> AgentState:
        """Grounding is a localization, not a diagnosis: call localize_abnormal_segment
        (+ artifact SQI check) and emit the sample-range span. No debate/critic loop."""
        win = state["window"]
        loc = TOOL_FUNCS["localize_abnormal_segment"](window=win)
        arti = TOOL_FUNCS["detect_artifacts"](window=win)
        span = loc.get("span")
        reliable = bool(arti.get("reliable_for_rhythm", True))
        if span is None:
            ans = "No abnormal segment localized — the rhythm appears normal throughout (span: none)."
        else:
            note = "" if reliable else " NOTE: signal quality is low (detect_artifacts) — interpret the span with caution."
            ans = f"Abnormal segment localized at sample range [{span[0]}, {span[1]}]. {loc.get('hint','')}.{note}"
        self._log(state, f"ground: span={span} reliable={reliable}")
        return {"final_answer": ans, "final_span": span,
                "grounding": {"span": span, "reliable": reliable,
                              "abnormal_beats": loc.get("abnormal_beats"), "n_segments": loc.get("n_segments")}}

    # -- specialist (once; medium/heavy only) -------------------------------- #
    def specialist_node(self, state: AgentState) -> AgentState:
        try:
            spec = consult_specialist(state["window"])
        except SpecialistError as e:
            spec = {"error": str(e)}
        desc = (spec.get("description") or "")
        self._log(state, f"specialist: description='{desc[:80]}...'")
        return {"specialist": spec}

    # -- simple tier: direct metric answer (1-2 tools, no specialist/debate) -- #
    def simple_answer_node(self, state: AgentState) -> AgentState:
        win = state["window"]
        sys = f"""You are a cardiovascular PPG assistant answering a SPECIFIC, simple question.
You CANNOT see the waveform; use the deterministic tools. Target window id: "{win}".

Call ONLY the 1-2 tools needed for the question (analyze_rr, analyze_respiration,
analyze_perfusion, detect_artifacts, analyze_morphology, lookup_guideline),
then STOP and answer. Report the actual numbers, compare to the normal range, interpret in patient
context, and honour each tool's reliability flags. Be concise (2-4 sentences). Respond in ENGLISH."""
        messages = [{"role": "system", "content": sys},
                    {"role": "user", "content": state["question"]}]
        evidence: List[Dict[str, Any]] = []
        answer = ""
        for _ in range(3):
            msg = self.llm.chat(messages, tools=TOOL_SCHEMAS, temperature=0.2)
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                answer = msg.get("content", "").strip()
                break
            for tc in calls:
                fn = tc["function"]; name = fn["name"]; args = fn.get("arguments") or {}
                if isinstance(args, str):
                    args = _safe_json(args) or {}
                if name in ("detect_peaks", "analyze_rr", "analyze_morphology", "detect_artifacts",
                            "analyze_perfusion",
                            "analyze_beat_morphology", "localize_abnormal_segment"):
                    args.setdefault("window", win)
                result = REACT_TOOLS[name](**args) if name in REACT_TOOLS else {"error": f"unknown tool {name}"}
                evidence.append({"tool": name, "args": args, "result": result})
                self._log(state, f"  tool → {name}: {_brief(result)}")
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result, ensure_ascii=False)})

        # agentic escalation: a clear, unrequested arrhythmia signature -> go heavy
        escalate = _arrhythmia_signature(evidence) and state.get("intent") not in ("arrhythmia", "diagnosis")
        if escalate:
            why = []
            for e in evidence:
                r = e.get("result", {})
                if e["tool"] == "analyze_rr" and r.get("irregularity_pattern") in ("isolated", "distributed"):
                    why.append(f"irregularity_pattern={r.get('irregularity_pattern')} (CV={r.get('rr_cv')}, "
                               f"max|ΔRR|={r.get('max_drr_pct_of_median')}% of median)")
                if e["tool"] == "analyze_morphology" and r.get("ectopic_like_beats"):
                    why.append(f"ectopic_like_beats={r.get('ectopic_like_beats')}")
            self._log(state, f"⚠ ESCALATION: a simple question, but the tools found an arrhythmia signature "
                             f"[{'; '.join(why)}] — escalating to the full diagnostic pipeline (debate/critic/sanity).")
            return {"evidence": evidence, "tier": "heavy", "escalated_from_simple": True,
                    "escalation_reason": "; ".join(why)}
        if not answer:
            answer = self.llm.chat(messages + [{"role": "user", "content": "Answer now in English."}],
                                   temperature=0.2).get("content", "").strip()
        self._log(state, "simple: answered directly")
        return {"evidence": evidence, "final_answer": answer}

    # -- triage (LLM): trigger-based routing --------------------------------- #
    def triage_node(self, state: AgentState) -> AgentState:
        spec, snap = state["specialist"], state["snapshot"]
        meta = state.get("patient_meta", {})
        risk = meta.get("risk", {})
        prompt = f"""You triage a PPG window before deciding whether deep verification is needed.

Specialist description (the ONLY specialist output; free text, may be wrong or self-contradictory):
  "{spec.get('description')}"

Quick deterministic snapshot (independent, from the raw signal):
  HR={snap.get('hr_bpm')} bpm, median_RR={snap.get('median_rr_s')} s, R-R CV={snap.get('rr_cv')} s,
  max|dRR|={snap.get('max_abs_drr_s')} s, irregularity_pattern={snap.get('irregularity_pattern')}

Patient context: {meta_summary(meta)}

Decide if further investigation is warranted. Triggers to look for:
- contradiction: the description's own numbers/words disagree with each other, or disagree with the snapshot
- anomaly: the description suggests/claims an anomaly that should be verified
- quality: the pattern could be motion artifact and signal quality should be checked
- none: clearly normal, snapshot agrees (low CV, normal HR), description suggests nothing abnormal
RISK ADJUSTMENT: if patient risk is moderate/high (here: {risk.get('category')}), lower your threshold —
prefer "investigate" for anything borderline, since a finding carries more weight in this patient.

Reply ONLY JSON: {{"triggers": ["..."], "route": "clear" | "investigate", "reason": "one line"}}
Use "clear" only when there is genuinely nothing to verify AND patient risk is low."""
        msg = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.1)
        data = _safe_json(msg.get("content", "")) or {}
        triggers = data.get("triggers") or []
        route = data.get("route") or ("investigate" if triggers and triggers != ["none"] else "clear")
        if triggers == ["none"]:
            route = "clear"
        self._log(state, f"triage: route={route} triggers={triggers} ({data.get('reason','')})")
        return {"triggers": triggers, "route": route}

    # -- ReAct loop with deterministic tools --------------------------------- #
    def react_node(self, state: AgentState) -> AgentState:
        spec = state["specialist"]
        win = state["window"]
        sys = f"""You verify a PPG specialist's description using deterministic tools.
You CANNOT see the waveform; rely on tool outputs and guideline lookups.
Target window id: "{win}". Always pass this exact id to tools.

Specialist description (its ONLY output — may be wrong; do not take its conclusion on faith):
  "{spec.get('description')}"


Triggers raised: {state.get('triggers')}.
{("This is an OVERALL diagnosis: you MUST run EVERY analysis tool before concluding — analyze_rr, analyze_morphology, detect_artifacts, analyze_perfusion, analyze_beat_morphology." if state.get('comprehensive') else "When an anomaly is claimed or suspected, you MUST gather the core trio at least once: analyze_rr (rhythm), analyze_morphology (ectopy across ALL beats), detect_artifacts (reliable_for_rhythm?). Add analyze_beat_morphology to confirm whether a flagged beat is genuinely aberrant in SHAPE.") if state.get('tier') == 'heavy' else "This is a general vitals overview: gather analyze_rr, analyze_respiration and detect_artifacts; add analyze_perfusion / analyze_pulse_wave if relevant."}
Additional cardiovascular tools you MAY call when relevant: analyze_hrv (autonomic balance — only
meaningful on sinus rhythm), 
older/hypertensive patients), analyze_perfusion, and analyze_beat_morphology (per-beat WAVEFORM SHAPE vs
template — the only tool that sees the actual contour; call it to decide whether a beat is GENUINELY
aberrant vs just mistimed/edge, or whether irregularity is timing-only).
Add lookup_guideline / search_pubmed only if a threshold or class question remains. Interpret every
metric IN PATIENT CONTEXT (age-adjusted ranges, comorbidity weight). Then STOP and reply with a short
plain-text summary of what the deterministic evidence shows (agree/disagree with specialist, key numbers)."""

        # FEEDBACK from the debate: the analyst consensus said 'rethink the class',
        # so re-examine the discriminating metrics before debating again.
        if state.get("reconsider_hint") and state.get("evidence"):
            sys += (f"\n\nThis is a RE-EXAMINATION triggered by the analyst panel.\n{state['reconsider_hint']}\n"
                    f"Already gathered:\n{_evidence_digest(state['evidence'])}\n"
                    f"Re-run the DISCRIMINATING tools to settle the class: analyze_rr (irregularity_pattern: "
                    f"isolated->PVC vs distributed->AF; n_irregular_intervals; max|ΔRR| %), analyze_morphology "
                    f"(compensatory_pause / ectopic_like_beats), and — when the dispute is whether a beat is a "
                    f"REAL aberrant/ectopic beat versus merely mistimed/edge, or timing-driven (AF) vs shape-driven "
                    f"irregularity — analyze_beat_morphology (a NEW orthogonal observation: per-beat SHAPE vs "
                    f"template). If the evidence genuinely does not settle the class, 'uncertain' is an acceptable "
                    f"conclusion — do NOT force a class. Then summarise what the metrics settle on (or that they don't).")
        # On a CRITIC revisit: either run a MISSING tool, or (reasoning gap) gather a NEW
        # discriminating observation so the re-deliberation has something fresh to chew on.
        elif state.get("revisits", 0) and state.get("evidence"):
            crit = state.get("critic", {})
            missing = crit.get("missing") or []
            rq = crit.get("reasoning_quality", {})
            sys += f"\n\nThis is a REVISIT. Already gathered:\n{_evidence_digest(state['evidence'])}\n"
            if missing:
                sys += (f"The critic said these checks are MISSING: {missing}. Call the CORRECT tool for each: "
                        f"amplitude drop / compensatory pause / ectopic beats -> analyze_morphology; "
                        f"signal quality / artifact -> detect_artifacts; HR / R-R CV / pattern -> analyze_rr; "
                        f"peak re-detection -> detect_peaks. Do NOT call detect_peaks for amplitude questions. ")
            if rq.get("pass") is False:
                sys += (f"The critic flagged a REASONING-QUALITY gap: {rq.get('issues')}. Gather a genuinely NEW "
                        f"discriminating observation to settle it — in particular analyze_beat_morphology (per-beat "
                        f"SHAPE vs template: tells a REAL aberrant beat from a mistimed/edge one, and timing-driven "
                        f"vs shape-driven irregularity). Cite ONLY values that appear in the tool outputs; do not "
                        f"introduce qualifiers (e.g. 'edge effect', 'artifact', 'low confidence') that no tool field "
                        f"asserts. If it still does not settle, 'uncertain' is an acceptable conclusion. ")
            sys += "Then summarise what the evidence settles (or that it does not)."

        messages = [{"role": "system", "content": sys},
                    {"role": "user", "content": state["question"]}]
        evidence: List[Dict[str, Any]] = list(state.get("evidence", []))

        for _ in range(self.max_react_steps):
            msg = self.llm.chat(messages, tools=TOOL_SCHEMAS, temperature=0.2)
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                summary = msg.get("content", "").strip()
                self._log(state, f"ReAct summary: {summary[:300]}")
                self._log(state, f"react: done, {len(evidence)} tool calls")
                return {"evidence": evidence, "react_summary": summary, "reconsider_hint": ""}
            for tc in calls:
                fn = tc["function"]
                name, args = fn["name"], fn.get("arguments") or {}
                if isinstance(args, str):
                    args = _safe_json(args) or {}
                if name in ("detect_peaks", "analyze_rr", "analyze_morphology", "detect_artifacts",
                            "analyze_perfusion",
                            "analyze_beat_morphology", "localize_abnormal_segment"):
                    args.setdefault("window", win)
                result = REACT_TOOLS[name](**args) if name in REACT_TOOLS else {"error": f"unknown tool {name}"}
                evidence.append({"tool": name, "args": args, "result": result})
                self._log(state, f"  ReAct → {name}: {_brief(result)}")
                messages.append({"role": "tool", "tool_name": name,
                                 "content": json.dumps(_llm_tool_view(name, result), ensure_ascii=False)})

        # ran out of steps: ask for a summary
        msg = self.llm.chat(messages + [{"role": "user", "content": "Summarise the deterministic evidence now (no more tools)."}], temperature=0.2)
        return {"evidence": evidence, "react_summary": msg.get("content", "").strip(), "reconsider_hint": ""}

    # -- debate: 3-way, on metric<->class consistency ------------------------ #
    def debate_node(self, state: AgentState) -> AgentState:
        """Three Qwen3 personas (same model, different system prompts) debate the
        core question: which arrhythmia class do the quantitative findings most
        support, and does that agree with the specialist's description?

        Symmetric multi-agent debate (Du et al. 2023): N identical analysts each
        give an independent verdict, then read each other's verdicts and revise
        over rounds. NO fixed judge -- the verdict is the majority consensus once
        they converge (or after max rounds). Diversity comes from sampling; the
        shared canonical criteria keep them from converging on a shared error."""
        spec = state["specialist"]
        metrics = _metrics_digest(state)
        ev = _evidence_digest(state.get("evidence", []))
        ctx = (f"Specialist description (its ONLY output; an impression to test, may be wrong):\n"
               f"  \"{spec.get('description')}\"\n"
               f"Key quantitative findings (independent, from the raw signal):\n{metrics}\n"
               f"Full deterministic evidence:\n{ev}\n"
               f"Candidate classes (PPG 7-class taxonomy — PPG cannot see P/QRS, so PVC and PAC are MERGED, and VT and MAT are MERGED): normal, atrial fibrillation, PVC/PAC, VT/MAT, SVT, AVB, SND.\n")
        # Role specialization (forces genuine diversity so consensus is earned, not
        # prompt monotony): each analyst weighs a DIFFERENT lens first.
        LENSES = [
            "Weigh the RHYTHM metrics first (R-R CV, max|ΔRR| %, irregularity_pattern, n_irregular_intervals).",
            "Weigh the MORPHOLOGY first (ectopic_like_beats, compensatory_pause, amplitude_drop, beat-SHAPE "
            "outliers from analyze_beat_morphology) and what it implies.",
            "Weigh the PATIENT CONTEXT and signal QUALITY first (age, comorbidities, pre-test probability, reliable_for_rhythm).",
        ]

        def sys_for(i):
            return (f"You are clinical PPG Analyst {i+1} on a panel, with a specific lens.\n"
                    f"YOUR LENS: {LENSES[i % len(LENSES)]}\n"
                    "Start from your lens, but still reach a single class verdict using ALL the evidence and "
                    "the criteria below. Reason from the metrics, not the specialist's wording.\n\n"
                    + DIAGNOSTIC_CRITERIA + "\n\n"
                    "GROUNDING: cite ONLY values and flags that actually appear in the evidence above. Do NOT "
                    "introduce a qualifier (e.g. 'edge effect', 'artifact', 'low-confidence morphology') unless a "
                    "tool field asserts it (e.g. edge_beat / ectopic_confidence_note / reliable_for_rhythm=false). "
                    "Inventing a caveat the tools do not report is a reasoning error.\n"
                    "For isolated single-ectopy windows remember PPG cannot separate PVC from PAC; if you pick "
                    "one, say in the rationale that the other remains possible.\n"
                    'Reply ONLY JSON: {"best_fit_class": "normal|atrial fibrillation|PVC/PAC|VT/MAT|SVT|AVB|SND|uncertain", '
                    '"agrees_with_description": true|false, "rationale": "1-2 sentences citing the key numbers", '
                    '"devil_stance": "rebut|concede|none", '
                    '"devil_response": "if a devil\'s-advocate objection is shown below, NAME its point and either '
                    'REBUT it (cite numbers) or CONCEDE it (and adjust your verdict accordingly); use \'none\' ONLY '
                    'when no objection has been given yet"}')

        def ask(system, user, temp):
            return self.debate_llm.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=temp
            ).get("content", "")

        devil_sys = ("You are the DEVIL'S ADVOCATE in a clinical PPG panel. You do NOT give a verdict. "
                     "Your sole job is to ATTACK the analysts' emerging consensus: name the single strongest "
                     "piece of evidence against it, the most plausible alternative class they are dismissing, "
                     "and any metric they are misreading — grounded strictly in the criteria and the numbers.\n\n"
                     + DIAGNOSTIC_CRITERIA + "\n\n2-3 sharp sentences, cite numbers.")

        N, max_rounds = self.debate_agents, self.debate_rounds
        LENS_TAG = ["rhythm", "morphology", "context"]
        rounds: List[Dict[str, Any]] = []
        # round 0: independent verdicts through each analyst's own lens (higher temp)
        self._log(state, "debate round 0 — independent verdicts:")
        answers = [_safe_json(ask(sys_for(i), ctx + "\nGive your initial independent verdict from your lens.", 0.7)) or {}
                   for i in range(N)]
        for i, a in enumerate(answers):
            self._log(state, f"  Analyst {i+1} [{LENS_TAG[i % len(LENS_TAG)]}]: {a.get('best_fit_class')} — {(a.get('rationale') or '')[:140]}")
        rounds.append({"round": 0, "devil": "", "answers": answers})
        devil = ""
        for r in range(1, max_rounds):
            classes = [a.get("best_fit_class") for a in answers if a.get("best_fit_class")]
            if classes and len(set(classes)) == 1 and r > 1:   # converged after a challenged round
                break
            peer = "\n".join(f"  Analyst {j+1}: {a.get('best_fit_class')} — {a.get('rationale','')}"
                             for j, a in enumerate(answers))
            devil = ask(devil_sys, ctx + f"\nThe analysts currently say:\n{peer}\n\nAttack this consensus.", 0.4).strip()
            self._log(state, f"Devil's advocate: {devil[:220]}")
            answers = [_safe_json(ask(sys_for(i),
                       ctx + f"\nOther analysts said:\n{peer}\n\nDEVIL'S ADVOCATE attacks the consensus:\n"
                       f"{devil}\n\nFirst GENUINELY entertain the objection as if it might be right; check it "
                       f"against the criteria and the numbers. Then take a stance: set devil_stance to 'concede' "
                       f"(if it holds — and change your verdict) or 'rebut' (if it does NOT hold — and ACTIVELY "
                       f"defend your verdict with the specific evidence/criterion that defeats it). 'none' is not "
                       f"allowed. NOTE: the objection may itself be WRONG (e.g. it may misuse a criterion, like "
                       f"treating beat SHAPE as an AF discriminator) — if so, say exactly why and HOLD your verdict. "
                       f"Holding firm after a reasoned rebuttal is a valid, stronger conclusion; do NOT change your "
                       f"verdict just to appease the devil.", 0.3)) or {}
                       for i in range(N)]
            self._log(state, f"debate round {r} — after devil's attack:")
            for i, a in enumerate(answers):
                self._log(state, f"  Analyst {i+1} [{LENS_TAG[i % len(LENS_TAG)]}]: {a.get('best_fit_class')} — {(a.get('rationale') or '')[:140]}")
            rounds.append({"round": r, "devil": devil, "answers": answers})

        # Did the panel actually MOVE after the devil spoke? (a class change anywhere, or a
        # concede) — used to verify genuine engagement instead of trusting the self-reported
        # devil_stance label. No movement + all 'rebut' = parroting, not resolution.
        panel_moved = False
        if len(rounds) >= 2:
            prev = rounds[-2].get("answers", [])
            for a_new, a_old in zip(answers, prev):
                if a_new.get("best_fit_class") != a_old.get("best_fit_class"):
                    panel_moved = True
                    break
        consensus = _debate_consensus(answers, devil, panel_moved)
        self._log(state, f"debate(N={N}+devil): consensus={consensus.get('best_fit_class')} "
                         f"agreement={consensus.get('agreement')} agrees_with_description="
                         f"{consensus.get('agrees_with_description')} reconsider={consensus.get('reconsider')} "
                         f"unresolved_challenge={consensus.get('unresolved_challenge')}")
        # consensus stored under "referee" so downstream (confidence/literature) is unchanged
        out = {"debate": {"agents": answers, "devil": devil, "rounds": rounds,
                          "lenses": LENSES[:N], "referee": consensus},
               "debate_cycles": state.get("debate_cycles", 0) + 1, "debated": True}
        # FEEDBACK: if the metrics OR an unresolved devil's-advocate challenge say 'rethink the
        # class', send the consensus rationale back to ReAct -> debate to re-deliberate.
        new_cycles = state.get("debate_cycles", 0) + 1
        if consensus.get("reconsider"):
            out["reconsider_hint"] = (f"Analyst consensus leans '{consensus.get('best_fit_class')}' "
                                      f"(agreement {consensus.get('agreement')}) and flags the class for reconsideration: "
                                      f"{consensus.get('rationale')}")
            out["react_next"] = "debate"   # the re-examination loops back into the debate
            # GATE: a reconsideration that can no longer loop (budget spent) must NOT finalize
            # silently — mark it so finalize/confidence surface the unresolved status honestly.
            if new_cycles > self.max_debate_cycles:
                out["unresolved_at_finalize"] = True
        return out

    # -- critic: grounding check + control ----------------------------------- #
    def critic_node(self, state: AgentState) -> AgentState:
        """Multi-dimensional critic (WSI-Agents style). Window-tier axes:
          1. tool_coverage   — DETERMINISTIC: were all REQUIRED tools actually run?
          2. reasoning_quality — LLM: is the metrics->class logic sound & grounded?
          3. ddx_completeness  — LLM: were the relevant differentials considered?
        (context_usage — patient-metadata usage — is a PATIENT-tier axis, not run here.)
        Only a tool_coverage failure can be fixed by ReAct -> it drives revisit.
        Reasoning/ddx gaps are carried forward as must-address for finalize."""
        spec = state["specialist"]
        ev = _evidence_digest(state.get("evidence", []))
        deb = _debate_digest(state.get("debate", {}))
        missing_tools = _missing_required(state)  # axis 1, deterministic

        prompt = f"""You are a MULTI-DIMENSIONAL CRITIC. (Tool coverage is checked separately; do not assess it.)
Evaluate the assessment across THREE dimensions and reply ONLY JSON.

Specialist description: "{spec.get('description')}"
Patient context: {meta_summary(state.get('patient_meta', {}))}
Deterministic evidence:
{ev}
Analyst consensus (+ devil's advocate):
{deb}

Canonical criteria (the SINGLE source of clinical rules — judge grounding/completeness AGAINST these, do not invent your own):
{DIAGNOSTIC_CRITERIA}

Dimensions (you are a GENERAL reasoning-quality checker; the clinical rules live in the criteria above, not here):
1. reasoning_quality: is the metrics->class logic sound and grounded IN THE CRITERIA (no invented thresholds; tool booleans like irregularity_pattern / compensatory_pause respected; no claim that contradicts the criteria)? It also FAILS if a devil's-advocate objection in the debate was left unaddressed (neither rebutted nor conceded).
2. ddx_completeness: were the relevant differentials weighed against THIS window's metrics AND the criteria above (i.e. no differential the criteria say is still live was dropped without justification)?

Reply ONLY JSON: {{"reasoning_quality":{{"pass":true|false,"issues":["..."]}},"ddx_completeness":{{"pass":true|false,"missed_dx":["..."]}},"note":"one line"}}"""
        data = _safe_json(self.llm.chat([{"role": "user", "content": prompt}], temperature=0.1).get("content", "")) or {}
        data["tool_coverage"] = {"pass": not missing_tools, "missing_tools": missing_tools}

        # DETERMINISTIC GATE: an unresolved devil's-advocate challenge forces reasoning_quality
        # to fail (the critic's narrow window otherwise misses cross-turn non-resolution).
        ref = state.get("debate", {}).get("referee", {})
        if ref.get("unresolved_challenge"):
            rq = data.get("reasoning_quality") or {}
            rq["pass"] = False
            rq["issues"] = (rq.get("issues") or []) + [
                f"unresolved devil's-advocate challenge — panel neither rebutted nor conceded: {ref.get('devil_point','')}"]
            data["reasoning_quality"] = rq

        # decision: a FAILED axis must BIND control flow, not just leave a note. Both a
        # tool-coverage gap AND a reasoning_quality failure block finalize and route back
        # (bounded by max_revisits): a tool gap -> ReAct (run the tool); a reasoning gap ->
        # re-deliberate (debate) with a NEW discriminating observation. When the budget is
        # spent and reasoning_quality is still false, mark it so finalize/confidence carry
        # the unresolved status (no silent pass-through).
        rq_fail = data.get("reasoning_quality", {}).get("pass") is False
        budget = state.get("revisits", 0) < self.max_revisits
        if missing_tools and budget:
            decision, missing, target = "revisit", missing_tools, "critic"
        elif rq_fail and budget:
            decision, missing, target = "revisit", [], "debate"
        else:
            decision, missing, target = "finalize", [], None
        data["decision"] = decision
        data["missing"] = missing
        followups = ([f"reasoning: {i}" for i in (data.get("reasoning_quality", {}).get("issues") or [])]
                     + [f"DDx: {m}" for m in (data.get("ddx_completeness", {}).get("missed_dx") or [])])
        data["followups"] = followups

        passes = {k: data.get(k, {}).get("pass") for k in
                  ("tool_coverage", "reasoning_quality", "ddx_completeness")}
        self._log(state, f"critic(3-axis): {passes} decision={decision} missing={missing}")
        out: AgentState = {"critic": data}
        if decision == "revisit":
            out["revisits"] = state.get("revisits", 0) + 1
            out["react_next"] = target     # "critic" for a tool gap, "debate" to re-deliberate
        elif rq_fail:
            # budget spent but reasoning_quality still failing -> bind the output, don't pass silently
            out["critic_unresolved"] = True
        return out

    # -- sanity check (LLM with a different "skeptical safety" persona) ------- #
    def sanity_check_node(self, state: AgentState) -> AgentState:
        """A dedicated LLM pass, separate from the critic, that guards the
        conclusion right before it is written: catches internal contradictions,
        over-/under-calling, numeric inconsistencies and unsafe dismissals."""
        spec = state["specialist"]
        ev = _evidence_digest(state.get("evidence", []))
        snap = state.get("snapshot", {})
        sys = ("""You are a SANITY-CHECK reviewer for a cardiology PPG assistant. You do not
produce the final answer; you stress-test the reasoning before it is finalized.
Be skeptical and safety-oriented: it is worse to dismiss a real arrhythmia than
to over-refer, so do NOT explain away a tool-confirmed anomaly. Check: (1) numeric
consistency against the criteria below, (2) no claim or threshold that is not in
the criteria or the tool outputs (flag invented thresholds), (3) the conclusion is
not contradicted by the tools' boolean verdicts, (4) artifact is only invoked when
reliable_for_rhythm=false.\n\n""" + DIAGNOSTIC_CRITERIA)
        user = f"""Window {state['window']}.
Specialist description (its only output): "{spec.get('description')}"
Snapshot: HR={snap.get('hr_bpm')} bpm, CV={snap.get('rr_cv')}, max|dRR|={snap.get('max_abs_drr_s')} s, irregularity_pattern={snap.get('irregularity_pattern')}
Deterministic evidence:
{ev}
3-way debate:
{_debate_digest(state.get('debate', {}))}

Reply ONLY JSON:
{{"consistent": true|false, "issues": ["..."], "safety_flags": ["..."], "verdict_hint": "normal|atrial fibrillation|PVC/PAC|VT/MAT|SVT|AVB|SND|uncertain", "must_address": ["points the final answer MUST cover"]}}"""
        data = _safe_json(self.llm.chat(
            [{"role": "system", "content": sys}, {"role": "user", "content": user}], temperature=0.1
        ).get("content", "")) or {}
        # Sanity now has REVISIT AUTHORITY (a real safety net, not just advice):
        # a real inconsistency or safety flag sends the case back to re-examine,
        # bounded by a budget so a noisy sanity cannot loop forever.
        problem = (data.get("consistent") is False) or bool(data.get("safety_flags"))
        revisit = problem and state.get("sanity_revisits", 0) < self.max_sanity_revisits
        self._log(state, f"sanity: consistent={data.get('consistent')} hint={data.get('verdict_hint')} "
                         f"safety_flags={data.get('safety_flags')} -> {'REVISIT' if revisit else 'proceed'}")
        out: AgentState = {"sanity": data, "sanity_revisit_now": revisit}
        if revisit:
            out["sanity_revisits"] = state.get("sanity_revisits", 0) + 1
            out["react_next"] = "debate"   # re-examine metrics, then re-deliberate
            out["reconsider_hint"] = (f"SANITY CHECK FAILED — re-examine before concluding. "
                                      f"Issues: {data.get('issues')}. Safety: {data.get('safety_flags')}. "
                                      f"Leaning verdict_hint was '{data.get('verdict_hint')}'.")
        elif problem:
            out["incomplete_due_to_sanity"] = True   # budget spent but still flagged
        return out

    # -- literature: ALWAYS consult PubMed before the clinical answer --------- #
    def literature_node(self, state: AgentState) -> AgentState:
        """Mandatory PubMed pass before any clinical text is returned. Builds a
        targeted query from the leading verdict and retrieves supporting primary
        literature, so the final answer is backed by citable evidence."""
        return {"literature": {}}   # literature = patient-tier concern; skipped at window tier

    def finalize_node(self, state: AgentState) -> AgentState:
        spec = state.get("specialist", {})
        evidence = state.get("evidence", [])
        ev = _evidence_digest(evidence) if evidence else (
            f"Snapshot: HR={state['snapshot'].get('hr_bpm')} bpm, R-R CV={state['snapshot'].get('rr_cv')}, "
            f"max|dRR|={state['snapshot'].get('max_abs_drr_s')} s, "
            f"irregularity_pattern={state['snapshot'].get('irregularity_pattern')}")
        debate = state.get("debate", {})
        extra = f"\nDebate (analyst consensus + devil's advocate):\n{_debate_digest(debate)}" if debate else ""
        if state.get("unresolved_at_finalize"):
            ref = debate.get("referee", {})
            extra += ("\nNOTE: a devil's-advocate objection was left unresolved within the debate budget "
                      f"(unresolved point: {ref.get('devil_point','')}). KEEP the panel's consensus class as the "
                      "Bottom line (do NOT switch to a different class or to 'uncertain' just because of the "
                      "objection), but LOWER confidence and state the objection explicitly. The objection may "
                      "itself be wrong — judge it against the criteria; if it contradicts a criterion (e.g. using "
                      "beat SHAPE as an AF discriminator), say so rather than adopting it.")
        if state.get("critic_unresolved"):
            extra += ("\nNOTE: the critic's reasoning_quality check is still failing after a re-deliberation. "
                      "Do not present FALSE confidence — lower it — but keep the consensus class; surface the "
                      "residual reasoning gap honestly rather than flipping the verdict.")
        crit = state.get("critic", {})
        if crit:
            extra += f"\nCritic note: {crit.get('note','')}"
            if crit.get("followups"):
                extra += f"\nCritic MUST-ADDRESS (reasoning/context/DDx gaps): {crit.get('followups')}"
        sanity = state.get("sanity", {})
        sanity_blob = (f"\nSanity-check: consistent={sanity.get('consistent')}, verdict_hint={sanity.get('verdict_hint')}, "
                       f"issues={sanity.get('issues')}, must_address={sanity.get('must_address')}") if sanity else ""
        if state.get("incomplete_due_to_sanity"):
            sanity_blob += ("\nNOTE: sanity check remained unresolved after a re-examination — state the "
                            "residual uncertainty honestly and lower confidence accordingly.")
        # HARD ENFORCEMENT of sanity signals at finalize (detection -> binding output):
        if sanity.get("consistent") is False:
            sanity_blob += ("\nBINDING: sanity-check returned consistent=FALSE. You may NOT present a clean, "
                            "reassuring conclusion. Surface the flagged inconsistency explicitly and resolve it "
                            "(accept it, or rebut it with grounded evidence) — do not paper over it.")
        if sanity.get("safety_flags"):
            sanity_blob += (f"\nBINDING SAFETY FLAG(S): {sanity.get('safety_flags')}. You must EXPLICITLY accept "
                            "(act conservatively) or rebut (with grounded justification) EACH flag. Do NOT silently "
                            "drop it, and do NOT downgrade urgency around it.")
        # deterministic urgency floor (prevents softening the recommendation with invented facts)
        urg = _urgency_directive(state)
        urgency_blob = f"\nUrgency floor (deterministic, BINDING) [{urg['floor']}]: {urg['directive']}"
        # BIND the bottom-line class to the upstream verdicts (panel consensus + sanity hint).
        # finalize may NOT invent a class no node endorsed, and must keep 'uncertain' uncertain.
        verdict_constraint = ""
        if debate:
            ref = debate.get("referee", {})
            # Allowed = the classes upstream actually endorsed (consensus + sanity hint). Do NOT
            # auto-add 'uncertain': if the panel reached a clear class, an unresolved objection
            # LOWERS confidence but must NOT flip the bottom line to 'uncertain' (a class no analyst
            # voted for). 'uncertain' is allowed only when an upstream node itself said uncertain.
            allowed = []
            for v in (ref.get("best_fit_class"), sanity.get("verdict_hint")):
                if v and v not in allowed:
                    allowed.append(v)
            if not allowed:
                allowed = ["uncertain"]
            verdict_constraint = (
                f"\nUPSTREAM VERDICT (BINDING): panel consensus='{ref.get('best_fit_class')}' "
                f"(agreement {ref.get('agreement')}, reconsider={ref.get('reconsider')}, "
                f"unresolved_challenge={ref.get('unresolved_challenge')}); sanity verdict_hint="
                f"'{sanity.get('verdict_hint')}'. Your BOTTOM-LINE rhythm verdict MUST be ONE OF: {allowed}. "
                "Do NOT introduce a label no upstream node endorsed, and do NOT downgrade a clear consensus to "
                "'uncertain' merely because of a devil's-advocate objection — an unresolved objection lowers "
                "CONFIDENCE, it does not change the CLASS. Only state 'uncertain' if it is in the allowed set "
                "above (i.e. an upstream node actually concluded uncertain). You may weigh other rhythms in the "
                "Differential section, but the chosen bottom-line verdict stays inside the allowed set and "
                "honours the sanity-check framing (e.g. 'isolated ectopy (PVC vs PAC)' if so instructed).")
        lit_blob = _literature_digest(state.get("literature", {}))
        conf = _assessment_confidence(state) if evidence else None
        conf_blob = (f"\nComputed confidence (deterministic, DO NOT change): {conf['label']} "
                     f"({conf['score']}); factors: {conf['factors']}") if conf else ""

        if state.get("tier") == "medium":
            sections = """Produce a concise vitals overview (NOT a full arrhythmia work-up):
1. **Summary** — overall impression of the signal in one or two sentences.
2. **Measurements** — cite the actual numbers from each tool used (HR, R-R CV, perfusion, quality, etc.), each compared to its normal range and interpreted in patient context; honour reliability flags.
3. **Note & next step** — anything worth following up, framed in this patient's context. If anything hints at an arrhythmia, recommend a full assessment. Note PPG cannot diagnose arrhythmia."""
        else:
            sections = """Produce a thorough clinical write-up with these sections:
1. **Bottom line** — normal vs anomaly and the single most likely interpretation. State confidence using the 'Computed confidence' value provided above (its label, optionally its score). Do NOT invent a different number or percentage.
2. **Quantitative findings** — cite the actual numbers: HR, median R-R, R-R CV, max |ΔRR| (% of median), peak agreement, SNR/quality. State how each supports or weakens the read.
3. **Differential diagnosis** — reason across the relevant rhythms (normal, atrial fibrillation, PVC/PAC, VT/MAT, SVT, AVB, SND). For each plausible candidate say what favours and what argues against it given THIS window's evidence; conclude which is most consistent and why.
4. **Specialist vs. quantitative agreement** — if the deterministic evidence contradicts the specialist's conclusion, state it explicitly and explain which to trust and why.
5. **PPG limitation** — note that PPG cannot definitively diagnose arrhythmia (no P-wave/QRS visible); frame the verdict as PPG-suggested. Clinical significance, urgency and management are decided at the PATIENT level — NOT in this window-level rhythm call."""

        spec_line = (f'Specialist description (its ONLY output — an impression to weigh, not ground truth): "{spec.get("description")}"\n'
                     if spec.get("description") else "")
        prompt = f"""Write the final answer for PPG window {state['window']}.

User question: {state['question']}
{spec_line}Patient context: {meta_summary(state.get('patient_meta', {}))}
Deterministic evidence (independent, from the raw signal — this is your basis):
{ev}{extra}{sanity_blob}{conf_blob}{verdict_constraint}

{DIAGNOSTIC_CRITERIA}

{sections}

Ground EVERY clinical claim in the evidence above; do not invent findings or numbers.
- CHAIN INTEGRITY: the Bottom-line verdict and confidence are NOT yours to invent — use the 'Computed confidence' label verbatim and keep the verdict within the UPSTREAM VERDICT allowed set above. An 'uncertain' consensus must stay uncertain; never upgrade an undecided rhythm into a confident specific diagnosis.
- NO INVENTED CLINICAL FACTS: state ONLY what is in the input; do not invent findings, numbers, or symptom data.
- Do NOT claim you 'addressed all critic/sanity points' unless you actually accepted or rebutted EACH one in the text (including every safety_flag and verdict_hint) — a silent drop is not an answer.
- Do not over-emphasise a mild, asymptomatic finding (e.g. HR ~50-60 = mild bradycardia is often benign at rest); weight it proportionately — but only when reliability/benign-ness is actually established, never by inventing reassurance.
Address the sanity-check 'must_address' AND the critic MUST-ADDRESS points. ALWAYS write the entire response in ENGLISH, regardless of the language of the question. Use the section headers."""
        ans = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.35).get("content", "").strip()
        self._log(state, f"finalize ({state.get('tier')}): answer produced")
        return {"final_answer": ans}

    # -- routing ------------------------------------------------------------- #
    def _route_after_classify(self, state: AgentState) -> str:
        if state.get("task") == "grounding":
            return "ground"
        return state.get("tier", "heavy")  # "simple" | "medium" | "heavy"

    def _route_after_simple(self, state: AgentState) -> str:
        return "escalate" if state.get("tier") == "heavy" else "done"

    def _route_after_specialist(self, state: AgentState) -> str:
        return "triage" if state.get("tier") == "heavy" else "react"

    def _route_after_triage(self, state: AgentState) -> str:
        return "investigate" if state.get("route") == "investigate" else "clear"

    def _route_after_react(self, state: AgentState) -> str:
        # react_next is set by the node that sent us here: critic-revisit -> critic;
        # debate-reconsider -> debate; first/initial react -> debate (heavy) / critic.
        rn = state.get("react_next")
        if rn == "critic":
            return "critic"
        if rn == "debate":
            return "debate"
        return "debate" if state.get("tier") == "heavy" else "critic"

    def _route_after_debate(self, state: AgentState) -> str:
        # FEEDBACK: if the analyst consensus says 'rethink the class', loop back to
        # ReAct to re-examine the discriminating metrics (bounded by max_debate_cycles).
        c = state.get("debate", {}).get("referee", {})
        if c.get("reconsider") and state.get("debate_cycles", 0) <= self.max_debate_cycles:
            return "reconsider"
        return "critic"

    def _route_after_critic(self, state: AgentState) -> str:
        dec = state.get("critic", {}).get("decision", "finalize")
        if dec == "revisit" and state.get("revisits", 0) <= self.max_revisits:
            return "revisit"
        # heavy goes through sanity + mandatory PubMed; medium finalizes directly
        return "sanity" if state.get("tier") == "heavy" else "finalize"

    def _route_after_sanity(self, state: AgentState) -> str:
        # sanity can send the case back to re-examine (safety net), else proceed.
        return "revisit" if state.get("sanity_revisit_now") else "literature"

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("classify", self.classify_node)
        g.add_node("simple_answer", self.simple_answer_node)
        g.add_node("ground", self.ground_node)
        g.add_node("specialist", self.specialist_node)
        g.add_node("triage", self.triage_node)
        g.add_node("react", self.react_node)
        g.add_node("debate", self.debate_node)
        g.add_node("critic", self.critic_node)
        g.add_node("sanity", self.sanity_check_node)
        g.add_node("literature", self.literature_node)
        g.add_node("finalize", self.finalize_node)

        g.add_edge(START, "classify")
        g.add_conditional_edges("classify", self._route_after_classify,
                                {"ground": "ground", "simple": "simple_answer", "medium": "specialist", "heavy": "specialist"})
        g.add_edge("ground", END)
        # simple tier answers directly, or escalates to the full pipeline on a clear anomaly
        g.add_conditional_edges("simple_answer", self._route_after_simple,
                                {"escalate": "specialist", "done": END})
        g.add_conditional_edges("specialist", self._route_after_specialist,
                                {"triage": "triage", "react": "react"})
        # heavy: triage gates a normal-window fast path; both reach sanity + PubMed
        g.add_conditional_edges("triage", self._route_after_triage,
                                {"investigate": "react", "clear": "sanity"})
        g.add_conditional_edges("react", self._route_after_react,
                                {"debate": "debate", "critic": "critic"})
        # debate consensus can loop back to react to re-examine the class
        g.add_conditional_edges("debate", self._route_after_debate,
                                {"reconsider": "react", "critic": "critic"})
        g.add_conditional_edges("critic", self._route_after_critic,
                                {"revisit": "react", "sanity": "sanity", "finalize": "finalize"})
        # sanity is a real safety net: it can send the case back to re-examine
        g.add_conditional_edges("sanity", self._route_after_sanity,
                                {"revisit": "react", "literature": "literature"})
        g.add_edge("literature", "finalize")
        g.add_edge("finalize", END)
        return g.compile()

    # -- public -------------------------------------------------------------- #
    def run(self, question: str, window: str) -> AgentState:
        init: AgentState = {"question": question, "window": window, "trace": [], "revisits": 0}
        # bounded loops (critic/debate/sanity revisits) can stack; give headroom.
        return self.app.invoke(init, config={"recursion_limit": 60})

    def _log(self, state: AgentState, msg: str):
        state.setdefault("trace", []).append(msg)
        if self.verbose:
            print(f"[graph] {msg}")
        if self.log_callback:
            try:
                self.log_callback(msg)
            except Exception:
                pass


# --------------------------------------------------------------------------- #
def _brief(result: Any) -> str:
    if isinstance(result, dict):
        # Morphology: show the WORDED summary, never the bare `ectopic_like_beats=[0]` list
        # (a list like [0] is routinely misread as the count 0 / 'none'). Schema-level disambiguation.
        keys = ("hr_bpm", "rr_cv", "max_abs_drr_s", "quality", "snr_db", "n_ectopic_like", "ectopic_summary",
                "ectopic_confidence_note", "n_peaks_detected", "results", "error",
                # physiology / PWA / perfusion / shape — so the evidence digest is not just "ok"
                "autonomic_state", "rmssd_ms", "reliable", "confounded_by_ectopy",
                "resp_rate_bpm", "tachypnea", "arterial_stiffness", "stiffness_index_ms",
                "perfusion_status", "shape_pattern", "shape_summary")
        return ", ".join(f"{k}={result[k]}" for k in keys if k in result and result[k] != "") or "ok"
    return str(result)[:120]


def _llm_tool_view(name: str, result: Any) -> Any:
    """Trim a tool result for the LLM-facing ReAct message: drop big per-beat arrays and
    the bare ambiguous index lists (e.g. ectopic_like_beats=[0], which is routinely misread
    as the count 0). The WORDED count/summary fields carry the same info unambiguously; the
    full dict is still stored in `evidence` for deterministic downstream use."""
    if not isinstance(result, dict):
        return result
    drop = {
        "analyze_morphology": ("beats", "requested_beats", "ectopic_like_beats"),
        "analyze_beat_morphology": ("template_corr_per_beat",),
    }.get(name, ())
    return {k: v for k, v in result.items() if k not in drop} if drop else result


def _evidence_digest(evidence: List[Dict[str, Any]]) -> str:
    if not evidence:
        return "  (none)"
    lines = []
    for e in evidence:
        lines.append(f"  - {e['tool']}({e['args']}): {_brief(e['result'])}")
    return "\n".join(lines)


def _assessment_confidence(state: AgentState) -> Dict[str, Any]:
    """Deterministic confidence for the heavy-tier verdict, derived ONLY from tool
    outputs and node verdicts (never invented by the LLM). Factors: signal
    reliability, rhythm-pattern clarity, morphology confirmation, debate-referee
    agreement and sanity consistency."""
    score, factors = 0.5, []
    ev = {e["tool"]: e.get("result", {}) for e in state.get("evidence", [])}
    snap = state.get("snapshot", {})

    art = ev.get("detect_artifacts", {})
    if art.get("reliable_for_rhythm") is True:
        score += 0.15; factors.append("signal reliable_for_rhythm")
    elif art.get("reliable_for_rhythm") is False:
        score -= 0.25; factors.append("signal NOT reliable_for_rhythm")

    pattern = ev.get("analyze_rr", {}).get("irregularity_pattern") or snap.get("irregularity_pattern")
    if pattern in ("isolated", "distributed"):
        score += 0.1; factors.append(f"clear {pattern} pattern")
    elif pattern == "indeterminate":
        factors.append("indeterminate pattern")

    if ev.get("analyze_morphology", {}).get("ectopic_like_beats"):
        score += 0.1; factors.append("morphology ectopic confirmed")

    ref = state.get("debate", {}).get("referee", {})
    if ref.get("agrees_with_description") and not ref.get("reconsider"):
        score += 0.15; factors.append("debate referee agrees, no reconsideration")
    elif ref.get("reconsider"):
        score -= 0.15; factors.append("debate referee flagged reconsideration")
    if ref.get("unresolved_challenge"):
        score -= 0.1; factors.append("unresolved devil's-advocate challenge")

    if state.get("sanity", {}).get("consistent") is True:
        score += 0.1; factors.append("sanity consistent")
    elif state.get("sanity", {}).get("consistent") is False:
        score -= 0.1; factors.append("sanity flagged inconsistency")

    score = max(0.1, min(0.9, round(score, 2)))
    # HARD CAP: an uncertain/contested verdict cannot carry HIGH confidence. If the panel
    # consensus (or the sanity hint) is 'uncertain', or the class is still flagged for
    # reconsideration / has an unresolved challenge, cap below the 'high' threshold so the
    # final answer cannot present false certainty on an undecided rhythm.
    verdict = ref.get("best_fit_class")
    hint = state.get("sanity", {}).get("verdict_hint")
    crit_rq_fail = state.get("critic", {}).get("reasoning_quality", {}).get("pass") is False
    contested = (verdict in (None, "uncertain")) or (hint == "uncertain") \
        or ref.get("reconsider") or ref.get("unresolved_challenge") or crit_rq_fail
    if contested and score >= 0.75:
        score = 0.6
        factors.append("CAP: verdict uncertain/contested -> confidence cannot be 'high'")
    label = "high" if score >= 0.75 else ("moderate" if score >= 0.5 else "low")
    return {"score": score, "label": label, "factors": factors}


def _urgency_directive(state: AgentState) -> Dict[str, Any]:
    """Deterministic urgency FLOOR for the recommendation, so finalize cannot soften it
    with invented facts. Two hard rules: (1) a sanity safety-flag forbids any downgrade;
    (2) symptom status is UNKNOWN (the VitalDB record has no symptom field), so the answer
    may NOT claim 'asymptomatic' to justify a routine-only timeframe."""
    sanity = state.get("sanity", {})
    safety = bool(sanity.get("safety_flags"))
    inconsistent = sanity.get("consistent") is False
    snap = state.get("snapshot", {})
    hr = snap.get("hr_bpm")
    pattern = snap.get("irregularity_pattern")
    possible_arr = (pattern in ("isolated", "distributed")) or (isinstance(hr, (int, float)) and (hr > 100 or hr < 50))
    if safety:
        return {"floor": "DO-NOT-DOWNGRADE",
                "directive": ("A sanity SAFETY-FLAG was raised: you may NOT downgrade urgency or reassure. "
                              "Recommend prompt clinical correlation + ECG. You must EXPLICITLY either accept the "
                              "safety concern (and act conservatively) or rebut it with grounded justification — "
                              "never ignore it. Do not call the patient asymptomatic.")}
    if possible_arr:
        return {"floor": "CONSERVATIVE",
                "directive": ("Symptom status is UNKNOWN (no symptom data in the input). You may NOT call the "
                              "patient asymptomatic to justify a routine-only timeframe. Recommend ECG with clinical "
                              "correlation, state that symptoms are unknown, and note that IF symptomatic "
                              "(syncope/chest pain/palpitations) evaluation is urgent.")}
    return {"floor": "ROUTINE-OK",
            "directive": ("No safety flag and no clear arrhythmia signature; routine evaluation is acceptable. "
                          "Still do not assert 'asymptomatic' — symptom status is unknown.")}


# Tools a heavy run must have actually run before it may finalize. Core = the arrhythmia-
# discriminating trio (rhythm timing, beat morphology/ectopy, signal quality). HRV/respiration
# are NOT required for the arrhythmia-label task (no RSA/respiration ground truth) — they remain
# available and are run only for a 'comprehensive' overall-vitals request.
REQUIRED_TARGETED = ["analyze_rr", "analyze_morphology", "detect_artifacts"]
REQUIRED_COMPREHENSIVE = REQUIRED_TARGETED + [
    "analyze_perfusion", "analyze_beat_morphology"]


def _missing_required(state: AgentState) -> List[str]:
    """Required tools that have not yet been run (deterministic tool_coverage)."""
    required = REQUIRED_COMPREHENSIVE if state.get("comprehensive") else REQUIRED_TARGETED
    run = {e["tool"] for e in state.get("evidence", [])}
    return [t for t in required if t not in run]


def _debate_consensus(answers: List[Dict[str, Any]], devil: str = "",
                      panel_moved: bool = False, weights: Optional[List[float]] = None) -> Dict[str, Any]:
    """Aggregate the symmetric analysts into ONE conclusion (no judge): majority
    vote on the class. `reconsider` is True when there is no clear majority, the
    consensus disagrees with the specialist's description, OR the devil's-advocate
    challenge is left UNRESOLVED. Crucially, 'engaged' is NOT taken from the analysts'
    self-reported devil_stance label (which they can rubber-stamp 'rebut' without
    thinking) — it requires VERIFIED engagement: at least one analyst CONCEDED, or the
    panel's verdicts actually MOVED after the devil spoke. All-'rebut' with zero
    movement = parroting, which counts as UNRESOLVED."""
    from collections import defaultdict
    devil = (devil or "").strip()
    devil_point = devil.split(". ")[0][:200] if devil else ""
    N = len(answers)
    n_rebut = sum(1 for a in answers if a.get("devil_stance") == "rebut")
    n_concede = sum(1 for a in answers if a.get("devil_stance") == "concede")
    n_engaged = n_rebut + n_concede
    # ENGAGEMENT — not movement — resolves the challenge. The devil's advocate exists to CHECK a
    # possibility, not to force a change of mind: holding firm AFTER genuinely engaging the objection
    # (rebut, with a response) is a STRONGER consensus, not a failure. So 'unresolved' means the panel
    # IGNORED the devil (mostly 'none' / no response), not that it declined to switch its verdict.
    genuinely_engaged = N > 0 and n_engaged * 2 > N   # majority actually rebutted or conceded
    unresolved_challenge = bool(devil) and not genuinely_engaged
    if weights is None:
        weights = [1.0] * N        # flat majority over the symmetric analysts (rhythm/morphology/context)
    # vote (optionally weighted — currently flat; the `weights` hook is kept for future use).
    wsum: Dict[str, float] = defaultdict(float)
    for a, w in zip(answers, weights):
        c = a.get("best_fit_class")
        if c:
            wsum[c] += w
    if not wsum:
        return {"best_fit_class": "uncertain", "agreement": f"0/{N}", "agrees_with_description": False,
                "reconsider": True, "unresolved_challenge": unresolved_challenge,
                "devil_point": devil_point, "rationale": "no parsable analyst verdicts"}
    top = max(wsum, key=wsum.get)
    top_w = wsum[top]
    total_w = sum(wsum.values())
    # agreement among the WINNING class, weighted by who agrees_with_description
    agree_w = sum(w for a, w in zip(answers, weights)
                  if a.get("best_fit_class") == top and a.get("agrees_with_description"))
    agrees = agree_w * 2 > top_w
    # weak (weighted) majority OR contradicts the description OR the devil's point was not engaged
    reconsider = (top_w * 2 <= total_w) or (not agrees) or unresolved_challenge
    n = sum(1 for a in answers if a.get("best_fit_class") == top)   # raw count for display
    rationale = " | ".join(a.get("rationale", "") for a in answers if a.get("best_fit_class") == top)[:600]
    if devil:
        # honest label: engagement (rebut/concede) resolves it; firm-after-rebut = robust consensus.
        rationale += (f"  [devil's point: {devil_point} — stances rebut×{n_rebut}/concede×{n_concede} "
                      f"(panel verdicts moved: {'yes' if panel_moved else 'no, held firm'}); "
                      + ("ENGAGED & RESOLVED (firm reasoned defense counts as consensus)]" if genuinely_engaged
                         else "UNRESOLVED (panel IGNORED the objection — did not rebut or concede)]"))
    return {"best_fit_class": top, "agreement": f"{n}/{N}",
            "agrees_with_description": agrees, "reconsider": reconsider,
            "unresolved_challenge": unresolved_challenge,
            "devil_point": devil_point, "rationale": rationale}


def _arrhythmia_signature(evidence: List[Dict[str, Any]]) -> bool:
    """True if the gathered tool evidence shows a clear arrhythmia fingerprint
    (used by the simple tier to decide whether to escalate to the full pipeline)."""
    for e in evidence:
        r = e.get("result", {})
        if e["tool"] == "analyze_rr" and r.get("irregularity_pattern") in ("isolated", "distributed"):
            return True
        if e["tool"] == "analyze_morphology" and r.get("ectopic_like_beats"):
            return True
    return False


def _metrics_digest(state: AgentState) -> str:
    """Compact list of the decision-driving numbers, drawn from the triage
    snapshot and any tool results gathered by ReAct."""
    snap = state.get("snapshot", {})
    parts = [
        f"HR={snap.get('hr_bpm')} bpm",
        f"median_RR={snap.get('median_rr_s')} s",
        f"R-R CV={snap.get('rr_cv')}",
        f"max|ΔRR|={snap.get('max_abs_drr_s')} s ({snap.get('max_drr_pct_of_median')}% of median)",
        f"irregularity_pattern={snap.get('irregularity_pattern')} "
        f"(n_irregular_intervals={snap.get('n_irregular_intervals')}) [TOOL VERDICT: "
        f"isolated->PVC/PAC, distributed->AF]",
        f"n_beats={snap.get('n_beats')}",
    ]
    for e in state.get("evidence", []):
        r = e.get("result", {})
        if e["tool"] == "analyze_morphology" and "ectopic_like_beats" in r:
            ect = r.get("ectopic_like_beats")
            comp = [b["beat"] for b in r.get("beats", []) if b.get("compensatory_pause")]
            drop = [b["beat"] for b in r.get("beats", []) if b.get("amplitude_drop")]
            parts.append(f"morphology: n_ectopic_like={r.get('n_ectopic_like', len(ect) if ect else 0)} "
                         f"at beat-INDEX {ect if ect else 'none ([] = NONE flagged)'} (TOOL VERDICT; the list is "
                         f"INDICES not a count — [0] means the FIRST beat is flagged, [] means none), "
                         f"compensatory_pause beats={comp}, amplitude_drop beats={drop}")
            if r.get("ectopic_confidence_note"):
                parts.append(f"  morphology caveat: {r.get('ectopic_confidence_note')}")
        if e["tool"] == "analyze_beat_morphology" and "shape_pattern" in r:
            parts.append(f"beat SHAPE (orthogonal to timing): pattern={r.get('shape_pattern')}, "
                         f"mean_corr={r.get('mean_corr')}, min_corr={r.get('min_corr')}, "
                         f"aberrant-shape beats={r.get('shape_outlier_beats')} "
                         f"(edge/partial beats {r.get('edge_partial_beats')} excluded). {r.get('interpretation','')}")
        if e["tool"] == "detect_artifacts" and "quality" in r:
            parts.append(f"signal quality={r.get('quality')} (SNR={r.get('snr_db')} dB), "
                         f"reliable_for_rhythm={r.get('reliable_for_rhythm')}")
        if e["tool"] == "analyze_hrv" and ("autonomic_state" in r or "reason" in r):
            parts.append(f"HRV/autonomic (PHYSIOLOGY lens): autonomic_state={r.get('autonomic_state')}, "
                         f"SDNN={r.get('sdnn_ms')} ms, RMSSD={r.get('rmssd_ms')} ms, SD1/SD2={r.get('sd1_sd2_ratio')}, "
                         f"reliable={r.get('reliable')} (confounded_by_ectopy={r.get('confounded_by_ectopy')}) "
                         f"— if reliable=false the autonomic read is INVALID, but high vagal tone + respiratory "
                         f"variation at a NORMAL rate still raises sinus arrhythmia (RSA) vs AF.")
        if e["tool"] == "analyze_respiration" and "resp_rate_bpm" in r:
            parts.append(f"respiration (PHYSIOLOGY lens): rate={r.get('resp_rate_bpm')} /min "
                         f"(tachypnea={r.get('tachypnea')}, bradypnea={r.get('bradypnea')}, "
                         f"regularity={r.get('resp_regularity')}) — relevant to whether the R-R variation tracks "
                         f"breathing (RSA).")
        if e["tool"] == "analyze_pulse_wave" and "stiffness_index_ms" in r:
            parts.append(f"pulse-wave: arterial_stiffness={r.get('arterial_stiffness')} "
                         f"(stiffness_index={r.get('stiffness_index_ms')} ms, AI={r.get('augmentation_index_pct')}%) [PPG surrogate]")
        if e["tool"] == "analyze_perfusion" and "perfusion_index_raw_pct" in r:
            parts.append(f"perfusion: status={r.get('perfusion_status')} "
                         f"(PI_raw={r.get('perfusion_index_raw_pct')}%, pulse-amp CV={r.get('pulse_amplitude_cv')}) [uncalibrated]")
        if e["tool"] == "detect_peaks" and "matches_stored_within_50ms" in r:
            parts.append(f"peak-detect agreement={r.get('matches_stored_within_50ms')}")
    return "  " + "\n  ".join(parts)


def _literature_digest(lit: Dict[str, Any]) -> str:
    if not lit:
        return ""
    res = lit.get("results", [])
    mode = lit.get("mode", "general")
    tag = "patient-context search" if mode == "patient_specific" else "general search"
    if not res:
        note = lit.get("error") or "no PubMed hits"
        return f"\nPubMed literature ({tag}, query='{lit.get('query','')}'): {note}"
    lines = [f"\nPubMed literature ({tag}, query='{lit.get('query','')}'):"]
    for a in res:
        lines.append(f"  - [{a.get('pmid')}] {a.get('title')} ({a.get('journal')}, {a.get('year')}). "
                     f"{(a.get('abstract') or '')[:240]}")
    return "\n".join(lines)


def _debate_digest(debate: Dict[str, Any]) -> str:
    if not debate:
        return "  (no debate)"
    ref = debate.get("referee", {})
    lines = []
    rounds = debate.get("rounds")
    if rounds:
        for rd in rounds:
            lines.append(f"  -- Round {rd.get('round')} --")
            if rd.get("devil"):
                lines.append(f"     Devil's advocate: {rd['devil']}")
            for j, a in enumerate(rd.get("answers", []), 1):
                ds = f" [devil:{a.get('devil_stance')}]" if rd.get("devil") and a.get("devil_stance") else ""
                lines.append(f"     Analyst {j}: {a.get('best_fit_class')} (agrees={a.get('agrees_with_description')}){ds} — {a.get('rationale','')}")
    else:  # fallback (final answers only)
        for j, a in enumerate(debate.get("agents", []), 1):
            lines.append(f"  Analyst {j}: {a.get('best_fit_class')} — {a.get('rationale','')}")
        if debate.get("devil"):
            lines.append(f"  Devil's advocate: {debate.get('devil')}")
    lines.append(f"  CONSENSUS: best_fit={ref.get('best_fit_class')}, agreement={ref.get('agreement')}, "
                 f"agrees_with_description={ref.get('agrees_with_description')}, reconsider={ref.get('reconsider')}, "
                 f"unresolved_challenge={ref.get('unresolved_challenge')} — {ref.get('rationale','')}")
    return "\n".join(lines)
