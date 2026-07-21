"""LangGraph orchestration for the ECG single-window agent.

Brain and heterogeneous critic are served locally (Qwen2.5-72B-AWQ via vLLM;
see llm_openai.make_brain / make_critic). P-wave delineation is UNRELIABLE at
100 Hz and is NOT used anywhere — atrial activity is read ONLY from the
fine-tuned specialist's beat-level observations, and the class is resolved from
the reliable R-R / QRS-morphology / pause-structure tools:

    specialist(ONCE) -> triage ->[clear]-> finalize
                              \\->[investigate]-> react(ECG tools) -> debate(N analysts+devil)
                                                    ^                       |
                                                    +----[critic revisit]---+
                                                                            |
                                                     -> sanity -> finalize

Invariants (same as PPG):
  * specialist called ONCE, returns only free text (the GT label is never shown).
  * deterministic ECG tools verify; the LLM never sees the waveform.
  * the loop's job is to IMPROVE on the specialist's class (the measured Δ).
    A specialist MAT read is KEPT unless a reliable non-rate finding (a sustained
    QRS ventricular-morphology run) refutes it — a reasoning rule, not an anchor.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .ecg_criteria import CANDIDATE_CLASSES, DIAGNOSTIC_CRITERIA
from .ecg_specialist import consult_specialist, SpecialistError
from .ecg_tools import TOOL_FUNCS, analyze_rr
from .llm_openai import make_brain, make_critic
from .metadata import get_patient_meta, meta_summary, pubmed_modifiers
from .pubmed import search_pubmed

# ECG conclusion parser (shared with eval): map free text -> one canonical class.
_PHRASE = [
    ("atrial fibrillation", ["atrial fibrillation", "atrial fbrillation"]),
    ("MAT", ["multifocal atrial", "multifocal ectopic"]),
    ("SVT", ["supraventricular tachycardia"]),
    ("VT", ["ventricular tachycardia"]),
    ("PVC", ["premature ventricular"]),
    ("PAC", ["premature atrial"]),
    ("AVB", ["atrioventricular block", "av block", "a-v block", "heart block"]),
    ("SND", ["sinoatrial node", "sinus node", "sick sinus", "sinus pause", "sinus arrest", "bradycard"]),
]
_ABBR = [("SVT", r"\bsvt\b"), ("VT", r"\bvt\b"), ("PVC", r"\bpvcs?\b"), ("PAC", r"\bpacs?\b"),
         ("AVB", r"\bavb\b"), ("MAT", r"\bmat\b"), ("SND", r"\bsnd\b"),
         ("atrial fibrillation", r"\baf\b|\bafib\b")]
_NORMAL = ["normal sinus", "normal rhythm", "no arrhythm", "no anomal", "sinus rhythm",
           "unremarkable", "regular sinus", "no significant"]
_NEG = ["does not meet criteria", "do not meet criteria", "no criteria for", "no evidence of arrhythm",
        "no significant arrhythm"]


def _observations(desc: str) -> str:
    """The specialist's beat-level PERCEPTION — the description up to (but not
    including) its own diagnostic conclusion clause. This is the part that carries
    per-beat morphology (which beat, QRS width vs sinus, preceding P, pause type)
    that the aggregate tools do not localise; the conclusion after it is the
    (unreliable) hypothesis, handled separately as spec_class."""
    if not desc:
        return ""
    low = desc.lower()
    marks = [low.find(m) for m in ("consistent with", "this is consistent",
                                   "this pattern is consistent", "suggestive of", "indicative of")]
    cut = min([i for i in marks if i != -1], default=len(desc))
    return desc[:cut].strip() or desc


def parse_class(text: str) -> str:
    from .spec_parser import parse_ecg
    return parse_ecg(text or "")


TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "detect_rpeaks",
        "description": "Re-detect QRS R-peaks in the raw ECG (NeuroKit2); returns count, indices, mean HR.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {"name": "analyze_rr",
        "description": "Rhythm metrics from R-R intervals: HR, R-R CV, irregularity_pattern (isolated=single deviation / distributed=AF-or-MAT / indeterminate=regular), dominant_deviation (premature=early ectopic vs pause=dropped/sinus-pause), and fast_regular_run_beats (a sustained regular tachycardic run -> SVT/VT burst).",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {"name": "analyze_qrs_morphology",
        "description": "VENTRICULAR-ectopy detector via QRS MORPHOLOGY outliers (beats whose shape differs from the sinus template) — the 100 Hz-robust signal for PVC/VT. Returns n_ventricular_morphology_beats and ventricular_ectopy. (Width fields median_qrs_ms/qrs_wide/n_wide_complex_beats are also returned but are UNRELIABLE at 100 Hz — do not base the call on width.)",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {"name": "analyze_av_conduction",
        "description": "BRADYARRHYTHMIA / PAUSE structure from the R-R rhythm (P-FREE): bradycardia, long_pause, pause_is_multiple (pause ~integer multiple of the cycle = a dropped beat), max_rr_ratio. THE discriminator for AVB (pause_is_multiple) vs SND (bradycardia/sinus pause not a clean multiple). Call on bradycardia or an isolated pause.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {"name": "analyze_atrial_activity",
        "description": "AF-vs-MAT DISCRIMINATOR: p_present_ratio = fraction of beats with an organized P wave detected before the QRS — the ONE reliable atrial signal at 100 Hz (P morphology is NOT resolvable and is NOT used). HIGH (~>=0.8) = organized P before most beats -> MAT; LOW (~<=0.6) = no organized atrial activity -> AF. Rate is NOT a reliable AF/MAT split; use THIS. Call whenever AF or MAT is on the table.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {"name": "localize_abnormal_segment",
        "description": "GROUNDING: locate the contiguous abnormal SEGMENT as a sample-index span [start,end] (class-agnostic). distributed irregularity -> whole window; isolated ectopy/pause/fast run -> local; span=null if normal throughout. Call to answer WHERE the abnormality is.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
    {"type": "function", "function": {"name": "detect_artifacts",
        "description": "ECG signal quality: flatline fraction, baseline wander, SNR proxy, reliable_for_rhythm verdict. Use to check if an anomaly could be artifact.",
        "parameters": {"type": "object", "properties": {"window": {"type": "string"}}, "required": ["window"]}}},
]

_CORE_TOOLS = ["analyze_rr", "analyze_qrs_morphology", "analyze_av_conduction"]


def _safe_json(text: str) -> Optional[dict]:
    if not text:
        return None
    s = text.strip()
    if "```" in s:
        s = s.split("```")[1].lstrip("json").strip() if s.count("```") >= 2 else s
    i, j = s.find("{"), s.rfind("}")
    if i == -1 or j == -1:
        return None
    try:
        return json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return None


def _brief(result: dict) -> str:
    if not isinstance(result, dict):
        return str(result)[:120]
    keys = ("hr_bpm", "rr_cv", "irregularity_pattern", "dominant_deviation", "fast_regular_run_beats",
            "ventricular_ectopy", "n_ventricular_morphology_beats", "bradycardia", "long_pause",
            "pause_is_multiple", "reliable_for_rhythm", "error")
    return ", ".join(f"{k}={result[k]}" for k in keys if k in result) or str(result)[:120]


def _evidence_digest(evidence: List[dict]) -> str:
    lines = []
    for e in evidence:
        lines.append(f"- {e['tool']}: {json.dumps(e['result'], ensure_ascii=False)}")
    return "\n".join(lines) if lines else "(no tools run yet)"


class ECGAgentState(TypedDict, total=False):
    window: str
    question: str
    trace: List[str]
    specialist: Dict[str, Any]
    specialist_class: str
    patient_meta: Dict[str, Any]
    literature: Dict[str, Any]
    snapshot: Dict[str, Any]
    triggers: List[str]
    route: str
    evidence: List[Dict[str, Any]]
    react_summary: str
    revisit_hint: str
    revisits: int
    debate: Dict[str, Any]
    debated: bool
    critic: Dict[str, Any]
    sanity: Dict[str, Any]
    final: Dict[str, Any]
    final_class: str
    final_answer: str
    changed: bool


class ECGGraph:
    def __init__(self, brain=None, critic=None, max_react_steps: int = 6,
                 debate_agents: int = 3, debate_rounds: int = 2, max_revisits: int = 1,
                 use_debate: bool = True, verbose: bool = True, log_callback=None):
        self.brain = brain or make_brain()
        self.critic_llm = critic or make_critic()
        self.max_react_steps = max_react_steps
        self.debate_agents = debate_agents
        self.debate_rounds = debate_rounds
        self.max_revisits = max_revisits
        self.use_debate = use_debate
        self.verbose = verbose
        self.log_callback = log_callback
        self.app = self._build()

    def _log(self, state, msg):
        state.setdefault("trace", []).append(msg)
        if self.verbose:
            print(msg, flush=True)
        if self.log_callback:
            self.log_callback(msg)

    # -- specialist (once) --------------------------------------------------- #
    def specialist_node(self, state):
        try:
            spec = consult_specialist(state["window"])
        except SpecialistError as e:
            spec = {"description": None, "error": str(e)}
        desc = spec.get("description") or ""
        spec_class = parse_class(desc)   # the specialist's diagnostic HYPOTHESIS (also used to measure the Δ)
        # Separate the specialist's two contributions:
        #  * observations = beat-level morphology the tools don't localise (EVIDENCE)
        #  * spec_class   = its diagnostic HYPOTHESIS (a prior to verify — confirm or override)
        # Both are used. The hypothesis just must not WIN by default when the evidence refutes it.
        spec["observations"] = _observations(desc)
        meta = {}   # window tier: metadata NOT used here — reserved for patient tier
        self._log(state, f"specialist: hypothesis={spec_class} | obs='{spec['observations'][:80]}...'")
        self._log(state, f"patient: {meta_summary(meta)[:140]}")
        return {"specialist": spec, "specialist_class": spec_class, "patient_meta": meta}

    # -- triage -------------------------------------------------------------- #
    def triage_node(self, state):
        spec = state["specialist"]
        snap = analyze_rr(state["window"])
        prompt = f"""You triage an ECG window before deep verification.

Specialist beat-level observations (perception): "{spec.get('observations')}"
Specialist HYPOTHESIS (a prior to verify, may be wrong): {state.get('specialist_class')}
Quick R-R snapshot (independent): HR={snap.get('hr_bpm')} bpm, R-R CV={snap.get('rr_cv')}, pattern={snap.get('irregularity_pattern')}, tachy={snap.get('tachycardia')}, brady={snap.get('bradycardia')}
Patient: {meta_summary(state.get('patient_meta', {}))[:220]}

Decide if verification is warranted. Triggers: contradiction (observations disagree with the snapshot),
anomaly (observations/snapshot/hypothesis suggest an arrhythmia), quality (could be artifact). Use "clear"
ONLY when genuinely normal AND snapshot agrees (low CV, normal rate, no anomaly). If patient risk is
moderate/high, lower the threshold and prefer "investigate".

Reply ONLY JSON: {{"triggers":["..."],"route":"clear|investigate","reason":"one line"}}"""
        data = _safe_json(self.brain.chat([{"role": "user", "content": prompt}], temperature=0.1).get("content", "")) or {}
        route = data.get("route") or ("investigate" if data.get("triggers") not in (None, [], ["none"]) else "clear")
        if data.get("triggers") == ["none"]:
            route = "clear"
        self._log(state, f"triage: route={route} triggers={data.get('triggers')} ({data.get('reason','')})")
        return {"snapshot": snap, "triggers": data.get("triggers") or [], "route": route, "evidence": []}

    # -- ReAct with ECG tools ------------------------------------------------ #
    def react_node(self, state):
        spec = state["specialist"]
        win = state["window"]
        # MAT is a multifocal atrial TACHYCARDIA that the R-peak rate/pause tools cannot measure: they
        # under-count fast/multifocal beats and manufacture FALSE bradycardia/pauses that wrongly demote MAT
        # to SND/AVB. When the specialist reads MAT, do NOT even offer analyze_rr / analyze_av_conduction —
        # verify only QRS morphology (narrow = supraventricular, consistent with MAT) and signal quality.
        rpeak_unreliable = _canon(state.get("specialist_class")) == "MAT"
        if rpeak_unreliable:
            tools = [t for t in TOOL_SCHEMAS
                     if t["function"]["name"] not in ("analyze_rr", "analyze_av_conduction")]
            must = ("The specialist reads MAT (a multifocal atrial TACHYCARDIA). The R-peak rate/pause tools "
                    "(analyze_rr, analyze_av_conduction) are UNRELIABLE for fast/multifocal rhythms — they "
                    "under-count beats and fabricate false bradycardia/pauses — so they are NOT available here. "
                    "Do NOT infer bradycardia, pauses, or a slow rate. You MUST run analyze_atrial_activity: it "
                    "DECIDES AF vs MAT by p_present_ratio — HIGH (~>=0.8) organized P before most beats -> MAT; "
                    "LOW (~<=0.6) no organized P -> the specialist's MAT is WRONG, it is ATRIAL FIBRILLATION. "
                    "Also run analyze_qrs_morphology (a sustained ventricular run -> VT) and detect_artifacts. "
                    "Do NOT split AF vs MAT on rate; do NOT reclassify to SND/AVB.")
        else:
            tools = TOOL_SCHEMAS
            must = ("You MUST gather the core trio at least once: analyze_rr (rate + regularity), "
                    "analyze_qrs_morphology (ventricular morphology), and analyze_av_conduction (pause structure "
                    "/ dropped beats — the SND-vs-AVB decider). Add detect_artifacts to rule out artifact. For AF "
                    "vs MAT you MUST run analyze_atrial_activity (p_present_ratio): HIGH (~>=0.8) organized P -> "
                    "MAT; LOW (~<=0.6) no organized P -> AF. Decide AF vs MAT by THIS, not by rate. HEED the "
                    "R-PEAK RELIABILITY GUARD.")
        sys = f"""You verify an ECG reading using deterministic tools. You CANNOT see the waveform —
rely on the specialist's beat-level observations + tool outputs. Target window id: "{win}"; always pass it.

Specialist beat-level OBSERVATIONS (perception — the specialist localises per-beat morphology the
aggregate tools do NOT: which beat, QRS width vs sinus, preceding P, pause type; treat as claims to CHECK):
  "{spec.get('observations')}"
Specialist HYPOTHESIS (a prior to verify — CONFIRM or OVERRIDE with evidence; do NOT assume correct): {state.get('specialist_class')}
Patient: {meta_summary(state.get('patient_meta', {}))[:220]}
Triggers: {state.get('triggers')}.

{must}
Cross-check the specialist's per-beat observations against the available tools, interpret in the patient
context, then STOP and reply with a short summary: which observations are corroborated, is the hypothesis
SUPPORTED or REFUTED, and which class the combined evidence supports (with key values).

{DIAGNOSTIC_CRITERIA}"""
        if state.get("revisit_hint"):
            sys += f"\n\nThis is a REVISIT. {state['revisit_hint']}\nAlready gathered:\n{_evidence_digest(state.get('evidence', []))}"

        messages = [{"role": "system", "content": sys},
                    {"role": "user", "content": state.get("question", "Assess this ECG for arrhythmia.")}]
        evidence: List[dict] = list(state.get("evidence", []))
        for _ in range(self.max_react_steps):
            msg = self.brain.chat(messages, tools=tools, temperature=0.2)
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                summary = msg.get("content", "").strip()
                self._log(state, f"react: done ({len(evidence)} tool calls). {summary[:200]}")
                return {"evidence": evidence, "react_summary": summary, "revisit_hint": ""}
            for tc in calls:
                fn = tc["function"]; name = fn["name"]; args = fn.get("arguments") or {}
                if isinstance(args, str):
                    args = _safe_json(args) or {}
                args.setdefault("window", win)
                result = TOOL_FUNCS[name](window=args["window"]) if name in TOOL_FUNCS else {"error": f"unknown tool {name}"}
                evidence.append({"tool": name, "args": args, "result": result})
                self._log(state, f"  ReAct → {name}: {_brief(result)}")
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result, ensure_ascii=False)})
        msg = self.brain.chat(messages + [{"role": "user", "content": "Summarise the ECG evidence now (no more tools)."}], temperature=0.2)
        return {"evidence": evidence, "react_summary": msg.get("content", "").strip(), "revisit_hint": ""}

    # -- debate: N analysts + devil over ECG classes ------------------------- #
    def debate_node(self, state):
        if not self.use_debate:
            return {"debate": {}, "debated": True}
        spec = state["specialist"]
        ev = _evidence_digest(state.get("evidence", []))
        ctx = (f"Specialist beat-level observations (perception to weigh):\n  \"{spec.get('observations')}\"\n"
               f"Specialist hypothesis (a prior to test, may be wrong): {state.get('specialist_class')}\n"
               f"Patient: {meta_summary(state.get('patient_meta', {}))[:200]}\n"
               f"Deterministic ECG evidence:\n{ev}\n"
               f"Candidate classes — your best_fit_class MUST be EXACTLY one of these (no other labels): "
               f"{', '.join(CANDIDATE_CLASSES)}.\n")
        LENSES = [
            "Weigh the RHYTHM metrics first (hr_bpm, rr_cv, irregularity_pattern, dominant_deviation, fast_regular_run_beats). A sustained regular fast run EXCLUDES AF (AF is irregularly irregular).",
            "Weigh the ATRIAL activity for AF vs MAT (analyze_atrial_activity.p_present_ratio: high~>=0.8 organized P -> MAT; low~<=0.6 -> AF; NOT rate) and the PAUSE structure for brady (analyze_av_conduction: pause_is_multiple -> AVB; bradycardia/long_pause not-a-multiple -> SND). NOTE rate/pause are R-peak-derived and can be false on fast/multifocal rhythms.",
            "Weigh QRS MORPHOLOGY (analyze_qrs_morphology: ventricular_ectopy / n_ventricular_morphology_beats>=1 -> PVC, >=3 -> VT) and signal quality (reliable_for_rhythm). Width fields are unreliable at 100 Hz.",
        ]

        def sys_for(i):
            return (f"You are ECG Analyst {i+1} on a panel. YOUR LENS: {LENSES[i % len(LENSES)]}\n"
                    "Start from your lens but reach a single class verdict using ALL evidence and the criteria.\n\n"
                    + DIAGNOSTIC_CRITERIA + "\n\n"
                    "Cite ONLY values/flags in the evidence. Reply ONLY JSON: "
                    '{"best_fit_class":"one of the candidate classes","agrees_with_description":true|false,'
                    '"rationale":"1-2 sentences citing key numbers","devil_response":"NAME and rebut/concede any devil objection, else none"}')

        def ask(system, user, temp):
            return self.brain.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=temp).get("content", "")

        devil_sys = ("You are the DEVIL'S ADVOCATE on an ECG panel. You give NO verdict. Attack the MOST WEAKLY "
                     "GROUNDED verdict on the panel (NOT simply the majority): name the strongest evidence against "
                     "it and the most plausible alternative, citing SPECIFIC TOOL VALUES from the evidence. HARD "
                     "RULES: (1) you may NOT cite the specialist's hypothesis as evidence — it is an UNVERIFIED "
                     "PRIOR, not a measurement; (2) you may NOT invent or mis-state a value (e.g. do NOT call a low "
                     "rr_cv 'high variability', do NOT claim a pause the tools did not report). If the panel's "
                     "verdict is well grounded in the tool numbers, say so and raise only a genuine caveat.\n\n"
                     + DIAGNOSTIC_CRITERIA + "\n\n2-3 sharp sentences, cite tool numbers ONLY.")

        N = self.debate_agents
        LENS_TAG = ["rhythm", "pause/atrial", "qrs/quality"]
        answers = [_safe_json(ask(sys_for(i), ctx + "\nGive your initial INDEPENDENT verdict (ignore other analysts).", 0.4)) or {} for i in range(N)]
        for i, a in enumerate(answers):
            self._log(state, f"  Analyst {i+1} [{LENS_TAG[i % 3]}]: {a.get('best_fit_class')} — {(a.get('rationale') or '')[:120]}")
        # The INDEPENDENT round-1 verdicts are the least-biased signal (wisdom of crowds). Preserve them so the
        # deliberation cannot silently ERASE a well-grounded independent read via sycophantic convergence.
        votes_r1 = [a.get("best_fit_class") for a in answers if a.get("best_fit_class")]
        devil = ""
        for r in range(1, self.debate_rounds):
            classes = [a.get("best_fit_class") for a in answers if a.get("best_fit_class")]
            if classes and len(set(classes)) == 1 and r > 1:
                break
            peer = "\n".join(f"  Analyst {j+1}: {a.get('best_fit_class')} — {a.get('rationale','')}" for j, a in enumerate(answers))
            devil = ask(devil_sys, ctx + f"\nAnalysts say:\n{peer}\n\nAttack the most weakly-grounded verdict.", 0.4).strip()
            self._log(state, f"  Devil: {devil[:180]}")
            answers = [_safe_json(ask(sys_for(i), ctx + f"\nPeers:\n{peer}\n\nDEVIL attacks:\n{devil}\n\nReconsider. CHANGE your "
                       "verdict ONLY IF the devil points to a SPECIFIC TOOL VALUE you misread or a criterion you misapplied. "
                       "Peer agreement, the majority, and the specialist's hypothesis are NOT evidence and are NOT reasons to "
                       "change. If your verdict is grounded in the tool numbers, HOLD it and rebut with those numbers.", 0.2)) or {}
                       for i in range(N)]
            self._log(state, f"  round {r}:")
            for i, a in enumerate(answers):
                self._log(state, f"    Analyst {i+1} [{LENS_TAG[i % 3]}]: {a.get('best_fit_class')} — {(a.get('rationale') or '')[:120]}")

        votes_r2 = [a.get("best_fit_class") for a in answers if a.get("best_fit_class")]
        # POOL independent round-1 + post-deliberation round-2 votes. A verdict the panel reached INDEPENDENTLY
        # still counts even if the devil later herded some analysts off it; a genuine unanimous round-2 correction
        # still outweighs a split round-1. Ties break toward the round-1 (independent) majority.
        pooled = votes_r1 + votes_r2
        consensus = max(set(pooled), key=lambda c: (pooled.count(c), votes_r1.count(c))) if pooled else "uncertain"
        agreement = votes_r2.count(consensus) / len(votes_r2) if votes_r2 else 0.0
        self._log(state, f"debate: consensus={consensus} agreement={agreement:.2f} (r1={votes_r1} r2={votes_r2})")
        return {"debate": {"answers": answers, "devil": devil, "consensus": consensus, "agreement": agreement,
                           "votes_r1": votes_r1, "votes_r2": votes_r2}, "debated": True}

    # -- critic (heterogeneous: DeepSeek/GPT-4o) ----------------------------- #
    def critic_node(self, state):
        spec = state["specialist"]
        ev = _evidence_digest(state.get("evidence", []))
        deb = state.get("debate", {})
        ran = {e["tool"] for e in state.get("evidence", [])}
        # For a specialist MAT read the R-peak rate/pause tools are deliberately withheld (unreliable for
        # multifocal tachycardia) — do NOT flag them as "missing" (that would force a pointless revisit).
        # For any AF/MAT read the atrial-activity discriminator (p_present_ratio) is the decisive tool.
        _sc = _canon(state.get("specialist_class"))
        if _sc == "MAT":
            core = ["analyze_qrs_morphology", "analyze_atrial_activity"]
        elif _sc == "atrial fibrillation":
            core = _CORE_TOOLS + ["analyze_atrial_activity"]
        else:
            core = _CORE_TOOLS
        missing = [t for t in core if t not in ran]
        prompt = f"""You are a MULTI-DIMENSIONAL CRITIC for an ECG assessment. Reply ONLY JSON.

Specialist: "{spec.get('description')}"
Evidence:
{ev}
Panel consensus: {deb.get('consensus')} (agreement {deb.get('agreement')})

Criteria (the ONLY rulebook — judge grounding against these):
{DIAGNOSTIC_CRITERIA}

Assess:
1. reasoning_quality: is the metrics->class logic sound and grounded in the criteria (no invented thresholds;
   tool flags like ventricular_ectopy / irregularity_pattern / av_conduction respected; AF vs MAT decided by
   analyze_atrial_activity.p_present_ratio (high->MAT, low->AF), NOT by rate or the specialist's read alone;
   SND vs AVB by pause structure)?
2. ddx_completeness: were the live differentials weighed (esp. AF vs MAT, VT vs SVT)?
Reply ONLY JSON: {{"reasoning_quality":{{"pass":true|false,"issues":["..."]}},"ddx_completeness":{{"pass":true|false,"missed":["..."]}},"note":"one line"}}"""
        data = _safe_json(self.critic_llm.chat([{"role": "user", "content": prompt}], temperature=0.1).get("content", "")) or {}
        rq_fail = data.get("reasoning_quality", {}).get("pass") is False
        budget = state.get("revisits", 0) < self.max_revisits
        if missing and budget:
            decision, hint = "revisit", f"The critic notes MISSING core tools: {missing}. Run them (analyze_av_conduction is decisive for SND vs AVB; rate + specialist for AF vs MAT)."
        elif rq_fail and budget:
            decision, hint = "revisit", f"The critic flagged a reasoning gap: {data.get('reasoning_quality', {}).get('issues')}. Gather a discriminating observation (analyze_av_conduction / analyze_qrs_morphology) and re-settle the class."
        else:
            decision, hint = "finalize", ""
        data["decision"] = decision
        self._log(state, f"critic: reasoning={data.get('reasoning_quality',{}).get('pass')} ddx={data.get('ddx_completeness',{}).get('pass')} missing={missing} -> {decision}")
        out = {"critic": data}
        if decision == "revisit":
            out["revisits"] = state.get("revisits", 0) + 1
            out["revisit_hint"] = hint
        return out

    # -- sanity -------------------------------------------------------------- #
    def sanity_node(self, state):
        spec = state["specialist"]
        ev = _evidence_digest(state.get("evidence", []))
        deb = state.get("debate", {})
        sys = ("You are a SAFETY sanity-checker for an ECG assistant. Be skeptical: it is worse to dismiss a real "
               "arrhythmia than to over-refer. Check numeric consistency, no invented thresholds, and that the "
               "conclusion is not contradicted by tool booleans.\n\n" + DIAGNOSTIC_CRITERIA)
        user = f"""Window {state['window']}.
Specialist observations: "{spec.get('observations')}"
Specialist hypothesis (may be wrong): {state.get('specialist_class')}
Evidence:
{ev}
Panel consensus: {deb.get('consensus')}
Reply ONLY JSON: {{"consistent":true|false,"issues":["..."],"verdict_hint":"a candidate class from the taxonomy","must_address":["..."]}}"""
        data = _safe_json(self.critic_llm.chat([{"role": "system", "content": sys}, {"role": "user", "content": user}], temperature=0.1).get("content", "")) or {}
        self._log(state, f"sanity: consistent={data.get('consistent')} hint={data.get('verdict_hint')}")
        return {"sanity": data}

    # -- finalize ------------------------------------------------------------ #
    def finalize_node(self, state):
        spec = state["specialist"]
        ev = _evidence_digest(state.get("evidence", [])) if state.get("evidence") else "(triaged clear; snapshot only)"
        deb = state.get("debate", {})
        sanity = state.get("sanity", {})
        spec_class = state.get("specialist_class")
        meta = state.get("patient_meta", {})
        # Candidates = the specialist HYPOTHESIS + the verified verdicts (consensus, sanity).
        # The hypothesis is a legitimate candidate, but the TIE-BREAK/DEFAULT is the verified
        # consensus — so the hypothesis stands only when the evidence supports it, and it can
        # no longer WIN BY DEFAULT after being refuted (the earlier anchoring bug).
        allowed = []
        for c in (deb.get("consensus"), sanity.get("verdict_hint"), spec_class):
            if c and c not in allowed:
                allowed.append(c)
        allowed = allowed or ["uncertain"]
        prompt = f"""Write the final ECG assessment.

Specialist beat-level observations (perception; evidence): "{spec.get('observations')}"
Specialist HYPOTHESIS (a prior — keep it ONLY if the evidence supports it, else override): {spec_class}

Deterministic tool evidence (independent):
{ev}
VERIFIED verdict — analyst panel consensus: {deb.get('consensus')} (agreement {deb.get('agreement')}); sanity: {sanity.get('verdict_hint')}
Criteria:
{DIAGNOSTIC_CRITERIA}

Your BOTTOM-LINE class MUST be one of: {allowed}. Choose the class the EVIDENCE + panel best support.
The specialist's hypothesis is a prior, NOT a default — if the panel/evidence refutes it, OVERRIDE it and
say why. P-wave MORPHOLOGY is NOT resolvable at 100 Hz, but P PRESENCE rate is — AF vs MAT is decided by
analyze_atrial_activity.p_present_ratio: HIGH (~>=0.8, organized P before most beats) -> MAT; LOW (~<=0.6, no
organized P) -> ATRIAL FIBRILLATION. This overrides BOTH the specialist's read and the rate: a specialist MAT
with LOW p_present_ratio is AF; a specialist AF with HIGH p_present_ratio is MAT. Do NOT split AF vs MAT on
rate. Overturn to VT only on a sustained QRS ventricular-morphology run. SND vs AVB by pause STRUCTURE (analyze_av_conduction: pauses near an integer multiple of the
cycle / dropped conducted beats -> AVB;  gradual or variable sinus slowing -> SND). SPECIALIST-SND EXCEPTION: analyze_av_conduction pause detection (R-R>1.8x) MISSES the short/incomplete sinus pauses the specialist reads from waveform morphology; when the SPECIALIST observations describe a sinus pause / dropped beat / sinus arrest OR diagnose SND, TRUST it and output SND even if long_pause=false — do NOT override a specialist SND to normal/sinus-bradycardia merely because the R-R tool found no long pause (still override SND -> AF/MAT only when p_present_ratio is low or RR is AF-irregular). For AF vs isolated ectopy
cite irregularity_pattern; for wide-vs-narrow cite analyze_qrs_morphology.

Reply ONLY JSON: {{"final_class":"one of the allowed classes","confidence":"low|medium|high","rationale":"2-4 sentences citing key ECG numbers and, if overridden, WHY the specialist hypothesis was wrong"}}"""
        data = _safe_json(self.brain.chat([{"role": "user", "content": prompt}], temperature=0.2).get("content", "")) or {}
        # default/tie-break = verified consensus (NOT the specialist hypothesis)
        final_class = _canon(data.get("final_class") or deb.get("consensus") or sanity.get("verdict_hint") or spec_class or "uncertain")
        allowed_canon = {_canon(a) for a in allowed}
        if final_class not in allowed_canon:
            final_class = _canon(deb.get("consensus") or sanity.get("verdict_hint") or spec_class or "uncertain")
        self._log(state, f"finalize: final_class={final_class} (specialist was {state.get('specialist_class')})")
        return {"final": data, "final_class": final_class,
                "final_answer": data.get("rationale", ""), "changed": final_class != state.get("specialist_class")}

    # ----------------------------------------------------------------------- #
    def _build(self):
        g = StateGraph(ECGAgentState)
        g.add_node("specialist", self.specialist_node)
        g.add_node("triage", self.triage_node)
        g.add_node("react", self.react_node)
        g.add_node("debate", self.debate_node)
        g.add_node("critic", self.critic_node)
        g.add_node("sanity", self.sanity_node)
        g.add_node("finalize", self.finalize_node)
        g.add_edge(START, "specialist")
        g.add_edge("specialist", "triage")
        g.add_conditional_edges("triage", lambda s: s.get("route", "investigate"),
                                {"clear": "finalize", "investigate": "react"})
        g.add_edge("react", "debate")
        g.add_edge("debate", "critic")
        g.add_conditional_edges("critic", lambda s: s.get("critic", {}).get("decision", "finalize"),
                                {"revisit": "react", "finalize": "sanity"})
        g.add_edge("sanity", "finalize")
        g.add_edge("finalize", END)
        return g.compile()

    def run(self, window: str, question: str = "Assess this ECG window for arrhythmia.") -> dict:
        state = {"window": window, "question": question, "trace": []}
        out = self.app.invoke(state)
        return out


_CANON_MAP = {
    "normal": "normal", "normal sinus": "normal", "sinus": "normal", "sinus rhythm": "normal",
    "af": "atrial fibrillation", "afib": "atrial fibrillation", "atrial fibrillation": "atrial fibrillation",
    "mat": "MAT", "multifocal atrial tachycardia": "MAT", "multifocal atrial": "MAT",
    "svt": "SVT", "supraventricular tachycardia": "SVT",
    "vt": "VT", "ventricular tachycardia": "VT",
    "pvc": "PVC", "premature ventricular contraction": "PVC",
    "pac": "PAC", "premature atrial contraction": "PAC",
    "wandering atrial pacemaker": "PAC", "wap": "PAC",  # atrial ectopy, non-tachy → nearest in-taxonomy
    "avb": "AVB", "av block": "AVB", "atrioventricular block": "AVB",
    "snd": "SND", "sinus node dysfunction": "SND", "sick sinus": "SND",
    "uncertain": "uncertain",
}


def _canon(cls: str) -> str:
    c = (cls or "").strip().lower()
    if c in _CANON_MAP:
        return _CANON_MAP[c]
    return parse_class(c)
