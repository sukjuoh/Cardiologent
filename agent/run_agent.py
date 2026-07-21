"""Cardiologent -- unified sequential entry point.

One window (or one patient) flows through the whole pipeline in memory, no
intermediate files. Covers all four cases via two switches:

    --level window  --setting both   ECG agent + PPG agent -> fusion (9-class)
    --level window  --setting ppg     PPG agent only -> fusion (7-class, merged)
    --level patient --setting both    per-window (both) -> patient aggregation
    --level patient --setting ppg     per-window (ppg)  -> patient aggregation

Usage:
    python run_agent.py --level window  --setting both --window 1276_w0051
    python run_agent.py --level patient --setting both --patient 1276

Environment:
    PPG_RAW_DIR        directory of {window_id}.npz signals
    PPG_AGENT_MODEL    LLM model name (served via the endpoint below)
    AGENT_ENDPOINT     OpenAI-compatible chat endpoint (default: local vLLM)

The per-modality agents (ECGGraph, PPGGraph), the window fusion (run_window),
and the patient aggregation (run_patient) are used unchanged; this file only
wires their outputs together and adapts the per-window agent state into the
dict shape the fusion/aggregation expect.
"""
from __future__ import annotations

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ENDPOINT = os.environ.get("AGENT_ENDPOINT", "http://localhost:8004/v1/chat/completions")
MODEL = os.environ.get("PPG_AGENT_MODEL", "Qwen/Qwen2.5-72B-Instruct-AWQ")

PPG_QUESTION = "Fully evaluate this PPG window: diagnose the rhythm with supporting evidence."


# ---------------------------------------------------------------------------
# per-window agents -> fusion-input dicts
# (adapters copied verbatim from the batch runners; agent logic is untouched)
# ---------------------------------------------------------------------------
def ecg_pred(window: str, gt_normal: bool = False) -> dict:
    """Run the ECG window agent and shape its state for the fusion stage."""
    from ecg_agent.ecg_graph import ECGGraph
    from ecg_agent import ecg_tools as ET
    state = _ECG_GRAPH.run(window) if _ECG_GRAPH else ECGGraph(verbose=False).run(window)
    deb = state.get("debate", {}) or {}
    analysts = deb.get("answers", []) or []
    drat = " | ".join("%s: %s" % (a.get("best_fit_class"), (a.get("rationale") or ""))
                      for a in analysts if a.get("best_fit_class"))
    if deb.get("devil"):
        drat += " || DEVIL: " + str(deb.get("devil"))
    out = {
        "window_id": window,
        "pred_class": state.get("final_class") or "uncertain",
        "evidence": state.get("react_summary") or "",
        "final_answer": state.get("final_answer") or "",
        "debate_rationale": "consensus=%s (agreement %s); %s"
                            % (deb.get("consensus"), deb.get("agreement"), drat),
    }
    if not gt_normal:
        try:
            out["pred_span"] = ET.localize_abnormal_segment(window=window).get("span")
        except Exception:
            out["pred_span"] = None
    return out


def ppg_pred(window: str, gt_normal: bool = False) -> dict:
    """Run the PPG window agent and shape its state for the fusion stage."""
    from ppg_agent import tools as PT
    state = _PPG_GRAPH.run(PPG_QUESTION, window)
    deb = state.get("debate", {}) or {}
    ref = deb.get("referee", {}) or {}
    cls = ref.get("best_fit_class") or state.get("sanity", {}).get("verdict_hint") or "uncertain"
    out = {
        "window_id": window,
        "pred_class": cls,
        "evidence": state.get("react_summary") or "",
        "final_answer": state.get("final_answer") or "",
        "debate_rationale": ref.get("rationale") or "",
    }
    if not gt_normal:
        try:
            out["pred_span"] = PT.localize_abnormal_segment(window=window).get("span")
        except Exception:
            out["pred_span"] = None
    return out


# ---------------------------------------------------------------------------
# window level: per-modality agents -> fusion
# ---------------------------------------------------------------------------
def diagnose_window(window: str, setting: str) -> dict:
    """Return the fused window result (class + T1/T2/T3 + span)."""
    from fuse_agent import run_window
    PPG = {window: ppg_pred(window)}
    ECG = {window: ecg_pred(window)} if setting == "both" else {}
    return run_window(window, setting, ECG, PPG, ENDPOINT, MODEL)


# ---------------------------------------------------------------------------
# patient level: per-window diagnoses -> aggregation
# ---------------------------------------------------------------------------
def diagnose_patient(caseid: str, wins: list, setting: str, meta: dict) -> dict:
    """Diagnose every window, then aggregate to a patient-level assessment."""
    from patient_agent import run_patient
    PPG = {w: ppg_pred(w) for w in wins}
    ECG = {w: ecg_pred(w) for w in wins} if setting == "both" else {}
    return run_patient(caseid, wins, ECG, PPG, meta, ENDPOINT, MODEL)


# lazily-built shared graph instances (avoid re-loading per window)
_ECG_GRAPH = None
_PPG_GRAPH = None


def _build_graphs(setting: str):
    global _ECG_GRAPH, _PPG_GRAPH
    from ppg_agent.graph import PPGGraph
    from ppg_agent.llm_openai import OpenAIClient
    _PPG_GRAPH = PPGGraph(client=OpenAIClient(model=MODEL))
    if setting == "both":
        from ecg_agent.ecg_graph import ECGGraph
        _ECG_GRAPH = ECGGraph(verbose=False)


def _patient_windows(caseid: str) -> list:
    """Windows for a patient: from --windows file, else all npz for the caseid."""
    raw = os.environ.get("PPG_RAW_DIR", "")
    import glob
    wins = sorted(os.path.basename(p)[:-4]
                  for p in glob.glob(os.path.join(raw, f"{caseid}_w*.npz")))
    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["window", "patient"], required=True)
    ap.add_argument("--setting", choices=["both", "ppg"], required=True)
    ap.add_argument("--window", help="window_id, e.g. 1276_w0051 (level=window)")
    ap.add_argument("--patient", help="caseid, e.g. 1276 (level=patient)")
    ap.add_argument("--windows", help="optional file of window_ids (level=patient)")
    ap.add_argument("--meta", help="optional patient metadata CSV (level=patient)")
    ap.add_argument("--out", help="write result as JSON to this path (default: stdout)")
    a = ap.parse_args()

    _build_graphs(a.setting)

    if a.level == "window":
        if not a.window:
            ap.error("--level window requires --window")
        result = diagnose_window(a.window, a.setting)
    else:
        if not a.patient:
            ap.error("--level patient requires --patient")
        wins = ([w.strip() for w in open(a.windows) if w.strip()]
                if a.windows else _patient_windows(a.patient))
        meta = {}
        if a.meta:
            import csv
            meta = {r["caseid"]: r for r in csv.DictReader(open(a.meta))}
        result = diagnose_patient(a.patient, wins, a.setting, meta)

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
        print("wrote", a.out)
    else:
        print(text)


if __name__ == "__main__":
    main()
