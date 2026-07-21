"""Patient metadata (VitalDB clinical information).

Each PPG window id is ``<caseid>_w<n>`` and ``caseid`` is a VitalDB case. The
public VitalDB clinical table (age, sex, BMI, ASA, diagnosis, surgery, baseline
hypertension/diabetes, anaesthesia type) is cached locally as
``vitaldb_cases.csv`` and looked up here.

The metadata is used to make the assessment *patient-aware*: the same PPG finding
carries different clinical weight in a 75-year-old hypertensive than in a healthy
30-year-old. It feeds triage (risk-adjusted routing), normal-range selection and
the final reasoning.

Privacy: Qwen3 runs locally (not an external API), so age/sex are passed as-is.
If this is ever pointed at a hosted LLM, categorise age (e.g. "60s") and broaden
the surgery/diagnosis fields first.
"""

from __future__ import annotations

import csv
import os
from functools import lru_cache
from typing import Dict, List, Optional

CASES_CSV = os.environ.get(
    "VITALDB_CASES_CSV",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vitaldb_cases.csv"),
)


@lru_cache(maxsize=1)
def _cases() -> Dict[str, dict]:
    if not os.path.exists(CASES_CSV):
        return {}
    with open(CASES_CSV, encoding="utf-8-sig") as f:
        return {r["caseid"]: r for r in csv.DictReader(f)}


def _caseid(window: str) -> str:
    return os.path.basename(window).split("_")[0]


def _num(v) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def get_patient_meta(window: str) -> Dict:
    """Return the patient's clinical metadata for a window (or caseid).

    Used by the orchestrator to interpret findings in patient context. Returns
    ``{"available": False}`` if the case is unknown.
    """
    cid = _caseid(window)
    row = _cases().get(cid)
    if row is None:
        return {"caseid": cid, "available": False}

    age = _num(row.get("age"))
    sex = (row.get("sex") or "").strip() or None
    bmi = _num(row.get("bmi"))
    asa = _num(row.get("asa"))
    htn = row.get("preop_htn") in ("1", "1.0", "True")
    dm = row.get("preop_dm") in ("1", "1.0", "True")
    emop = row.get("emop") in ("1", "1.0", "True")

    comorbidities: List[str] = []
    if htn:
        comorbidities.append("hypertension")
    if dm:
        comorbidities.append("diabetes")

    meta = {
        "caseid": cid,
        "available": True,
        "age": int(age) if age is not None else None,
        "sex": sex,
        "height_cm": _num(row.get("height")),
        "bmi": bmi,
        "asa": int(asa) if asa is not None else None,
        "comorbidities": comorbidities,
        "emergency_surgery": emop,
        "diagnosis": (row.get("dx") or "").strip() or None,
        "surgery_type": (row.get("optype") or "").strip() or None,
        "operation": (row.get("opname") or "").strip() or None,
    }
    meta["risk"] = _risk(meta)
    meta["normal_ranges"] = normal_ranges(meta)
    meta["chads_vasc"] = _chads_vasc(meta)
    return meta


def _chads_vasc(meta: Dict) -> Dict:
    """Deterministic CHA2DS2-VASc from the fields we have (age, sex, HTN, DM).
    Stroke/TIA and established vascular disease are unknown here and excluded, so
    the score is a LOWER BOUND -- never let the LLM invent this number."""
    age, score, comps = meta.get("age"), 0, []
    if age is not None and age >= 75:
        score += 2; comps.append("age>=75 (+2)")
    elif age is not None and 65 <= age < 75:
        score += 1; comps.append("age 65-74 (+1)")
    if "hypertension" in meta["comorbidities"]:
        score += 1; comps.append("hypertension (+1)")
    if "diabetes" in meta["comorbidities"]:
        score += 1; comps.append("diabetes (+1)")
    if meta.get("sex") == "F":
        score += 1; comps.append("female (+1)")
    return {"score_lower_bound": score, "components": comps,
            "note": "lower bound; stroke/TIA and vascular disease history not available"}


def _risk(meta: Dict) -> Dict:
    """Composite risk modifiers that raise the bar for calling a finding benign."""
    drivers: List[str] = []
    mult = 1.0
    age = meta.get("age")
    if age is not None and age >= 65:
        mult += 0.3; drivers.append(f"age {age}")
    if "hypertension" in meta["comorbidities"]:
        mult += 0.1; drivers.append("hypertension")
    if "diabetes" in meta["comorbidities"]:
        mult += 0.2; drivers.append("diabetes")
    if (meta.get("asa") or 0) >= 3:
        mult += 0.3; drivers.append(f"ASA {meta['asa']}")
    if meta.get("emergency_surgery"):
        mult += 0.2; drivers.append("emergency surgery")
    if (meta.get("surgery_type") or "") in ("Vascular", "Cardiac", "Thoracic"):
        mult += 0.2; drivers.append(f"{meta['surgery_type']} surgery")
    category = "high" if mult >= 1.5 else ("moderate" if mult >= 1.2 else "low")
    return {"multiplier": round(mult, 2), "category": category, "drivers": drivers}


def normal_ranges(meta: Dict) -> Dict:
    """Age/context-adjusted reference ranges to interpret the deterministic tools."""
    age = meta.get("age")
    # Resting HR band is broadly age-independent; HRV (SDNN/RMSSD) declines with age.
    if age is None:
        hrv_note = "age unknown"
    elif age >= 65:
        hrv_note = "expect lower HRV (SDNN/RMSSD decline with age); modest values are normal for elderly"
    elif age <= 40:
        hrv_note = "expect relatively higher HRV in younger adults"
    else:
        hrv_note = "middle-aged: intermediate HRV expected"
    return {
        "hr_bpm": [60, 100],
        "bradycardia_below": 60,
        "tachycardia_above": 100,
        "hrv_expectation": hrv_note,
    }


def pubmed_modifiers(meta: Dict) -> str:
    """Patient-context terms to combine with an arrhythmia term in a PubMed query
    (e.g. 'elderly hypertension'). Empty string when no metadata is available."""
    if not meta.get("available"):
        return ""
    terms: List[str] = []
    age = meta.get("age")
    if age is not None and age >= 65:
        terms.append("elderly")
    # strongest comorbidity modifier (one keeps the query from going to 0 hits)
    if "hypertension" in meta["comorbidities"]:
        terms.append("hypertension")
    elif "diabetes" in meta["comorbidities"]:
        terms.append("diabetes")
    elif meta.get("surgery_type") in ("Vascular", "Cardiac", "Thoracic"):
        terms.append("perioperative")
    return " ".join(terms)


def meta_summary(meta: Dict) -> str:
    """One-line human/LLM-readable patient context string."""
    if not meta.get("available"):
        return ""   # window tier: no patient context
    comorb = ", ".join(meta["comorbidities"]) or "none recorded"
    cv = meta.get("chads_vasc", {})
    return (f"{meta.get('age')}y {meta.get('sex')}, BMI {meta.get('bmi')}, ASA {meta.get('asa')}; "
            f"comorbidities: {comorb}; {meta.get('surgery_type')} surgery for "
            f"'{meta.get('diagnosis')}'; "
            f"risk {meta['risk']['category']} (x{meta['risk']['multiplier']}: {', '.join(meta['risk']['drivers']) or 'no major drivers'}); "
            f"CHA2DS2-VASc>={cv.get('score_lower_bound')} ({', '.join(cv.get('components', [])) or 'no known factors'}; lower bound). "
            f"SYMPTOMS: NOT in record — symptom status UNKNOWN (no syncope/chest-pain/palpitation data); "
            f"do NOT assume asymptomatic. 'risk low' is a cardiovascular-risk modifier, NOT a statement of symptoms.")
