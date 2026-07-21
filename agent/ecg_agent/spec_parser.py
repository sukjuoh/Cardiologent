import json, re, sys, os
# no 'unknown': strong verdict marker first -> non-negated mention -> default normal
# priority order (dangerous/specific first); regex per class
ECG_KW=[("atrial fibrillation", r"atrial fibrillation|\bafib\b|\baf\b"),
        ("VT", r"ventricular tachycardi|\bvt\b"),
        ("MAT", r"multifocal atrial|\bmat\b"),
        ("SVT", r"supraventricular tachycardi|supraventricular|\bsvt\b"),
        ("AVB", r"a-?v block|atrioventricular block|heart block|\bavb\b"),
        ("PVC", r"premature ventricular|\bpvcs?\b"),
        ("PAC", r"premature atrial|\bpacs?\b"),
        ("SND", r"sinoatrial|sinus node|sick sinus|sinus paus|sinus arrest|\bsnd\b|bradycardi")]
PPG_KW=[("atrial fibrillation", r"atrial fibrillation|fibrillation|\bafib\b|\baf\b"),
        ("VT/MAT", r"multifocal atrial|atrial tachycardi|ventricular tachycardi|\bmat\b|\bvt\b"),
        ("SVT", r"supraventricular|\bsvt\b"),
        ("AVB", r"a-?v block|atrioventricular|heart block|\bavb\b"),
        ("PVC/PAC", r"premature|ectopic|\bp[va]cs?\b|\bpvc\b|\bpac\b"),
        ("SND", r"sinoatrial|sinus node|\bsnd\b|bradycardi")]
STRONG=r"(?:classified as|consistent with|diagnos\w+\s+(?:is|of)|best fit(?:s|\s+is|\s+for)?|most consistent with|hallmark of|diagnostic of|indicative of|represents?|demonstrat\w+|reveals?|final diagnosis[:\s]+(?:is\s+)?)"
NEGpat=r"(?:\bno\b|\bnot\b|n't|without|rule[sd]?\s+out|ruling\s+out|rather\s+than|exclud\w*|absence\s+of|\bnor\b|unlikely|less\s+likely|\blike\b|such\s+as|versus|\bvs\.?\b|differential|other\s+arrhythmias)"
NEG=re.compile(NEGpat)
NORMALV=re.compile(r"normal sinus|sinus rhythm|classified as normal|rhythm is normal|is normal|best fit\w*[^.]{0,30}\bnormal\b|no arrhythmi|no abnormal|unremarkable|physiologic|no evidence of arrhythmi|no significant")
def parse(t,mod):
    t=(t or "").lower(); KW=ECG_KW if mod=="ecg" else PPG_KW
    # 1) a strong verdict marker right before the arrhythmia (modifiers allowed) -- highest priority
    for cls,pat in KW:
        rx=re.compile(STRONG+r"[\s:]+(?:a |an |the |likely |probable |possible )?(?:"+pat+")")
        m=rx.search(t)
        if m and not re.search(NEGpat, t[max(0,m.start()-12):m.start()]): return cls
    # 2) explicit normal verdict
    if NORMALV.search(t):
        # but skip if the normal phrase is negated ("not normal")
        mn=NORMALV.search(t)
        if not re.search(r"(no|not|n't)\s+\w{0,6}\s?$", t[max(0,mn.start()-8):mn.start()]): return "normal"
    # 3) a non-negated arrhythmia mention (no negation/enumeration in the preceding 40 chars)
    for cls,pat in KW:
        for m in re.finditer(pat,t):
            pre=t[max(0,m.start()-40):m.start()]
            if not NEG.search(pre): return cls
    # 4) default normal
    return "normal"
def parse_ecg(t): return parse(t,"ecg")
def parse_ppg(t): return parse(t,"ppg")

if __name__=="__main__":
    mode=sys.argv[1]; files=sys.argv[2:]
    for fp in files:
        mod="ecg" if "_ecg" in fp else "ppg"; P=parse_ecg if mod=="ecg" else parse_ppg
        rows=[json.loads(l) for l in open(fp)]
        old_unk=sum(1 for r in rows if r.get("pred")=="unknown"); new_unk=0; changed=0
        for r in rows:
            d=r.get("desc") or r.get("description") or ""; np=P(d)
            if np=="unknown": new_unk+=1
            if np!=r.get("pred"): changed+=1
            if mode=="write": r["pred"]=np
        print(f"{os.path.basename(fp):30s} old_unk={old_unk:4d} new_unk={new_unk:3d} changed={changed:4d}")
        if mode=="write": open(fp,"w",encoding="utf-8").write("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n")
