"""Package CardioBench for a HuggingFace dataset repo (Parquet).

Outputs under CardioBench_release/hf/:
  waveforms/part-XXXXX.parquet   window_id, caseid, split, ecg[], ppg[], mask[]
  qa/specialist_ppg.parquet      id, modality, question, answer
  qa/specialist_ecg.parquet
  qa/benchmark_reasoning.parquet  window_id, setting, ecg_gt, ppg_gt, T1_q/T1_a/...

Waveforms are sharded (~SHARD windows each) so no single file is unwieldy and
HF can stream them. Signals are variable-length, stored as list<float32> / list<int8>.
"""
import os, sys, json, glob
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPZ_DIR = os.path.join(ROOT, "data", "windows")
QA_DIR = os.path.join(ROOT, "qa")
OUT = os.path.join(ROOT, "hf")
SPLIT_JSON = os.path.join(ROOT, "split_caseids.json")
SHARD = 8000   # windows per parquet shard


def load_split():
    d = json.load(open(SPLIT_JSON, encoding="utf-8"))
    m = {}
    for name in ("train", "val", "test"):
        for cid in d.get(name, []):
            m[str(cid)] = name
    return m


def build_waveforms():
    outdir = os.path.join(OUT, "waveforms")
    os.makedirs(outdir, exist_ok=True)
    split = load_split()
    files = sorted(glob.glob(os.path.join(NPZ_DIR, "*.npz")))
    print(f"[waveforms] {len(files)} windows -> shards of {SHARD}", flush=True)
    schema = pa.schema([
        ("window_id", pa.string()),
        ("caseid", pa.int32()),
        ("split", pa.string()),
        ("ecg", pa.list_(pa.float32())),
        ("ppg", pa.list_(pa.float32())),
        ("mask", pa.list_(pa.int8())),
    ])
    buf = {k: [] for k in ("window_id", "caseid", "split", "ecg", "ppg", "mask")}
    shard = 0

    def flush():
        nonlocal shard, buf
        if not buf["window_id"]:
            return
        tbl = pa.table(buf, schema=schema)
        path = os.path.join(outdir, f"part-{shard:05d}.parquet")
        pq.write_table(tbl, path, compression="zstd")
        print(f"  wrote {path}  ({len(buf['window_id'])} rows)", flush=True)
        shard += 1
        buf = {k: [] for k in buf}

    for i, f in enumerate(files, 1):
        wid = os.path.basename(f)[:-4]
        cid = wid.split("_w")[0]
        z = np.load(f)
        buf["window_id"].append(wid)
        buf["caseid"].append(int(cid))
        buf["split"].append(split.get(cid, "unknown"))
        buf["ecg"].append(z["ecg"].astype(np.float32))
        buf["ppg"].append(z["ppg"].astype(np.float32))
        buf["mask"].append(z["mask"].astype(np.int8))
        if len(buf["window_id"]) >= SHARD:
            flush()
        if i % 40000 == 0:
            print(f"  {i}/{len(files)}", flush=True)
    flush()
    print(f"[waveforms] done: {shard} shards", flush=True)


def build_qa():
    outdir = os.path.join(OUT, "qa")
    os.makedirs(outdir, exist_ok=True)

    for mod in ("ppg", "ecg"):
        rows = [json.loads(l) for l in open(os.path.join(QA_DIR, f"specialist_qa_{mod}.jsonl"), encoding="utf-8")]
        tbl = pa.table({
            "id": [r["id"] for r in rows],
            "modality": [r["modality"] for r in rows],
            "question": [r["question"] for r in rows],
            "answer": [r["answer"] for r in rows],
        })
        pq.write_table(tbl, os.path.join(outdir, f"specialist_{mod}.parquet"), compression="zstd")
        print(f"[qa] specialist_{mod}: {len(rows)} rows", flush=True)

    rows = [json.loads(l) for l in open(os.path.join(QA_DIR, "benchmark_reasoning_qa.jsonl"), encoding="utf-8")]
    cols = {"window_id": [], "setting": [], "ecg_gt": [], "ppg_gt": []}
    for t in ("T1", "T2", "T3"):
        cols[f"{t}_question"] = []
        cols[f"{t}_answer"] = []
    for r in rows:
        cols["window_id"].append(r["window_id"])
        cols["setting"].append(r["setting"])
        cols["ecg_gt"].append(r.get("ecg_gt"))
        cols["ppg_gt"].append(r.get("ppg_gt"))
        for t in ("T1", "T2", "T3"):
            qa = r["qa"].get(t) or {}
            cols[f"{t}_question"].append(qa.get("question"))
            cols[f"{t}_answer"].append(qa.get("answer"))
    pq.write_table(pa.table(cols), os.path.join(outdir, "benchmark_reasoning.parquet"), compression="zstd")
    print(f"[qa] benchmark_reasoning: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "qa"):
        build_qa()
    if what in ("all", "waveforms"):
        build_waveforms()
    print("DONE", flush=True)
