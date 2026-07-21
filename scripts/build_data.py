"""Build the public dataset: re-save every window npz keeping only ecg, ppg, mask.

mask encodes both the arrhythmia span and its class per sample:
  0 = Normal (no arrhythmia at that sample)
  1 = AF, 2 = SVT, 3 = VT, 4 = PVC, 5 = PAC, 6 = SND, 7 = MAT, 8 = AVB

r_peaks and any auxiliary index/label files are intentionally dropped.
Originals are left untouched; output goes to CardioBench_release/data/windows/.
"""
import os, glob, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor

SRC = "ppg_axis_dataset/data/vitaldb_datasets/series_data/windows"
DST = "CardioBench_release/data/windows"
KEEP = ("ecg", "ppg", "mask")


def convert(path):
    try:
        z = np.load(path)
        out = os.path.join(DST, os.path.basename(path))
        np.savez_compressed(out, **{k: z[k] for k in KEEP})
        return None
    except Exception as e:
        return f"{os.path.basename(path)}: {e}"


def main():
    os.makedirs(DST, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SRC, "*.npz")))
    print(f"[build_data] {len(files)} windows -> {DST}", flush=True)
    done = 0
    fails = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, err in enumerate(ex.map(convert, files, chunksize=64), 1):
            if err:
                fails.append(err)
            done = i
            if done % 20000 == 0:
                print(f"  {done}/{len(files)}", flush=True)
    print(f"[build_data] done: {done} written, {len(fails)} failed", flush=True)
    for f in fails[:10]:
        print("  FAIL", f, flush=True)


if __name__ == "__main__":
    main()
