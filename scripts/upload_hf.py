"""Upload the packaged CardioBench dataset (hf/) to a HuggingFace dataset repo.

Prereqs:
    pip install huggingface_hub
    huggingface-cli login          # or set HF_TOKEN in the environment

Usage:
    python scripts/upload_hf.py <user_or_org>/CardioBench
    python scripts/upload_hf.py <user_or_org>/CardioBench --private

Uploads everything under hf/ (README.md dataset card, waveforms/*.parquet,
qa/*.parquet). Re-running updates changed files only.
"""
import os, sys, argparse
from huggingface_hub import HfApi, create_repo

HF_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id", help="e.g. yourname/CardioBench")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    a = ap.parse_args()

    if not os.path.isdir(HF_DIR):
        sys.exit(f"not found: {HF_DIR} (run scripts/build_hf.py first)")

    api = HfApi(token=a.token)
    create_repo(a.repo_id, repo_type="dataset", private=a.private,
                exist_ok=True, token=a.token)
    print(f"uploading {HF_DIR} -> {a.repo_id} (dataset)")
    api.upload_large_folder(
        repo_id=a.repo_id,
        repo_type="dataset",
        folder_path=HF_DIR,
    )
    print("done:", f"https://huggingface.co/datasets/{a.repo_id}")


if __name__ == "__main__":
    main()
