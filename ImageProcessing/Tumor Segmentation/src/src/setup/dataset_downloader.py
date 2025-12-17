import argparse
import subprocess
import sys
from pathlib import Path

def download_brats(year: str, out_dir: Path):
    """Stub for BraTS dataset download."""
    print(f"[INFO] BraTS {year} dataset requires registration at: https://www.synapse.org/#!Synapse:syn3193805/wiki/217789")
    print(f"[INFO] After manual download, extract to: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

def download_kaggle(dataset: str, out_dir: Path):
    """Stub for Kaggle dataset download using Kaggle CLI."""
    # Requires `pip install kaggle` and API credentials (~/.kaggle/kaggle.json)
    try:
        subprocess.check_call([
            "kaggle", "datasets", "download",
            "-d", dataset,
            "-p", str(out_dir),
            "--unzip"
        ])
        print(f"[INFO] Kaggle dataset {dataset} downloaded to {out_dir}")
    except Exception as e:
        print(f"[ERROR] Kaggle download failed: {e}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["brats", "kaggle"], required=True)
    ap.add_argument("--year", default="2023", help="BraTS year (if source=brats)")
    ap.add_argument("--dataset", default="", help="Kaggle dataset identifier (if source=kaggle)")
    ap.add_argument("--out_dir", required=True, help="Output directory for download")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)

    if args.source == "brats":
        download_brats(args.year, out_dir)
    elif args.source == "kaggle":
        if not args.dataset:
            print("[ERROR] You must provide --dataset for Kaggle downloads.")
            sys.exit(1)
        download_kaggle(args.dataset, out_dir)
