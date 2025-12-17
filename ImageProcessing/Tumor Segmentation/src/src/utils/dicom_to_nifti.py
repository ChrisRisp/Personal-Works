import argparse, subprocess, shutil
from pathlib import Path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom_dir", required=True, help="Folder containing a single DICOM series")
    ap.add_argument("--out_dir", required=True, help="Output folder for NIfTI")
    ap.add_argument("--dcm2niix", default=shutil.which("dcm2niix") or "dcm2niix")
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    cmd = [args.dcm2niix, "-z", "y", "-o", args.out_dir, args.dicom_dir]
    print("Running:", " ".join(cmd))
    try:
        subprocess.check_call(cmd)
        print("Conversion complete.")
    except Exception as e:
        print("dcm2niix failed or not available:", e)
