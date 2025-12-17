import argparse
from pathlib import Path
import pandas as pd
import shutil

def expected_paths(brats_root: Path, brats_id: str):
    subj_dir = brats_root / brats_id
    flair = subj_dir / f"{brats_id}-t2f.nii.gz"
    seg   = subj_dir / f"{brats_id}-seg.nii.gz"
    return flair, seg

def copy_or_link(src: Path, dst: Path, mode="link"):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(f"Missing file: {src}")
    if dst.exists():
        return
    if mode == "copy":
        shutil.copy2(src, dst)
    else:
        try:
            print(f"SRC: {src}")
            dst.symlink_to(src)
        except Exception:
            shutil.copy2(src, dst)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True, help="Path to the clinical/imaging metadata XLSX")
    ap.add_argument("--sheet", default="Sheet1")
    ap.add_argument("--brats_root", required=True, help="Root folder containing subject subfolders (BraTS ID)")
    ap.add_argument("--out_root", required=True, help="Output root for Week 2 data folders")
    ap.add_argument("--mode", choices=["link","copy"], default="link", help="Create symlinks or copy files")
    ap.add_argument("--percent", type=float, default=1.0, help="Fraction of the dataset to use (0 < percent <= 1.0)")
    args = ap.parse_args()

    xls = pd.read_excel(args.xlsx, sheet_name=args.sheet)
    col_id = "BraTS ID"
    col_split = "Split"
    if col_id not in xls.columns or col_split not in xls.columns:
        raise SystemExit(f"Expected columns '{col_id}' and '{col_split}' in sheet {args.sheet}")

    # Shuffle and subsample the DataFrame if percent < 1.0
    if args.percent < 1.0:
        xls = xls.sample(frac=1, random_state=42).reset_index(drop=True)
        n_samples = max(1, int(len(xls) * args.percent))
        xls = xls.iloc[:n_samples]
        print(f"[INFO] Using {n_samples} samples out of {len(xls)} (percent={args.percent})")

    brats_root = Path(args.brats_root)
    out_root = Path(args.out_root)

    train_in   = out_root / "brats_train80"
    train_lbl  = out_root / "brats_train80_labels"
    val_in     = out_root / "brats_val20"
    val_lbl    = out_root / "brats_val20_labels"
    for d in [train_in, train_lbl, val_in, val_lbl]:
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, r in xls.iterrows():
        bid = str(r[col_id]).strip()
        split = str(r[col_split]).strip().lower()
        if split not in {"train","training","validate","validation","val"}:
            continue
        flair, seg = expected_paths(brats_root, bid)
        if "train" in split:
            dst_flair = train_in  / f"{bid}-t2f.nii.gz"
            dst_seg   = train_lbl / f"{bid}-seg.nii.gz"
        else:
            dst_flair = val_in  / f"{bid}-t2f.nii.gz"
            dst_seg   = val_lbl / f"{bid}-seg.nii.gz"
        try:
            copy_or_link(flair, dst_flair, mode=args.mode)
            copy_or_link(seg,   dst_seg,   mode=args.mode)

            rows.append({"BraTS ID": bid, "split": split, "flair": str(dst_flair), "seg": str(dst_seg), "status": "ok"})
        except Exception as e:
            rows.append({"BraTS ID": bid, "split": split, "flair": str(flair), "seg": str(seg), "status": f"missing: {e}"})

    import csv
    manifest = out_root / "xlsx_split_manifest.csv"
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["BraTS ID","split","flair","seg","status"])
        w.writeheader()
        w.writerows(rows)

    print(f"[DONE] Wrote split under {out_root}")
    print(f"[INFO] Train inputs:   {train_in}")
    print(f"[INFO] Train labels:   {train_lbl}")
    print(f"[INFO] Val inputs:     {val_in}")
    print(f"[INFO] Val labels:     {val_lbl}")
    print(f"[INFO] Manifest:       {manifest}")
