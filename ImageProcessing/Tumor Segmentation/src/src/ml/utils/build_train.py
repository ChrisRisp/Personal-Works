#build_train_val.py
import argparse, pandas as pd, numpy as np
from pathlib import Path
import nibabel as nib
from sklearn.model_selection import train_test_split

def load_mask_nvox(path):
    try:
        m = nib.load(str(path)).get_fdata()
        return int(np.count_nonzero(m))
    except Exception:
        return np.nan

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master_csv", required=True, help="CSV with columns: BraTS ID, split, flair, seg, status")
    ap.add_argument("--out_dir", default="data/interim")
    ap.add_argument("--test_size", type=float, default=40)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--subject_col", default="BraTS ID", help="Column that identifies the subject/patient")
    ap.add_argument("--flair_col", default="flair")
    ap.add_argument("--seg_col", default="seg")
    ap.add_argument("--site_col", default=None, help="Optional: site/scanner column for grouping/stratification")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.master_csv, dtype=str).fillna("")

    print("here")
    # Keep only rows that have a seg path
    df = df[df[args.seg_col].str.strip() != ""].copy()
    if df.empty:
        raise SystemExit("No rows with segmentation paths found.")

    # Ensure one row per subject (if multiple, keep first or choose flair priority)
    df = df.sort_values(by=[args.subject_col]).drop_duplicates(subset=[args.subject_col], keep="first")

    # Compute lesion size (non-zero voxels) for stratification
    print("[INFO] Computing lesion voxel counts for stratification...")
    df["lesion_vox"] = df[args.seg_col].apply(lambda p: load_mask_nvox(p))
    missing = df["lesion_vox"].isna().sum()
    if missing:
        print(f"[WARN] {missing} seg files failed to load; dropping those rows.")
        df = df.dropna(subset=["lesion_vox"])

    # Create size bins (quartiles). Clip to avoid bins with single value.
    df["size_bin"] = pd.qcut(df["lesion_vox"].clip(lower=1), q=4, labels=False, duplicates="drop")

    # Optional: combine with site/scanner for more stable stratification
    if args.site_col and args.site_col in df.columns:
        # Create a composite stratify label (size_bin|site)
        df["__strat"] = df["size_bin"].astype(str) + "|" + df[args.site_col].astype(str)
        # If too many tiny bins, fall back to size_bin only
        if df["__strat"].value_counts().min() < 2:
            print("[WARN] Site+size bins too sparse; falling back to size_bin only.")
            df["__strat"] = df["size_bin"].astype(str)
    else:
        df["__strat"] = df["size_bin"].astype(str)

    # Train/val split (subject-level, stratified)
    train_ids, val_ids = train_test_split(
        df[args.subject_col],
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["__strat"]
    )
    train_df = df[df[args.subject_col].isin(train_ids)].copy()
    val_df   = df[df[args.subject_col].isin(val_ids)].copy()

    # Sanity prints
    def summarize(name, d):
        print(f"[SUM] {name}: n={len(d)} | lesion_vox median={d['lesion_vox'].median():.0f} | "
              f"min={int(d['lesion_vox'].min())} max={int(d['lesion_vox'].max())}")
        print("      size_bin counts:", d["size_bin"].value_counts().sort_index().to_dict())

    summarize("TRAIN", train_df)
    summarize("VAL  ", val_df)

    # Save CSVs (preserve key columns; add the computed lesion_vox for reference)
    keep_cols = [c for c in [args.subject_col, "split", args.flair_col, args.seg_col, "lesion_vox"] if c in df.columns]
    train_df[keep_cols].to_csv(out / "train_labeled.csv", index=False)
    val_df[keep_cols].to_csv(out / "val_labeled.csv", index=False)
    print(f"[OK] Wrote {out/'train_labeled.csv'} ({len(train_df)})")
    print(f"[OK] Wrote {out/'val_labeled.csv'} ({len(val_df)})")

if __name__ == "__main__":
    main()