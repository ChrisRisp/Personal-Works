import numpy as np
import nibabel as nib
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset

def _norm_split(s):
    s = (str(s) if s is not None else "").strip().lower()
    if s in {"train", "training"}: return "train"
    if s in {"val", "validate", "validation"}: return "val"
    return s

class MRI2DSliceDataset(Dataset):
    """
    Loads 2D slices from MRI volumes for segmentation tasks.

    Modes:
      1) Master CSV mode: pass `master_csv` and `split` ("train"/"validate"/"val").
         Expected columns: ["BraTS ID", "split", <modality_col>, <label_col>, "status"].
         NOTE: We DO NOT drop by 'status'. We only require that image exists.
               For TRAIN split, seg must exist; for VAL split, seg can be missing (returned as None).
      2) ID list mode: pass `ids_csv`, `images_dir`, and `labels_dir`.
         In ID-list mode, seg is always required.
    """

    def __init__(self,
                 ids_csv=None,
                 images_dir=None,
                 labels_dir=None,
                 master_csv=None,
                 split=None,
                 modality_col="flair",
                 label_col="seg",
                 remap_whole_tumor=True,
                 transform=None,
                 slice_index=None,
                 check_files=True,
                 verbose=False,
                 max_missing_warnings=10):
        self.ids_csv = ids_csv
        self.images_dir = Path(images_dir) if images_dir else None
        self.labels_dir = Path(labels_dir) if labels_dir else None
        self.master_csv = Path(master_csv) if master_csv else None
        self.split = _norm_split(split)
        self.modality_col = modality_col
        self.label_col = label_col
        self.remap_whole_tumor = remap_whole_tumor
        self.transform = transform
        self.slice_index = slice_index
        self.check_files = check_files
        self.verbose = verbose
        self.max_missing_warnings = max_missing_warnings

        self.samples = []   # list of tuples: (img_path:str, seg_path:str|None)

        if self.master_csv:
            df = pd.read_csv(self.master_csv, dtype=str).fillna("")
            if self.verbose:
                print(f"[DBG] Loaded master CSV: {self.master_csv}  rows={len(df)}  cols={list(df.columns)}")

            if "split" not in df.columns:
                raise ValueError("master_csv must include a 'split' column.")

            # filter by desired split (normalize variants)
            n0 = len(df)
            if self.split:
                df["__split"] = df["split"].map(_norm_split)
                df = df[df["__split"] == (self.split or "")]
            n1 = len(df)
            if self.verbose:
                uniq = sorted(df["split"].str.lower().unique().tolist()) if len(df) else []
                print(f"[DBG] After split filter('{self.split}'): {n1}/{n0} rows remain. Unique in CSV: {uniq}")

            # require modality_col to be present and non-empty
            if self.modality_col not in df.columns:
                raise ValueError(f"master_csv must include '{self.modality_col}' column.")
            before_nonempty_img = len(df)
            df = df[df[self.modality_col].astype(str).str.strip() != ""]
            n_img_nonempty = len(df)
            if self.verbose:
                print(f"[DBG] Removed empty {self.modality_col} rows: {before_nonempty_img - n_img_nonempty}. Remaining: {n_img_nonempty}")

            # seg handling depends on split:
            require_seg = (self.split == "train")
            if require_seg:
                if self.label_col not in df.columns:
                    raise ValueError(f"TRAIN split requires '{self.label_col}' column in master_csv.")
                before_nonempty_seg = len(df)
                df = df[df[self.label_col].astype(str).str.strip() != ""]
                n_seg_nonempty = len(df)
                if self.verbose:
                    print(f"[DBG] TRAIN: removed empty {self.label_col} rows: {before_nonempty_seg - n_seg_nonempty}. Remaining: {n_seg_nonempty}")

            # file existence checks
            def _exists(p):
                try: return Path(p).is_file()
                except Exception: return False

            warn_count = 0
            kept = 0
            for _, row in df.iterrows():
                img_path = str(row[self.modality_col]).strip()
                seg_path = None
                if self.label_col in row and str(row[self.label_col]).strip() != "":
                    seg_path = str(row[self.label_col]).strip()

                # image must exist for all splits
                if self.check_files and not _exists(img_path):
                    if self.verbose and warn_count < self.max_missing_warnings:
                        print(f"[DBG] Missing image file: {img_path}")
                        warn_count += 1
                    continue

                if require_seg:
                    # TRAIN: seg must exist
                    if not seg_path or (self.check_files and not _exists(seg_path)):
                        if self.verbose and warn_count < self.max_missing_warnings:
                            print(f"[DBG] TRAIN: missing seg file: {seg_path}")
                            warn_count += 1
                        continue
                else:
                    # VAL: seg is optional; if present but missing on disk, drop seg (keep image)
                    if seg_path and self.check_files and not _exists(seg_path):
                        if self.verbose and warn_count < self.max_missing_warnings:
                            print(f"[DBG] VAL: seg listed but not found on disk, keeping image only: {seg_path}")
                            warn_count += 1
                        seg_path = None

                self.samples.append((img_path, seg_path))
                kept += 1

            if self.verbose:
                print(f"[DBG] Final samples kept: {kept}")

            # hard fail only for TRAIN
            if len(self.samples) == 0 and require_seg:
                raise RuntimeError("No TRAIN samples remaining after filtering master_csv (check split/paths/labels).")

        else:
            # --- ID-list mode (always requires seg) ---
            if self.ids_csv is None:
                raise ValueError("ids_csv must be provided when not using master_csv mode.")
            if self.images_dir is None or self.labels_dir is None:
                raise ValueError("images_dir and labels_dir must be provided in ID-list mode.")

            ids = pd.read_csv(self.ids_csv, header=None, dtype=str)[0].tolist()
            if self.verbose:
                print(f"[DBG] Loaded ids: {self.ids_csv}  count={len(ids)}")
                print(f"[DBG] images_dir={self.images_dir}  labels_dir={self.labels_dir}")

            dropped = 0
            warned = 0
            for sid in ids:
                sid = str(sid).strip()
                if not sid:
                    continue
  
                img_path = self.images_dir / f"{sid}-t2f.nii.gz"
                seg_path = self.labels_dir / f"{sid}-seg.nii.gz"
                print(f"IMG PATH {img_path}")
                print(f"SEG PATH {seg_path}")
            
                if self.check_files and (not img_path.is_file() or not seg_path.is_file()):
                    dropped += 1
                    if self.verbose and warned < self.max_missing_warnings:
                        if not img_path.is_file():
                            print(f"[DBG] Missing image: {img_path}")
                        if not seg_path.is_file():
                            print(f"[DBG] Missing seg  : {seg_path}")
                        warned += 1
                    continue
                self.samples.append((str(img_path), str(seg_path)))

            if self.verbose:
                print(f"[DBG] Kept {len(self.samples)} samples; dropped {dropped} due to missing files.")
            if len(self.samples) == 0:
                raise RuntimeError("No samples found in ID-list mode (check ids_csv/images_dir/labels_dir).")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, seg_path = self.samples[idx]

        # Image must exist
        if not Path(img_path).is_file():
            raise FileNotFoundError(f"Image file not found: {img_path}")

        try:
            img = nib.load(img_path).get_fdata().astype(np.float32)
        except Exception as e:
            raise RuntimeError(f"Failed to load image file {img_path}: {e}")

        seg = None
        if seg_path is not None:
            if not Path(seg_path).is_file():
                # For VAL, seg can be missing; for TRAIN, this shouldn't happen due to filtering
                seg_path = None
            else:
                try:
                    seg = nib.load(seg_path).get_fdata().astype(np.int16)
                except Exception as e:
                    raise RuntimeError(f"Failed to load segmentation file {seg_path}: {e}")

        if seg is not None and self.remap_whole_tumor:
            seg = np.where(seg > 0, 1, 0)

        # Normalize volume to [0, 1] via 1st/99th percentiles
        v = img[np.isfinite(img)]
        if v.size > 0:
            lo, hi = np.percentile(v, [1, 99])
            img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)

        # Choose slice (default: middle)
        z_idx = self.slice_index if self.slice_index is not None else (img.shape[-1] // 2)
        img2d = img[..., z_idx]

        if seg is None:
            seg2d = None
        else:
            seg2d = seg[..., z_idx]

        if self.transform:
            # Only apply transform when seg is available; otherwise pass image through
            if seg2d is not None:
                img2d, seg2d = self.transform(img2d, seg2d)
            else:
                img2d, _ = self.transform(img2d, np.zeros_like(img2d))

        # Return CHW image, and seg may be None for unlabeled validation samples
        img2d = img2d[None, ...]
        if seg2d is None:
            return img2d, None
        return img2d, seg2d[None, ...]