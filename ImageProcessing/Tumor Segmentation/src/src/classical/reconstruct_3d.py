import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from imageio.v2 import imread

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices_dir", required=True, help="Folder with ordered 2D mask images (e.g., 000.png ... 0NN.png)")
    ap.add_argument("--ref_nifti", required=True, help="Reference NIfTI to copy affine/header from")
    ap.add_argument("--out_nifti", required=True, help="Output NIfTI path for stacked mask")
    args = ap.parse_args()

    paths = sorted([p for p in Path(args.slices_dir).glob("*.png")])
    if not paths:
        raise SystemExit("No PNG slices found in " + args.slices_dir)
    imgs = [imread(p) for p in paths]
    vol = np.stack(imgs, axis=-1)
    vol = (vol > 0).astype(np.uint8)
    ref = nib.load(args.ref_nifti)
    out = nib.Nifti1Image(vol, ref.affine, ref.header)
    Path(args.out_nifti).parent.mkdir(parents=True, exist_ok=True)
    nib.save(out, args.out_nifti)
    print("Wrote 3D mask:", args.out_nifti)
