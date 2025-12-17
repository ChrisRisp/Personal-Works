import argparse
from pathlib import Path
import sys

try:
    import nibabel as nib
    import numpy as np
    import matplotlib.pyplot as plt
except Exception as e:
    print("This script requires nibabel, numpy, matplotlib:", e)
    sys.exit(1)

def show_middle_slice(vol, title):
    z = vol.shape[-1] // 2
    plt.figure()
    plt.imshow(vol[..., z].T, origin="lower")
    plt.title(title)
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifti", required=True, help="Path to a NIfTI file (.nii or .nii.gz)")
    args = ap.parse_args()
    img = nib.load(args.nifti)
    data = img.get_fdata()
    print("Shape:", data.shape)
    print("Voxel sizes (mm):", img.header.get_zooms())
    print("Affine:\n", img.affine)
    show_middle_slice(data, Path(args.nifti).name)
