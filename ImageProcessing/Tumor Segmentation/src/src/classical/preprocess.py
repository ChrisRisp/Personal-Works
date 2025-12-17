import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.ndimage import gaussian_filter

def robust_scale(volume, low=1, high=99, eps=1e-8):
    v = volume.astype(np.float32)
    finite = np.isfinite(v)
    if not finite.any():
        return v
    p_low, p_high = np.percentile(v[finite], [low, high])
    v = np.clip(v, p_low, p_high)
    v = (v - p_low) / max(p_high - p_low, eps)
    return v

def preprocess_nifti(nifti_path, out_path, sigma=1.0):
    img = nib.load(str(nifti_path))
    data = img.get_fdata()
    if data.ndim == 4:
        data = data[..., 0]
    data = robust_scale(data)
    if sigma and sigma > 0:
        data = gaussian_filter(data, sigma=float(sigma))
    out_img = nib.Nifti1Image(data.astype(np.float32), img.affine, img.header)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, str(out_path))
    return out_path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifti", required=True, help="Input NIfTI path")
    ap.add_argument("--out", required=True, help="Output NIfTI path")
    ap.add_argument("--sigma", type=float, default=1.0, help="Gaussian sigma for denoising")
    args = ap.parse_args()
    p = preprocess_nifti(args.nifti, args.out, sigma=args.sigma)
    print("Wrote preprocessed:", p)
