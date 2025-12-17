import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.ndimage import uniform_filter, binary_closing, binary_dilation, label, generate_binary_structure

def otsu_threshold(x):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    hist, bin_edges = np.histogram(x, bins=256, range=(x.min(), x.max()))
    hist = hist.astype(np.float64)
    p = hist / (hist.sum() + 1e-12)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    sigma_b2 = (mu_t * omega - mu)**2 / (omega * (1 - omega) + 1e-12)
    k = np.nanargmax(sigma_b2)
    return bin_edges[k]

def local_mean_threshold(vol, window=15, offset=0.0):
    mean = uniform_filter(vol.astype(np.float32), size=window, mode="nearest")
    return vol > (mean - offset)

def postprocess_mask(mask, close_iter=2, dilate_iter=1):
    struct = generate_binary_structure(3, 2)
    m = mask.astype(bool)
    for _ in range(close_iter):
        m = binary_closing(m, structure=struct)
    for _ in range(dilate_iter):
        m = binary_dilation(m, structure=struct)
    lbl, n = label(m, structure=struct)
    if n <= 1:
        return m.astype(np.uint8)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    keep = sizes.argmax()
    return (lbl == keep).astype(np.uint8)

def segment(nifti_path, out_mask_path, method="otsu", window=15, offset=0.0, close_iter=2, dilate_iter=1):
    img = nib.load(str(nifti_path))
    vol = img.get_fdata().astype(np.float32)
    if vol.ndim == 4:
        vol = vol[..., 0]
    if method == "otsu":
        t = otsu_threshold(vol)
        mask = vol > t
    elif method == "local":
        mask = local_mean_threshold(vol, window=int(window), offset=float(offset))
    else:
        raise ValueError("Unknown method: %s" % method)
    mask = postprocess_mask(mask, close_iter=close_iter, dilate_iter=dilate_iter)
    out_img = nib.Nifti1Image(mask.astype(np.uint8), img.affine, img.header)
    Path(out_mask_path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, str(out_mask_path))
    return out_mask_path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nifti", required=True, help="Preprocessed NIfTI input")
    ap.add_argument("--out_mask", required=True, help="Output NIfTI mask path")
    ap.add_argument("--method", choices=["otsu","local"], default="otsu")
    ap.add_argument("--window", type=int, default=15, help="Local mean window (if method=local)")
    ap.add_argument("--offset", type=float, default=0.0, help="Local threshold offset (if method=local)")
    ap.add_argument("--close_iter", type=int, default=2)
    ap.add_argument("--dilate_iter", type=int, default=1)
    args = ap.parse_args()
    p = segment(args.nifti, args.out_mask, method=args.method, window=args.window, offset=args.offset,
                close_iter=args.close_iter, dilate_iter=args.dilate_iter)
    print("Wrote mask:", p)
