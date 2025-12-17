import argparse, csv
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, binary_closing, binary_dilation, label, generate_binary_structure, gaussian_filter

# ------------------ shared utils ------------------
def robust_scale(volume, low=1, high=99, eps=1e-8):
    v = volume.astype(np.float32)
    finite = np.isfinite(v)
    if not finite.any():
        return v
    p_low, p_high = np.percentile(v[finite], [low, high])
    v = np.clip(v, p_low, p_high)
    rng = max(p_high - p_low, eps)
    v = (v - p_low) / rng
    return v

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
    denom = (omega * (1 - omega) + 1e-12)
    sigma_b2 = (mu_t * omega - mu)**2 / denom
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
    if sizes.size == 0:
        return m.astype(np.uint8)
    sizes[0] = 0
    keep = sizes.argmax()
    return (lbl == keep).astype(np.uint8)

def dice(a, b, eps=1e-6):
    a = a.astype(bool)
    b = b.astype(bool)
    inter = np.logical_and(a, b).sum()
    return (2.0 * inter) / (a.sum() + b.sum() + eps)

def overlay_png(vol, mask, out_png, title=None, slice_index=None):
    # choose middle slice if not provided
    if vol.ndim == 4:
        vol = vol[..., 0]
    z = slice_index if slice_index is not None else vol.shape[-1] // 2
    img2d = vol[..., z]
    m2d = mask[..., z] > 0

    # normalize image 0..1 for display
    v = img2d.astype(np.float32)
    finite = np.isfinite(v)
    if finite.any():
        lo, hi = np.percentile(v[finite], [1, 99])
        v = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)

    plt.figure()
    plt.imshow(v.T, origin="lower")  # grayscale default
    # mask overlay with alpha
    mshow = m2d.T.astype(float)
    mshow[mshow > 0] = 1.0
    plt.imshow(mshow, origin="lower", alpha=0.35)  # default colormap
    if title:
        plt.title(title)
    plt.axis("off")
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0)
    plt.close()

# ------------------ main pipeline ------------------
def preprocess(vol, sigma):
    v = robust_scale(vol)
    if sigma and sigma > 0:
        v = gaussian_filter(v, sigma=float(sigma))
    return v

def segment(vol, method, window, offset, close_iter, dilate_iter):
    if method == "otsu":
        t = otsu_threshold(vol)
        mask = vol > t
    elif method == "local":
        mask = local_mean_threshold(vol, window=int(window), offset=float(offset))
    else:
        raise ValueError("Unknown method: %s" % method)
    return postprocess_mask(mask, close_iter=close_iter, dilate_iter=dilate_iter)

def run_case(nifti_path, out_dir, params, gt_path=None, save_overlay=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = nib.load(str(nifti_path))
    vol = img.get_fdata()
    if vol.ndim == 4:
        vol = vol[..., 0]
    vol_p = preprocess(vol, params["sigma"])

    mask = segment(vol_p, params["method"], params["window"], params["offset"],
                   params["close_iter"], params["dilate_iter"])

    # Save preprocessed and mask
    pre_path = out_dir / (Path(nifti_path).stem.replace(".nii", "") + "_pre.nii.gz")
    mask_path = out_dir / (Path(nifti_path).stem.replace(".nii", "") + "_mask.nii.gz")
    nib.save(nib.Nifti1Image(vol_p.astype(np.float32), img.affine, img.header), str(pre_path))
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine, img.header), str(mask_path))

    d = None
    if gt_path and Path(gt_path).exists():
        gt = nib.load(str(gt_path)).get_fdata()
        if gt.ndim == 4:
            gt = gt[..., 0]
        d = dice(mask > 0, gt > 0.5)

    if save_overlay:
        fig_dir = out_dir / "figures"
        fig_path = fig_dir / (Path(nifti_path).stem.replace(".nii", "") + "_overlay.png")
        overlay_png(vol_p, mask, str(fig_path), title=Path(nifti_path).name)

    return str(pre_path), str(mask_path), d

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="Directory with input NIfTI volumes")
    ap.add_argument("--out_dir", required=True, help="Directory to write outputs")
    ap.add_argument("--method", choices=["otsu","local"], default="local")
    ap.add_argument("--window", type=int, default=15)
    ap.add_argument("--offset", type=float, default=0.02)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--close_iter", type=int, default=2)
    ap.add_argument("--dilate_iter", type=int, default=1)
    ap.add_argument("--gt_dir", default="", help="If provided, will look for matching GT masks here")
    ap.add_argument("--gt_suffix", default="_seg.nii.gz", help="Suffix of the GT file to pair with input basenames")
    ap.add_argument("--csv", default="batch_results.csv", help="CSV path to write summary into (relative to out_dir)")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # gather nifti files
    files = list(in_dir.rglob("*.nii")) + list(in_dir.rglob("*.nii.gz"))
    files = [f for f in files if "mask" not in f.name and "seg" not in f.name]

    params = dict(method=args.method, window=args.window, offset=args.offset,
                  sigma=args.sigma, close_iter=args.close_iter, dilate_iter=args.dilate_iter)

    rows = []
    for f in sorted(files):
        gt_path = None
        if args.gt_dir:
            base = f.name
            # remove .nii or .nii.gz
            if base.endswith(".nii.gz"):
                stem = base[:-7]
            else:
                stem = base[:-4]
            gt_candidate = Path(args.gt_dir) / (stem + args.gt_suffix)
            if gt_candidate.exists():
                gt_path = str(gt_candidate)

        try:
            pre_p, mask_p, d = run_case(str(f), out_dir, params, gt_path=gt_path, save_overlay=True)
            rows.append({
                "input": str(f),
                "preprocessed": pre_p,
                "mask": mask_p,
                "dice": "" if d is None else f"{d:.4f}",
                **params
            })
            print(f"[OK] {f.name}  Dice={d if d is not None else 'NA'}")
        except Exception as e:
            rows.append({
                "input": str(f),
                "preprocessed": "",
                "mask": "",
                "dice": "",
                **params,
                "error": str(e)
            })
            print(f"[ERR] {f.name}: {e}")

    # write CSV
    csv_path = out_dir / args.csv
    with open(csv_path, "w", newline="") as fh:
        fieldnames = ["input","preprocessed","mask","dice","method","window","offset","sigma","close_iter","dilate_iter","error"]
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            if "error" not in r:
                r["error"] = ""
            w.writerow(r)

    print(f"[DONE] Wrote results to {csv_path}  ({len(rows)} cases)")
