import argparse, csv
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, binary_closing, binary_dilation, label, generate_binary_structure, gaussian_filter
import os
from scipy.ndimage import binary_propagation

# Best performer
'''
func: hysteresis_threshold

function applies a two-level thresholding technique, often used in edge detection and bright region segmentation, to identify and grow regions in a 3D volume based on intensity quantiles. 
It first filters out non-finite values from the volume and calculates two thresholds: a low threshold (low_t) at the low_q quantile (e.g., 99.5th percentile) and a high threshold (high_t) at the high_q quantile (e.g., 99.9th percentile).
Voxels brighter than the high threshold are designated as seeds — the starting points for segmentation. Voxels brighter than the low threshold form the allowed region, where growth is permitted. The function then uses binary_propagation with 3D connectivity to grow each seed region into the surrounding allowed voxels. 
This approach ensures that only the brightest structures (seeds) are selected initially, but they can expand into slightly less bright areas if connected, reducing noise while preserving contiguous bright structures such as lesions or enhancing tumor regions.
The output is a boolean mask marking the segmented regions.'''
def hysteresis_threshold(vol, low_q=0.995, high_q=0.999):
    """Two-threshold hysteresis using quantiles.
    - Seeds = voxels above the high quantile (very bright).
    - Region grows into voxels above the low quantile (still bright).
    """
    v = vol[np.isfinite(vol)]
    if v.size == 0:
        return np.zeros_like(vol, dtype=bool)
    low_t  = np.quantile(v, low_q)
    high_t = np.quantile(v, high_q)
    seeds = vol >= high_t
    allow = vol >= low_t
    # grow from seeds into allowed pixels (3D connectivity)
    grown = binary_propagation(seeds, mask=allow)
    return grown

def size_prune(mask, min_vox=500, max_frac=0.03):
    """Keep only components within a plausible size range."""
    if mask.sum() == 0:
        return mask
    struct = generate_binary_structure(3, 2)
    lbl, n = label(mask.astype(bool), structure=struct)
    if n == 0:
        return mask
    total = mask.size
    kept = np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    max_vox = int(total * max_frac)
    for i in range(1, len(sizes)):
        s = sizes[i]
        if min_vox <= s <= max_vox:
            kept |= (lbl == i)
    # if everything got pruned, fallback to original largest component
    if kept.sum() == 0:
        sizes = np.bincount(lbl.ravel()); sizes[0] = 0
        kept = (lbl == sizes.argmax())
    return kept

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

def img_meta_stats(img, vol):
    import numpy as np
    shp = vol.shape if vol.ndim == 3 else vol[...,0].shape
    sp  = img.header.get_zooms()[:3]
    p1, p50, p99 = np.percentile(vol[np.isfinite(vol)], [1, 50, 99])
    contrast = p99 - p1
    anisotropy = max(sp)/max(min(sp), 1e-6)
    fovx, fovy, fovz = shp[0]*sp[0], shp[1]*sp[1], shp[2]*sp[2]
    return {
        "shape": f"{shp[0]}x{shp[1]}x{shp[2]}",
        "dx": sp[0], "dy": sp[1], "dz": sp[2],
        "anisotropy": anisotropy,
        "fov_x_mm": round(fovx,1), "fov_y_mm": round(fovy,1), "fov_z_mm": round(fovz,1),
        "p1": float(p1), "p50": float(p50), "p99": float(p99), "contrast_p99_p1": float(contrast),
    }

def dice(pred_mask, gt_mask, threshold=0.5):
    """
    Compute Dice coefficient for binary masks.
    """
    pred_bin = (pred_mask >= threshold).astype(np.uint8)
    gt_bin = (gt_mask >= threshold).astype(np.uint8)

    intersection = np.sum(pred_bin * gt_bin)
    dice = (2.0 * intersection) / (np.sum(pred_bin) + np.sum(gt_bin))

    # Sanity check: Dice should be between 0 and 1
    if not 0.0 <= dice <= 1.0:
        raise ValueError(f"Invalid Dice score {dice}, check mask inputs!")

    return dice
'''
Func: Overlay_png

Used to generate quick visualizations of MRI slices with segmentation masks overlaid for qualitative evaluation.
It selects a specific slice by default the middle of the volume unless otherwise specified and normalizes its intensity 
using the 1st and 99th percentiles to improve contrast, and displays it in grayscale. 
The corresponding segmentation mask for that slice is then converted to a binary image and drawn as a semi-transparent red overlay, 
allowing for immediate visual assessment of how well the segmentation aligns with underlying anatomy. The resulting composite image is saved as a clean PNG without axis labels,
making it suitable for inclusion in reports or for quick batch previews during processing.

'''
def overlay_png(vol, mask, out_png, title=None, slice_index=None):
    if vol.ndim == 4:
        vol = vol[..., 0]
    z = slice_index if slice_index is not None else vol.shape[-1] // 2
    img2d = vol[..., z]
    m2d = mask[..., z] > 0
    v = img2d.astype(np.float32)
    finite = np.isfinite(v)
    if finite.any():
        lo, hi = np.percentile(v[finite], [1, 99])
        v = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
    plt.figure()
    plt.imshow(v.T, origin="lower")
    mshow = m2d.T.astype(float)
    mshow[mshow > 0] = 1.0
    plt.imshow(mshow, origin="lower", alpha=0.35)
    if title:
        plt.title(title)
    plt.axis("off")
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0)
    plt.close()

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
    elif method == "hyst":
        # quantile-based hysteresis; tweak via --offset to move low_q; window param unused
        # map offset in [0.2..1.0] → low_q in [0.99..0.997] (just a practical mapping)
        k = float(offset)
        low_q  = np.clip(0.99 + 0.007 * (k - 0.2) / 0.8, 0.99, 0.997)
        high_q = min(low_q + 0.002, 0.999)
        mask = hysteresis_threshold(vol, low_q=low_q, high_q=high_q)
    else:
        raise ValueError(f"Unknown method: {method}")

    # existing morphology
    mask = postprocess_mask(mask, close_iter=close_iter, dilate_iter=dilate_iter)
    # NEW: prune impossible sizes
    mask = size_prune(mask, min_vox=500, max_frac=0.03)
    return mask

# Add these helpers anywhere above run_case
def _vol_stats(name, v):
    finite = np.isfinite(v)
    if not finite.any():
        return f"{name}: all non-finite"
    vals = v[finite]
    p1, p50, p99 = np.percentile(vals, [1, 50, 99])
    nz = np.count_nonzero(vals)
    return f"{name}: min={vals.min():.4f} p1={p1:.4f} med={p50:.4f} p99={p99:.4f} max={vals.max():.4f} nz={nz}"

def _mask_stats(name, m):
    vox = m.astype(bool).sum()
    frac = vox / m.size
    return f"{name}: vox={vox} ({frac:.6f} of volume)"



def run_case(nifti_path, out_dir, params, gt_path=None, save_overlay=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = Path(nifti_path)
    resolve = os.path.realpath(nifti_path)
    try:
        img = nib.load(resolve)
    except Exception as e:
        print(f"[ERROR] nibabel failed to load {nifti_path}: {e}")
        raise
    vol = img.get_fdata()
    if vol.ndim == 4:
        vol = vol[..., 0]
    vol_p = preprocess(vol, params["sigma"])

    mask = segment(vol_p, params["method"], params["window"], params["offset"],
                   params["close_iter"], params["dilate_iter"])
    
    # STATISTICS
    print("[STATS]", _vol_stats("pre", vol_p))
    print("[STATS]", _mask_stats("raw_mask", mask))
    print("[STATS]", _mask_stats("postproc_mask", mask))
    meta = img_meta_stats(img, vol_p)
    print(f"[META] {Path(f).name} | Shape: {meta['shape']} | "
      f"Spacing: ({meta['dx']:.3f}, {meta['dy']:.3f}, {meta['dz']:.3f}) mm | "
      f"Anisotropy: {meta['anisotropy']:.2f} | Contrast: {meta['contrast_p99_p1']:.4f} | "
      f"p1={meta['p1']:.4f} p50={meta['p50']:.4f} p99={meta['p99']:.4f}")


    pre_path = out_dir / (Path(nifti_path).stem.replace(".nii", "") + "_pre.nii.gz")
    mask_path = out_dir / (Path(nifti_path).stem.replace(".nii", "") + "_mask.nii.gz")
    nib.save(nib.Nifti1Image(vol_p.astype(np.float32), img.affine, img.header), str(pre_path))
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine, img.header), str(mask_path))

    d = None
    if gt_path and Path(gt_path).exists():
        gt = nib.load(str(gt_path)).get_fdata()
        gt_nonzero = int((gt > 0.5).sum())
        print(f"[STATS] gt_mask: vox={gt_nonzero}")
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
    ap.add_argument("--in_dir", default="", help="Directory with input NIfTI volumes")
    ap.add_argument("--filelist", default="", help="Text file with explicit list of NIfTI paths to process (one per line)")
    ap.add_argument("--out_dir", required=True, help="Directory to write outputs")
    ap.add_argument("--method", choices=["otsu","local", "hyst"], default="local")
    ap.add_argument("--window", type=int, default=15)
    ap.add_argument("--offset", type=float, default=0.6)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--close_iter", type=int, default=2)
    ap.add_argument("--dilate_iter", type=int, default=1)
    ap.add_argument("--gt_dir", default="", help="If provided, will look for matching GT masks here")
    ap.add_argument("--gt_suffix", default="-seg.nii.gz", help="Suffix of the GT file to pair with input basenames")
    ap.add_argument("--csv", default="batch_results.csv", help="CSV path to write summary into (relative to out_dir)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = []
    if args.filelist:
        with open(args.filelist, "r") as fh:
            for line in fh:
                p = line.strip()
                if p:
                    files.append(Path(p))
    elif args.in_dir:
        in_dir = Path(args.in_dir)
        print(in_dir)
        files = list(in_dir.rglob("*.nii")) + list(in_dir.rglob("*.nii.gz"))
        files = [f for f in files if "mask" not in f.name and "seg" not in f.name]
    else:
        raise SystemExit("Provide either --filelist or --in_dir")

    params = dict(method=args.method, window=args.window, offset=args.offset,
                  sigma=args.sigma, close_iter=args.close_iter, dilate_iter=args.dilate_iter)

    rows = []
    for f in sorted(files):
        gt_path = None
        if args.gt_dir:
            base = f.name
            if base.endswith(".nii.gz"):
                stem = base[:-7]
            else:
                stem = base[:-4]
       
            gt_candidate = os.path.realpath((args.gt_dir+ "/" + (stem[:-4] + args.gt_suffix)))
            if gt_candidate:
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
