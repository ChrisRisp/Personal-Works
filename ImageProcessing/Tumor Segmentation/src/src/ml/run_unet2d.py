import argparse, os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import nibabel as nib

# assumes your project structure
from models.unet2d import UNet2D

# ----- device helper (same spirit as your training script) -----
def get_device(pref: str = "auto") -> str:
    pref = (pref or "auto").lower()
    if pref == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if pref in {"mps", "cuda", "cpu"}:
        if pref == "mps" and not torch.backends.mps.is_available():
            print("[WARN] MPS requested but unavailable; falling back to CPU.")
            return "cpu"
        if pref == "cuda" and not torch.cuda.is_available():
            print("[WARN] CUDA requested but unavailable; falling back to CPU.")
            return "cpu"
        return pref
    return "cpu"

def zscore_slice(x: np.ndarray) -> np.ndarray:
    # x: [H, W], float
    m = float(x.mean())
    s = float(x.std())
    if s < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - m) / s).astype(np.float32)

def largest_cc_3d(mask: np.ndarray) -> np.ndarray:
    """Keep largest connected component in 3D (26-connectivity)."""
    try:
        import scipy.ndimage as ndi
    except Exception:
        print("[POST] SciPy not found; skipping largest-CC.")
        return mask
    lab, n = ndi.label(mask > 0, structure=np.ones((3,3,3), dtype=int))
    if n <= 1:
        return mask
    # find label with max voxels (exclude background 0)
    sizes = ndi.sum(mask, lab, index=np.arange(1, n+1))
    keep_label = int(np.argmax(sizes) + 1)
    return (lab == keep_label).astype(np.uint8)

@torch.no_grad()
def segment_volume(
    model: nn.Module,
    vol_np: np.ndarray,      # shape (H, W, D) float
    device: str = "cpu",
    batch_size: int = 16,
    thr: float = 0.5,
    tta: bool = False,
) -> np.ndarray:
    """
    Returns a binary mask volume of same shape as vol_np: (H, W, D), uint8 {0,1}.
    """
    model.eval()
    H, W, D = vol_np.shape
    # Prepare slices -> batch [N, 1, H, W]
    slices = []
    for z in range(D):
        sl = zscore_slice(vol_np[..., z])       # normalize per-slice
        sl = np.expand_dims(sl, 0)              # [1, H, W] channel-first
        slices.append(sl)
    arr = np.stack(slices, axis=0)              # [D, 1, H, W]
    n = arr.shape[0]

    def forward_batch(xb):
        xb_t = torch.from_numpy(xb).to(device=device, dtype=torch.float32)
        logits = model(xb_t)
        if not tta:
            return logits
        # simple flip TTA (horizontal + vertical)
        logits_h = model(torch.flip(xb_t, dims=[-1])); logits_h = torch.flip(logits_h, dims=[-1])
        logits_v = model(torch.flip(xb_t, dims=[-2])); logits_v = torch.flip(logits_v, dims=[-2])
        return (logits + logits_h + logits_v) / 3.0

    # Run in batches
    probs_out = np.zeros((n, 1, H, W), dtype=np.float32)
    for i in range(0, n, batch_size):
        xb = arr[i:i+batch_size]                # [B,1,H,W]
        logits = forward_batch(xb)
        probs = torch.sigmoid(logits).cpu().numpy()
        probs_out[i:i+batch_size] = probs

    # Threshold to mask, then restore to (H,W,D)
    mask = (probs_out > float(thr)).astype(np.uint8)  # [D,1,H,W]
    mask = mask.squeeze(1)                            # [D,H,W]
    mask = np.transpose(mask, (1,2,0))                # [H,W,D]
    return mask

def load_checkpoint(ckpt_path: Path, device: str):
    ckpt = torch.load(str(ckpt_path), map_city=device if device != "cuda" else None)  # map_location fixed below
    # safer map_location handling:
    ckpt = torch.load(str(ckpt_path), map_location=device)
    return ckpt

def main():
    ap = argparse.ArgumentParser(description="UNet2D inference on a NIfTI volume")
    ap.add_argument("--ckpt_dir", default="data/processed/unet2d/checkpoints")
    ap.add_argument("--which", default="best", choices=["best", "last"], help="Which checkpoint to load")
    ap.add_argument("--in_nii", required=True, help="Path to input NIfTI image (.nii/.nii.gz)")
    ap.add_argument("--out_nii", required=True, help="Path to output mask NIfTI")
    ap.add_argument("--base_channels", type=int, default=32, help="Must match training")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tta", action="store_true", help="Enable simple flip-TTA")
    ap.add_argument("--largest_cc", action="store_true", help="Keep largest connected component")
    args = ap.parse_args()

    device = get_device(args.device)
    print(f"[DEV] Using device: {device}")

    # Load image
    img = nib.load(args.in_nii)
    vol = img.get_fdata().astype(np.float32)    # shape (H, W, D) in most datasets; nib is (X,Y,Z)
    H, W, D = vol.shape
    print(f"[IN] Volume shape: {vol.shape} | dtype={vol.dtype}")

    # Build model (c_in=1 as in your training script)
    model = UNet2D(c_in=1, c_out=1, base=int(args.base_channels)).to(device)

    # Load checkpoint
    ckpt_path = Path(args.ckpt_dir) / f"{args.which}.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location=device)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing or unexpected:
        print(f"[CKPT][WARN] Missing keys: {missing} | Unexpected: {unexpected}")
    print(f"[CKPT] Loaded {args.which}.pt (epoch {ckpt.get('epoch','?')})")

    # Inference
    mask = segment_volume(model, vol, device=device, batch_size=args.batch_size, thr=args.thr, tta=args.tta)

    # Optional post-processing
    if args.largest_cc:
        mask = largest_cc_3d(mask)

    # Save mask with original affine/header
    out_img = nib.Nifti1Image(mask.astype(np.uint8), affine=img.affine, header=img.header)
    nib.save(out_img, args.out_nii)
    print(f"[OUT] Wrote mask to {args.out_nii} (shape={mask.shape}, unique={np.unique(mask)})")

if __name__ == "__main__":
    main()