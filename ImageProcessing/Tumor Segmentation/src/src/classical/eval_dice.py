import argparse
import numpy as np
import nibabel as nib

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Dice coefficient for a single mask pair.")
    parser.add_argument("--pred_mask", required=True, help="Path to predicted NIfTI mask.")
    parser.add_argument("--gt_mask", required=True, help="Path to ground truth NIfTI mask.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binarization threshold (default 0.5).")

    args = parser.parse_args()

    # Load masks
    pred_img = nib.load(args.pred_mask)
    gt_img = nib.load(args.gt_mask)

    pred_data = pred_img.get_fdata()
    gt_data = gt_img.get_fdata()

    # Shape check
    if pred_data.shape != gt_data.shape:
        raise ValueError(f"Shape mismatch: pred={pred_data.shape}, gt={gt_data.shape}")

    dice_res = dice(pred_data, gt_data, threshold=args.threshold)
    print(f"Dice Coefficient: {dice_res:.4f}")