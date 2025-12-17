# src/dl/train_unet2d.py
import os, time, argparse, json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Project imports
from models.unet2d import UNet2D
from utils.slice_dataset import MRI2DSliceDataset  # returns (np[C,H,W], np[C,H,W])

# Optional custom losses
try:
    from src.dl.losses import DiceBCELoss, TverskyLoss, FocalTverskyLoss
except Exception:
    DiceBCELoss = TverskyLoss = FocalTverskyLoss = None

# ----------------------------
# Utils
# ----------------------------
def load_yaml(path):
    try:
        import yaml
    except ImportError:
        raise SystemExit("Please `pip install pyyaml` to use --config.")
    with open(path, "r") as f:
        return yaml.safe_load(f)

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

def set_seeds(seed: int = 1337):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def dice_from_logits(logits, y, thr=0.5, eps=1e-6):
    p = (torch.sigmoid(logits) > thr)
    yb = (y > 0.5)
    inter = (p & yb).float().sum(dim=(1,2,3))
    den   = p.float().sum(dim=(1,2,3)) + yb.float().sum(dim=(1,2,3)) + eps
    return (2*inter/den).mean().item()

def build_loss(name: str = "dice_bce"):
    name = (name or "dice_bce").lower()
    if name == "tversky" and TverskyLoss is not None:
        return TverskyLoss(alpha=0.7, beta=0.3)
    if name in {"focal_tversky", "foc_tversky"} and FocalTverskyLoss is not None:
        return FocalTverskyLoss(alpha=0.7, beta=0.3, gamma=4/3)
    if DiceBCELoss is not None:
        return DiceBCELoss(w_dice=0.7, w_bce=0.3)

    # Fallback inline Dice+BCE
    class _FallbackDiceBCELoss(nn.Module):
        def __init__(self, w_dice=0.7, w_bce=0.3, eps=1e-6):
            super().__init__()
            self.w_dice, self.w_bce, self.eps = w_dice, w_bce, eps
            self.bce = nn.BCEWithLogitsLoss()
        def forward(self, logits, target):
            probs = torch.sigmoid(logits)
            num = 2*(probs*target).sum(dim=(2,3))
            den = probs.sum(dim=(2,3)) + target.sum(dim=(2,3)) + self.eps
            dice = 1 - (num/den).mean()
            return self.w_dice*dice + self.w_bce*self.bce(logits, target)
    return _FallbackDiceBCELoss()

def default_cfg():
    """Defaults suitable for your mid-slice dataset."""
    return {
        # === Data selection ===
        "use_master_csv": True,                 # True → use master CSV + split; False → ids_csv + dirs
        "master_csv": "data/interim/master_brats.csv",
        "train_split_name": "train",            # matches your CSV 'split' values ('train' / 'validate')
        "val_split_name": "validate",
        # When use_master_csv == False:
        "train_ids_csv": "data/interim/train_ids.csv",
        "val_ids_csv":   "data/interim/val_ids.csv",
        "train_images_dir": "data/raw/brats/flair",
        "train_labels_dir": "data/raw/brats/seg",
        "val_images_dir":   "data/raw/brats/flair",
        "val_labels_dir":   "data/raw/brats/seg",

        # === Training ===
        "out_dir": "data/processed/unet2d",
        "epochs": 30,
        "batch_size": 8,
        "base_channels": 32,
        "optimizer": "adamw",
        "lr": 1e-3,
        "loss": "dice_bce",
        "val_threshold": 0.5,

        # === System ===
        "device": "auto",
        "num_workers": 4,
        "seed": 1337,
    }

def merge_cfg(cfg, overrides):
    out = dict(cfg)
    for k, v in overrides.items():
        if v is None:
            continue
        out[k] = v
    return out

def _read_best_dice_from_metrics(path: Path) -> float:
    if not path.exists():
        return -1.0
    best = -1.0
    with open(path, "r") as fh:
        next(fh, None)  # skip header
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) >= 3:
                try:
                    best = max(best, float(parts[2]))
                except ValueError:
                    pass
    return best

# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Train 2D U-Net (mid-slice dataset; master CSV or ID-list).")
    ap.add_argument("--config", default="configs/unet2d.yaml", help="YAML config (optional)")
    # Common overrides
    ap.add_argument("--use_master_csv", type=lambda s: s.lower() in {"1","true","yes"})
    ap.add_argument("--master_csv")
    ap.add_argument("--train_split_name")
    ap.add_argument("--val_split_name")
    ap.add_argument("--train_ids_csv")
    ap.add_argument("--val_ids_csv")
    ap.add_argument("--train_images_dir")
    ap.add_argument("--train_labels_dir")
    ap.add_argument("--val_images_dir")
    ap.add_argument("--val_labels_dir")
    ap.add_argument("--out_dir")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--base_channels", type=int)
    ap.add_argument("--optimizer")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--loss")
    ap.add_argument("--val_threshold", type=float)
    ap.add_argument("--device")
    ap.add_argument("--num_workers", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--resume", type=lambda s: s.lower() in {"1","true","yes"}, default=False,
                help="Resume from <out_dir>/checkpoints/last.pt if it exists (default: True)")
    args = ap.parse_args()

    # Load cfg
    cfg = default_cfg()
    if args.config and Path(args.config).exists():
        cfg = merge_cfg(cfg, load_yaml(args.config))
        print(f"[CFG] Loaded {args.config}")
    else:
        print(f"[CFG] Using defaults (no config file found at {args.config})")

    # Merge overrides
    overrides = {
        "use_master_csv": args.use_master_csv,
        "master_csv": args.master_csv,
        "train_split_name": args.train_split_name,
        "val_split_name": args.val_split_name,
        "train_ids_csv": args.train_ids_csv,
        "val_ids_csv": args.val_ids_csv,
        "train_images_dir": args.train_images_dir,
        "train_labels_dir": args.train_labels_dir,
        "val_images_dir": args.val_images_dir,
        "val_labels_dir": args.val_labels_dir,
        "out_dir": args.out_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "base_channels": args.base_channels,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "loss": args.loss,
        "val_threshold": args.val_threshold,
        "device": args.device,
        "num_workers": args.num_workers,
        "seed": args.seed,
    }
    cfg = merge_cfg(cfg, overrides)

    # Pretty print final config
    print("[CFG] Final:")
    print(json.dumps(cfg, indent=2))

    set_seeds(cfg.get("seed", 1337))
    device = get_device(cfg.get("device", "auto"))
    print(f"[DEV] Using device: {device}")

    # ---------------- Data ----------------
    if cfg["use_master_csv"]:
        train_ds = MRI2DSliceDataset(
            master_csv=cfg["master_csv"],
            split=cfg["train_split_name"],   # e.g., 'train'
            modality_col="flair",
            label_col="seg",
            remap_whole_tumor=True,
            verbose=True,
            transform=None
        )
        val_ds = MRI2DSliceDataset(
            master_csv=cfg["master_csv"],
            split=cfg["val_split_name"],     # e.g., 'validate'
            modality_col="flair",
            label_col="seg",
            remap_whole_tumor=True,
            verbose=True,
            transform=None
        )
        print(f"VALIDATE VALS:{len(val_ds)}")
    else:
        # ID-list mode: assumes <sid>.nii.gz lives in images_dir/labels_dir
        train_ds = MRI2DSliceDataset(
            ids_csv=cfg["train_ids_csv"],
            images_dir=cfg["train_images_dir"],
            labels_dir=cfg["train_labels_dir"],
            remap_whole_tumor=True,
            verbose=True,
            transform=None
        )
        val_ds = MRI2DSliceDataset(
            ids_csv=cfg["val_ids_csv"],
            images_dir=cfg["val_images_dir"],
            labels_dir=cfg["val_labels_dir"],
            remap_whole_tumor=True,
            verbose=True,
            transform=None
        )

    train_loader = DataLoader(
        train_ds, batch_size=int(cfg["batch_size"]),
        shuffle=True, num_workers=int(cfg["num_workers"]), pin_memory=(device != "cpu")
    )
    print(val_ds.samples)
    val_loader = DataLoader(
        val_ds, batch_size=int(cfg["batch_size"]),
        shuffle=False, num_workers=int(cfg["num_workers"]), pin_memory=(device != "cpu")
    )
    print(f"[DATA] Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    # ---------------- Model / Loss / Opt ----------------
    model = UNet2D(c_in=1, c_out=1, base=int(cfg["base_channels"])).to(device)
    loss_fn = build_loss(cfg["loss"])
    opt_name = (cfg["optimizer"] or "adamw").lower()
    if opt_name == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=float(cfg["lr"]), momentum=0.9, nesterov=True)
    elif opt_name in {"adam", "adamw"}:
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
    else:
        raise SystemExit(f"Unknown optimizer: {opt_name}")


    ckpt_dir = Path(cfg["out_dir"]) / "checkpoints"
    last_path = ckpt_dir / "last.pt"

    start_epoch = 0
    if bool(cfg.get("resume", True)) and last_path.exists():
        ckpt = torch.load(last_path, map_location=device)
        # load model
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        if missing or unexpected:
            print(f"[RESUME][WARN] Missing keys: {missing} | Unexpected: {unexpected}")
        # load optimizer
        try:
            opt.load_state_dict(ckpt["opt"])
        except Exception as e:
            print(f"[RESUME][WARN] Could not load optimizer state: {e}")

        # next epoch to run
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"[RESUME] Loaded {last_path} (epoch {start_epoch-1}); resuming at epoch {start_epoch}.")
    else:
        if bool(cfg.get("resume", True)):
            print(f"[RESUME] No checkpoint at {last_path}; starting fresh.")

    out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.csv"
    if not metrics_path.exists():
        with open(metrics_path, "w") as fh:
            fh.write("epoch,train_loss,val_dice\n")

    # if resuming, pull best_dice so far from metrics
    best_dice = _read_best_dice_from_metrics(metrics_path)

    epochs = int(cfg["epochs"])
    val_thr = float(cfg["val_threshold"])

    # If the checkpoint was already at/after the target epochs, bail gracefully
    if start_epoch > epochs:
        print(f"[RESUME] start_epoch ({start_epoch}) > epochs ({epochs}). Nothing to do.")
        print("[DONE] Training complete. Best val Dice:", f"{best_dice:.3f}" if best_dice >= 0 else "N/A")
        return

    # ---------------- Train/Eval ----------------
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running = 0.0
        n_seen = 0
        t0 = time.time()
        for x_np, y_np in train_loader:
            x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
            y = torch.as_tensor(y_np, dtype=torch.float32, device=device)

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()

            running += loss.item() * x.size(0)
            n_seen += x.size(0)
        train_loss = running / max(n_seen, 1)
        elapsed = time.time() - t0

        # Eval
        # -------- Eval (with threshold sweep) --------
        model.eval()
        logits_all, y_all = [], []
        with torch.no_grad():
            for x_np, y_np in val_loader:
                x = torch.as_tensor(x_np, dtype=torch.float32, device=device)
                y = torch.as_tensor(y_np, dtype=torch.float32, device=device)
                logits = model(x)
                logits_all.append(logits.cpu())
                y_all.append(y.cpu())

        if logits_all:
            p = torch.sigmoid(torch.cat(logits_all, 0))  # [N,1,H,W]
            y = torch.cat(y_all, 0)                       # [N,1,H,W]
            best_d, best_t = -1.0, 0.5
            for t in np.linspace(0.1, 0.9, 17):
                pred = (p > t).float()
                inter = (pred * y).sum(dim=(1,2,3))
                den = pred.sum(dim=(1,2,3)) + y.sum(dim=(1,2,3)) + 1e-6
                d = (2.0 * inter / den).mean().item()
                if d > best_d:
                    best_d, best_t = d, float(t)
            val_dice = float(best_d)
            best_thr = float(best_t)
        else:
            val_dice = 0.0
            best_thr = float(cfg.get("val_threshold", 0.5))

        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_dice={val_dice:.3f} @thr={best_thr:.2f} | {elapsed:.1f}s")

        # Checkpoints
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        last_path = ckpt_dir / "last.pt"
        torch.save({"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict()}, last_path)

        if val_dice > best_dice:
            best_dice = val_dice
            best_path = ckpt_dir / "best.pt"
            torch.save({"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict()}, best_path)
            print(f"[CKPT] New best Dice {best_dice:.3f} @ {best_path}")

    print("[DONE] Training complete. Best val Dice:", f"{best_dice:.3f}")
if __name__ == "__main__":
    main()