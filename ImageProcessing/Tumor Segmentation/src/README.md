# MRI Brain Tumor Segmentation Project

This repository implements a **classical + deep learning-ready pipeline** for MRI brain tumor segmentation, with tooling for dataset management, preprocessing, segmentation, evaluation, and visualization.

## Project Structure

```
── config.yaml                  # Central configuration file for paths, parameters, and settings
── data (Omitted in submission due to it being 25 GB)
   ├── interim                  # Intermediate outputs (e.g., train/val manifests)
   │   └── manifest.csv
   ├── processed                 # Final processed images, masks, overlays
   └── raw                       # Raw datasets (unmodified)
       ├── brats                 # BraTS dataset (NIfTI)
       └── kaggle                # (UNUSED) Kaggle dataset (DICOM/NIfTI)
── notebooks                     # Jupyter notebooks for exploration, EDA, and prototyping
── README.md                     # This file
── reports
   └── figures                   # Figures for reports/presentations
── src
    ├── classical
    │   ├── batch_run.py              # Runs classical segmentation methods in batch mode
    │   ├── eval_dice.py               # Evaluates results using Dice coefficient
    │   ├── preprocess.py              # Preprocessing for classical segmentation
    │   ├── reconstruct_3d.py          # Rebuilds 3D volumes from 2D slices
    │   ├── segment_classical.py       # Main classical segmentation workflow
    │   └── split_from_xlsx.py         # Splits dataset from Excel manifest
    │
    ├── ml
    │   ├── init.py
    │   ├── configs
    │   │   └── unet2d.yaml            # Config file for U-Net training
    │   ├── models
    │   │   └── unet2d.py               # 2D U-Net model definition
    │   ├── run_unet2d.py               # Inference script for U-Net
    │   ├── train_unet2d.py             # Training script for U-Net
    │   └── utils
    │       ├── init.py
    │       ├── build_train.py          # Training pipeline utilities
    │       └── slice_dataset.py        # Dataset loader for 2D MRI slices
    │
    ├── setup
    │   ├── check_env.py                # Checks environment & dependencies
    │   ├── dataset_downloader.py       # Downloads and sets up dataset
    │   └── make_manifest.py            # Generates dataset manifest
    │
    └── utils
    ├── batch_run.py                # Generic batch processing script
    ├── dicom_to_nifti.py            # Converts DICOM to NIfTI format
    └── preview_volumes.py           # Visualizes MRI volumes

```

## Getting Started

### 1. Environment Setup
Install dependencies from `requirements.txt` or manually:

```bash
pip install nibabel pydicom opencv-python numpy pandas matplotlib scikit-image scikit-learn openpyxl
```

Verify your environment:
```bash
python src/setup/check_env.py
```

### 2. Data Download & Preparation
Download and organize datasets:
```bash
python src/setup/dataset_downloader.py --dataset brats --out_dir data/raw/brats
python src/setup/dataset_downloader.py --dataset kaggle --out_dir data/raw/kaggle
```

If you have Excel metadata for splits:
```bash
python src/classical/split_from_xlsx.py \
    --xlsx $PWD/data/raw/brats/metadata.xlsx \
    --sheet "Sheet1" \
    --brats_root $PWD/data/raw/brats/BraTS-MEN-Train \
    --out_root $PWD/data/interim \
    --mode link
```

Generate a manifest:
```bash
python src/setup/make_manifest.py
```

### 3. Running the Classical Segmentation Pipeline
Run the batch pipeline on the **training set**:
```bash
python src/classical/batch_run.py \
    --in_dir $PWD/data/interim/brats_train80 \
    --out_dir $PWD/data/processed/train_results \
    --method local --window 15 --offset 0.02 --sigma 1.0 \
    --gt_dir $PWD/data/interim/brats_train80_labels \
    --gt_suffix "_seg.nii.gz" \
    --csv train_results.csv
```

Run on **validation set**:
```bash
python src/classical/batch_run.py \
    --in_dir $PWD/data/interim/brats_val20 \
    --out_dir $PWD/data/processed/val_results \
    --method local --window 15 --offset 0.02 --sigma 1.0 \
    --gt_dir $PWD/data/interim/brats_val20_labels \
    --gt_suffix "_seg.nii.gz" \
    --csv val_results.csv
```

### 4. Running ML Pipeline
Train the unet model on the **training set** with preset config:
```bash
python src/dl/train_unet2d.py --config configs/unet2d.yaml
```
Run the unet model to produce a mask
```bash
python _unet2d.py \
  --ckpt_dir data/processed/unet2d/checkpoints \
  --which best \
  --in_nii path/to/flair.nii.gz \
  --out_nii path/to/flair_mask.nii.gz \
  --thr 0.5 \
  --device auto \
  --batch_size 16 \
  --largest_cc \
  --tta
```

### 5. Evaluation
Compute metrics:
```bash
python src/classical/eval_dice.py \
    --pred_dir data/processed/val_results \
    --gt_dir data/interim/brats_val20_labels
```

### 6. Visualization
Preview MRI slices and segmentation masks:
```bash
python src/utils/preview_volumes.py \
    --nifti data/raw/brats/BraTS-MEN-00000-000_flair.nii.gz \
    --mask data/raw/brats/BraTS-MEN-00000-000_seg.nii.gz
```

## Workflow Overview
1. **Setup**: Install dependencies and verify environment.
2. **Download/Prepare Data**: Get datasets, organize into raw/interim folders.
3. **Split**: Use Excel metadata or manifest to create train/val sets.
4. **Preprocess**: Normalize intensities, remove noise.
5. **Segment**: Classical image processing (thresholding, morphology).
6. **Reconstruct**: Combine 2D predictions into 3D volumes.
7. **Evaluate**: Compare predictions with ground truth using Dice/Jaccard.
8. **Visualize**: Generate overlays and volume previews.

---

## Notes
- All paths and parameters can be configured in `config.yaml`.
- The classical pipeline is a baseline — deep learning integration (e.g., U-Net) can be added later.
- If dataset file naming differs from the expected BraTS convention, adjust `split_from_xlsx.py` accordingly.
"""