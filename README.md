# Nutrition Baseline 1 — Geometry × Density Regression (From Scratch)

This repository provides a **from-scratch baseline** for the COMP90086 Nutrition challenge using **pure geometry + handcrafted features + a small MLP regressor** (no pretrained weights).

> **Core idea:** Estimate the plate plane from depth (RANSAC) → segment food via height threshold → integrate above-plane height to get relative volume/area → compute texture/shape features → regress calories with a tiny MLP.  
> This code intentionally avoids any pretrained networks and trains from random init only.

## Directory
```
project/
  notebooks/                 # Optional: EDA & visualizations (ipynb)
  src/
    datasets.py              # ID listing, split building, lightweight loaders
    geometry.py              # Plane fit, segmentation, volume/area/height stats
    features.py              # Handcrafted features + CLI to export .npy
    models.py                # Tiny MLP regressor (PyTorch)
    train_geom.py            # Train/evaluate on features; early stopping
    evaluate.py              # Load best model → make Kaggle submission.csv
    utils.py                 # Seeds, IO helpers
  cache/                     # Generated: feats_*.npy, labels_*.npy, ids_*.txt
  runs/                      # Training logs & curves
  submissions/               # Your submission.csv files
  report/fig, report/tables  # Assets for your paper
  README.md
  requirements.txt
```
**Do NOT commit data** to Canvas submissions. Put your dataset under a path you control and pass it via arguments.

## Quickstart (end-to-end)

1) Create feature caches from RGB/Depth + CSV:
```
python src/features.py   --data-root /ABSOLUTE/PATH/TO/DATA   --csv /ABSOLUTE/PATH/TO/nutrition5k_calories.csv   --out-dir cache   --split 0.7 0.15 0.15   --height-thresh-mm 8
```
This writes: `cache/ids_*.txt`, `cache/feats_*.npy`, `cache/labels_*.npy`, and `cache/feats_norm.json`.

2) Train the tiny MLP (random init, no pretrained):
```
python src/train_geom.py   --feats cache/feats_train.npy --labels cache/labels_train.npy   --val-feats cache/feats_val.npy --val-labels cache/labels_val.npy   --out runs/exp_geommlp
```

3) Produce a Kaggle submission for the test split:
```
python src/evaluate.py   --feats cache/feats_test.npy   --ids cache/ids_test.txt   --norm cache/feats_norm.json   --ckpt runs/exp_geommlp/best.pt   --out submissions/submission.csv
```

### Expected data layout
The dataset root should contain dish folders with images like:
```
/data_root/
  dish_123456/
    rgb.png
    depth_raw.png   # or depth_raw.npy
    depth_color.png # optional
  dish_234567/
    ...
nutrition5k_calories.csv    # CSV: dish_id,calorie
```
If your depth is in PNG with millimeters, the code will treat it as millimeters and convert to meters as needed. If your depth is in meters already, pass `--depth-unit meters` in `features.py`.

## Design choices
- **RANSAC plane** on depth → height map → threshold τ (default 8 mm) → morphology → largest component.  
- **Geometry features**: volume (∑h), area, height stats (mean/median/std/p95/max), compactness, perimeter/area, etc.  
- **Texture features (in-mask)**: grayscale histogram (16–32 bins) and a simple uniform-like LBP (P=8,R=1).  
- **Regressor**: MLP with ReLU + dropout, Adam, MSE, weight decay, early stopping.

## Reproducibility
- Random seeds fixed (numpy, torch).  
- `feats_norm.json` stores mean/std per feature using **train only**, applied to val/test.  
- All artifacts (metrics, curves) written under `runs/` with timestamps.

## Notes
- This baseline **never** uses pretrained weights and trains entirely from random initialization.
- For report figures, place images in `report/fig` and tables in `report/tables`.

Good luck! 🥗
