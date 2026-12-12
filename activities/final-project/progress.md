# CSC173 Deep Computer Vision Project Progress Report
**Student:** Leonard John T. Corpuz, 2023-3411  
**Date:** December 08, 2026  
**Repository:** [https://github.com/KnightmareLeon/pokemon-defect-segmentation-experiment](https://github.com/KnightmareLeon/pokemon-defect-segmentation-experiment)  
**Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (6.00 GB VRAM), 8 GB RAM (PyTorch `2.14.1+cu126`, CUDA + AMP)

## Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 149 front-side cards sampled (`jyesr/pokemon-tcg-grading`); 78 CVAT masks converted to 3-class masks |
| U-Net++ (`resnet34`) Training | ✅ Completed | 45 epochs completed (`512×512` patches); Best Val Defective IoU: `0.0671` (Epoch 26) |
| Baseline & Ablation Evaluation | ✅ Completed | 12 test cards evaluated (`MAE: 0.38%` vs. `0.56%` naive baseline); threshold & `min_area` ablations done |
| Model Comparison (DeepLabV3+) | ✅ Completed | DeepLabV3+ (`resnet34`) trained 45 epochs; Best Val Defective IoU: `0.0563` (Epoch 9), Test `MAE: 0.89%` |

## 1. Dataset Progress
- **Source:** `jyesr/pokemon-tcg-grading` (Hugging Face), filtered to front-side scans and deduplicated by `cert_id`.
- **Downloaded subset:** 149 images balanced across PSA condition buckets (`low <= 5`: 50, `mid 6–8`: 49, `high 9–10`: 50).
- **Annotated masks:** 78 matched image-mask pairs converted from CVAT RGB masks to single-channel masks (`data/class_masks/`); 71 images remain unannotated.
- **Class distribution (inside card boundary across 78 annotated cards):**
  - Average defect-free surface area: `99.65%`
  - Average defective surface area: `0.35%`
  - Zero-defect (clean) cards: `32`
- **Train / Val / Test split:** `70% / 15% / 15%` stratified by condition bucket and grouped by `cert_id` → **54 train / 12 val / 12 test** cards.
- **Classes implemented:** 3 classes — `0`: Background, `1`: Defect-free card surface (`card`), `2`: Defective surface (`defective`).
- **Preprocessing & augmentation:** `512×512` patch extraction (`PATCHES_PER_CARD = 10`, `DEFECT_CROP_PROB = 0.45`), `HorizontalFlip(p=0.5)`, `VerticalFlip(p=0.3)`, `Rotate(limit=10, p=0.4)`, `RandomBrightnessContrast(0.15, p=0.4)`, ImageNet normalization, and sliding-window full-image inference (`stride=384`).

## 2. Training & Evaluation Progress

### Training Configuration
- **Loss function:** `0.4 * CrossEntropyLoss(weight=[0.5, 1.0, 2.5]) + 0.6 * DiceLoss(mode='multiclass', from_logits=True)`
- **Optimizer & scheduler:** `AdamW(lr=3e-4, weight_decay=1e-4)` with `CosineAnnealingLR(T_max=45, eta_min=1e-6)`
- **Batching:** `BATCH_SIZE = 4`, `GRAD_ACCUM_STEPS = 2` (effective batch size 8), `torch.amp` mixed precision, `NUM_WORKERS = 0` (Windows)

### Training Summary (45 Epochs)
| Model | Epoch 1 Train Loss | Final Train Loss (Ep 45) | Best Val Defective IoU | Best Epoch | Final Val Card IoU (Ep 45) |
|-------|--------------------|--------------------------|------------------------|------------|----------------------------|
| U-Net++ (`resnet34`) | `0.5359` | `0.1018` | `0.0671` | 26 | `0.9884` |
| DeepLabV3+ (`resnet34`) | `0.4033` | `0.1200` | `0.0563` | 9 | `0.9894` |

### Test Set Comparison (12 Test Cards)
| Model / Baseline | `min_area` | Card IoU | Defective IoU (All) | Defective IoU (Damaged) | Micro Defective IoU | Micro Defective Dice | Micro Precision | Micro Recall | Area MAE (%) | Area RMSE (%) |
|------------------|------------|----------|---------------------|-------------------------|---------------------|----------------------|-----------------|--------------|--------------|---------------|
| Naive 100%-Clean Baseline | — | — | — | — | — | — | — | — | `0.56%` | `0.82%` |
| **U-Net++ (`resnet34`)** | `0` | `0.9876` | `0.0916` | `0.1374` | `0.1412` | `0.2475` | `0.2248` | `0.2754` | `0.3812%` | `0.5504%` |
| **U-Net++ (`resnet34`)** | `50` | `0.9881` | `0.0913` | `0.1370` | `0.1445` | `0.2524` | `0.2393` | `0.2672` | `0.3899%` | `0.5910%` |
| DeepLabV3+ (`resnet34`) | `0` | `0.9808` | `0.0823` | `0.1235` | `0.1157` | `0.2075` | `0.1527` | `0.3234` | `0.8949%` | `1.3060%` |
| DeepLabV3+ (`resnet34`) | `50` | `0.9816` | `0.0842` | `0.1263` | `0.1194` | `0.2134` | `0.1612` | `0.3154` | `0.8681%` | `1.2442%` |

- **U-Net++ Threshold Sweep (`P(defective)` `0.50–0.85`):** `0.50` yielded the highest Defective IoU (`0.0919`) and Dice (`0.1530`), while `0.85` lowered area MAE to `0.3178%`.
- **U-Net++ Speck-Removal Ablation (`min_area` `0, 25, 50, 100, 150`):** `min_area = 50` achieved the highest micro Defective IoU (`0.1445`) and micro Dice (`0.2524`).
- **Model Takeaway:** U-Net++ (`resnet34`) outperforms DeepLabV3+ (`resnet34`) across Card IoU, Micro Defective IoU/Dice, and area estimation error (`MAE 0.38%` vs. `0.89%`), and is the only tested model to beat the naive 100%-clean baseline.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| 6 GB VRAM / 8 GB RAM hardware limits | ✅ Fixed | Used `512×512` patch training, `BATCH_SIZE=4` + `GRAD_ACCUM_STEPS=2`, `torch.amp`, `NUM_WORKERS=0`, and sliding-window inference (`stride=384`) |
| Extreme class imbalance (`0.35%` defective area) | ✅ Mitigated | Applied defect-centered sampling (`DEFECT_CROP_PROB=0.45`), weighted CE (`[0.5, 1.0, 2.5]`) + Dice loss, and `min_area` speck filtering |
| DeepLabV3+ ASPP BatchNorm crash on size-1 batch | ✅ Fixed | Enabled `drop_last=True` on `dl_train_loader` |
| Small annotated dataset size (78/149 masks) | ⏳ Ongoing | 71 raw images remain unannotated; can expand annotations if additional damaged samples are needed |

## 4. Next Steps (Before Final Submission)
- [x] Replace the repository URL placeholder with the live GitHub repository link
- [ ] Save and export training curves and qualitative prediction overlays for documentation
- [ ] Decide whether to annotate more of the remaining 71 cards (focusing on `low`/`mid` damaged cards) or finalize with the 78-card results
- [ ] Record 5-minute demo video
- [ ] Write complete `README.md` with U-Net++ vs. DeepLabV3+ comparison and methodology