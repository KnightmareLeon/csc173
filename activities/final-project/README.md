# Estimating Defect-Free Surface Area of Pokémon Trading Cards Using Semantic Segmentation
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Leonard John T. Corpuz, 2023-3411  
**Semester:** AY 2026-2027, 1st Semester  
[Python](https://www.google.com/search?q=https%3A%2F%2Fpython.org) [PyTorch](https://www.google.com/search?q=https%3A%2F%2Fpytorch.org)

## Abstract
Manually inspecting physical Pokémon trading cards for surface wear and estimating how much of a card remains defect-free is subjective and time-consuming. This project implements an end-to-end semantic segmentation pipeline to identify defective regions (scratches, whitening, creases, and surface wear) on front-side Pokémon card scans and compute the percentage of defect-free surface area within the card boundary. From the Hugging Face `jyesr/pokemon-tcg-grading` dataset, 149 front-side scans were sampled across PSA condition buckets (`low <= 5`, `mid 6–8`, `high 9–10`), and 78 cards were manually annotated in CVAT into three classes (`0` = background, `1` = defect-free card surface, `2` = defective surface), split 54/12/12 by physical `cert_id`. To address severe class imbalance (`0.35%` defective vs. `99.65%` defect-free pixels inside the card) and 6 GB VRAM constraints on an NVIDIA RTX 3050 Laptop GPU, we train 3-class U-Net++ and DeepLabV3+ models (ImageNet-pretrained `resnet34` encoders) using `512×512` defect-centered patches, mixed precision (`torch.amp`), and a combined weighted Cross-Entropy + Dice loss over 45 epochs. On the 12-card test set, U-Net++ (`resnet34`) achieved a Card IoU of `0.9876`, Micro Defective Dice of `0.2475` (`0.2524` with `min_area=50` speck filtering), and a defect-free area MAE of `0.38%` (RMSE `0.55%`), outperforming both DeepLabV3+ (`0.89%` MAE) and a naive 100%-clean baseline (`0.56%` MAE).

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction
### Problem Statement
Physical Pokémon Trading Cards develop visible defects—such as scratches, edge whitening, creases, and surface wear—that affect their condition and usability for collectors and players. Manual surface inspection and estimation of defect-free area are inconsistent across human evaluators. Automated pixel-level segmentation provides an objective, reproducible way to quantify visible defect-free surface area without attempting to replace subjective market grading or pricing.

### Objectives
- Develop and train a deep semantic segmentation model to classify Pokémon card pixels into background, defect-free surface, and defective surface.
- Implement a complete local-GPU pipeline covering dataset sampling, CVAT mask conversion, `cert_id`-grouped splitting, patch-based training, and sliding-window evaluation.
- Compute defect-free surface-area percentage from predicted masks:  
  `Defect-Free Area (%) = (Defect-Free Pixels / Pixels Inside Card Boundary) × 100`.
- Evaluate segmentation quality using IoU, Dice score, Precision, and Recall, and area estimation accuracy using MAE and RMSE across U-Net++, DeepLabV3+, and a naive baseline.

## Related Work
- **U-Net & U-Net++:** Ronneberger et al. (2015) introduced skip-connected encoder-decoder segmentation, and Zhou et al. (2018) extended it with nested dense skip pathways in U-Net++ to preserve fine spatial boundaries [1][2].
- **DeepLabV3+:** Chen et al. (2018) combined Atrous Spatial Pyramid Pooling (ASPP) with an encoder-decoder structure for multi-scale contextual segmentation [3].
- **Project Gap:** Public TCG datasets such as `jyesr/pokemon-tcg-grading` provide card scans and PSA grade labels rather than pixel-level defect masks [4]. This project builds custom pixel-level annotations and adapts patch-based training with class-balanced loss for fine-grained defect area estimation on consumer 6 GB VRAM hardware.

## Methodology
### Dataset
- **Source:** [Pokémon TCG Grading Dataset](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fjyesr%2Fpokemon-tcg-grading) on Hugging Face (>20,000 front/back scans); 149 front-side scans sampled across PSA buckets (`50 low`, `49 mid`, `50 high`).
- **Annotations:** 78 matched CVAT RGB masks converted to 3-class masks (`0`: Background, `1`: Defect-free card, `2`: Defective). Inside the card boundary, the annotated subset averages `99.65%` defect-free and `0.35%` defective area, with 32 zero-defect cards.
- **Split:** `70% / 15% / 15%` stratified by condition bucket and deduplicated by `cert_id` → **54 train / 12 val / 12 test** cards.
- **Preprocessing & Augmentation:** `512×512` random/defect-centered patches (`PATCHES_PER_CARD = 10`, `DEFECT_CROP_PROB = 0.45`), `HorizontalFlip(p=0.5)`, `VerticalFlip(p=0.3)`, `Rotate(limit=10, p=0.4)`, `RandomBrightnessContrast(0.15, p=0.4)`, and ImageNet normalization.

### Architecture
- **Models Compared:** `smp.UnetPlusPlus` and `smp.DeepLabV3Plus` (`segmentation_models_pytorch`) [5].
- **Encoder Backbone:** `resnet34` with ImageNet-pretrained weights [6].
- **Output Classes:** 3 (`background`, `card`, `defective`), evaluated via native-resolution sliding-window inference (`512×512` patches, `stride = 384`).

| Parameter | Value |
|-----------|-------|
| Patch Size | `512 × 512` (`10` patches/card) |
| Batch Size | `4` (`GRAD_ACCUM_STEPS = 2`, effective `8`) |
| Learning Rate | `3e-4` (`CosineAnnealingLR`, `eta_min = 1e-6`) |
| Epochs | `45` |
| Optimizer | `AdamW` (`weight_decay = 1e-4`) |
| Loss Function | `0.4 * CrossEntropyLoss([0.5, 1.0, 2.5]) + 0.6 * DiceLoss` |
| Hardware / Precision | NVIDIA RTX 3050 6GB Laptop GPU, `torch.amp` |

### Training Code Snippet
```python
model = smp.UnetPlusPlus(
    encoder_name='resnet34',
    encoder_weights='imagenet',
    in_channels=3,
    classes=3,
).to(DEVICE)

ce_weights = torch.tensor([0.5, 1.0, 2.5], device=DEVICE)
ce_loss_fn = nn.CrossEntropyLoss(weight=ce_weights)
dice_loss_fn = smp.losses.DiceLoss(mode='multiclass', from_logits=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=45, eta_min=1e-6)
```

## Experiments & Results
### Metrics (12-Card Test Set)
| Model / Baseline | `min_area` | Card IoU | Defective IoU (All) | Micro Defective IoU | Micro Defective Dice | Micro Precision | Micro Recall | Area MAE | Area RMSE |
|------------------|------------|----------|---------------------|---------------------|----------------------|-----------------|--------------|----------|-----------|
| Naive 100%-Clean Baseline | — | — | — | — | — | — | — | `0.56%` | `0.82%` |
| **U-Net++ (`resnet34`)** | `0` | `0.9876` | `0.0916` | `0.1412` | `0.2475` | `0.2248` | `0.2754` | **`0.3812%`** | **`0.5504%`** |
| **U-Net++ (`resnet34`)** | `50` | **`0.9881`** | `0.0913` | **`0.1445`** | **`0.2524`** | **`0.2393`** | `0.2672` | `0.3899%` | `0.5910%` |
| DeepLabV3+ (`resnet34`) | `0` | `0.9808` | `0.0823` | `0.1157` | `0.2075` | `0.1527` | **`0.3234`** | `0.8949%` | `1.3060%` |
| DeepLabV3+ (`resnet34`) | `50` | `0.9816` | `0.0842` | `0.1194` | `0.2134` | `0.1612` | `0.3154` | `0.8681%` | `1.2442%` |

- **Probability Threshold Sweep (U-Net++):** `P(defective) >= 0.50` maximized Defective IoU (`0.0919`) and Dice (`0.1530`), while `0.85` reduced area MAE to `0.3178%`.
- **Speck-Removal Ablation:** Filtering isolated defective components smaller than `min_area = 50` pixels improved U-Net++ Micro Defective IoU (`0.1412` → `0.1445`) and Micro Precision (`0.2248` → `0.2393`).

### Training Curves
![Training Curves](images/training_curves.png)

### Qualitative Prediction Overlays (12-Card Test Set)
![Overlays](images/qualitative_overlays.png)

### Demo
- [Watch the 13-Minute Demo Video](https://youtu.be/J-1oQVM1IPw)

## Discussion
- **Strengths:** U-Net++ achieves near-exact card boundary segmentation (`0.9881` Card IoU) and lowers defect-free area MAE to `0.38%`, beating both DeepLabV3+ and the naive 100%-clean baseline. Nested skip connections help preserve thin scratches and edge wear better than DeepLabV3+'s atrous decoder.
- **Limitations:** Defective regions cover only `0.35%` of card pixels on average, and 71 of the 149 sampled images remain unannotated, limiting defective-class recall (`0.2754` for U-Net++) and making subtle defects hard to separate from holographic foil reflections.
- **Insights:** Combining defect-centered patch sampling (`DEFECT_CROP_PROB = 0.45`), class-weighted Cross-Entropy + Dice loss, and `min_area = 50` connected-component post-processing stabilized training on 6 GB VRAM without over-predicting defects on clean cards.

## Ethical Considerations
- **Dataset & Condition Bias:** The annotated subset (78 cards) is small and heavily skewed toward clean/near-clean surface area (`99.65%` defect-free), which may under-detect rare or severe defect types.
- **Privacy:** The dataset contains only trading card scans and certification IDs; no human faces or personally identifiable information are present.
- **Scope & Misuse:** Area estimates are intended as an objective visual aid for surface inspection and should not be treated as official PSA/BGS grading scores or financial valuations.

## Conclusion
This project demonstrates that a 3-class U-Net++ (`resnet34`) model trained with `512×512` patches and mixed precision on a 6 GB RTX 3050 Laptop GPU can segment card boundaries (`0.9881` IoU) and estimate defect-free surface area within `0.38%` MAE, outperforming DeepLabV3+ and a naive clean-card baseline. Future work includes:
1. Annotating the remaining 71 sampled cards (prioritizing `low` and `mid` grades) to expand defective-pixel training examples.
2. Exploring focal/Tversky losses or higher-resolution patch inference to improve recall on hairline scratches.
3. Adding automated perspective correction for uncropped mobile camera photos of physical cards.

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/pokemon-defect-segmentation-experiment.git
   cd pokemon-defect-segmentation-experiment
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run `csc173_final_project_local.ipynb` (Steps 1–7) using your local CUDA GPU and place exported CVAT masks in `data/masks/`.

**requirements.txt:**
```text
torch>=2.0
torchvision
segmentation-models-pytorch
albumentations
opencv-python-headless
huggingface-hub
datasets
pillow
numpy
pandas
scikit-learn
matplotlib
tqdm
```

## References
[1] Ronneberger, O., Fischer, P., & Brox, T. "U-Net: Convolutional Networks for Biomedical Image Segmentation," *MICCAI*, 2015.  
[2] Zhou, Z., Rahman Siddiquee, M. M., Tajbakhsh, N., & Liang, J. "UNet++: A Nested U-Net Architecture for Medical Image Segmentation," *DLMIA*, 2018.  
[3] Chen, L.-C., Zhu, Y., Papandreou, G., Schroff, F., & Adam, H. "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation," *ECCV*, 2018.  
[4] `jyesr/pokemon-tcg-grading` Dataset, Hugging Face, [https://huggingface.co/datasets/jyesr/pokemon-tcg-grading](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fjyesr%2Fpokemon-tcg-grading).  
[5] Iakubovskii, P. "Segmentation Models PyTorch," GitHub, 2019.  
[6] He, K., Zhang, X., Ren, S., & Sun, J. "Deep Residual Learning for Image Recognition," *CVPR*, 2016.

## GitHub Pages
View this project site: [Link](https://knightmareleon.github.io/csc173/activities/final-project/)