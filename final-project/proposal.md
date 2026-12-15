# CSC173 Deep Computer Vision Project Proposal

**Student:** Leonard John T. Corpuz, 2023-3411
**Date:** December 04, 2026

## 1. Project Title

**A Computer Vision-Based Approach for Estimating the Defect-Free
Surface Area of Pokémon Trading Cards Using Semantic Segmentation**

## 2. Problem Statement

Physical Pokémon Trading Cards can develop visible defects such as
scratches, whitening, creases, and surface wear that affect their
condition and usability for collectors and players. Manually inspecting
a card and estimating how much of its surface remains free from defects
can be subjective and time-consuming. This project proposes a computer
vision system that uses semantic segmentation to identify defective
regions on the front surface of Pokémon cards and estimate the
percentage of the visible card area that is defect-free. The system will
focus on measurable surface-area estimation rather than assigning
professional grading scores or determining a card's market value.

## 3. Objectives

-   Develop and train a deep computer vision model to segment Pokémon
    card surfaces into two classes: **defect-free** and **defective**.
-   Implement a complete training pipeline, including image
    preprocessing, annotation preparation, model training, validation,
    and evaluation.
-   Calculate the defect-free surface-area percentage from the predicted
    segmentation masks.
-   Evaluate segmentation performance using Intersection over Union
    (IoU), Dice score, precision, and recall, and evaluate
    area-estimation error using Mean Absolute Error (MAE) and Root Mean
    Squared Error (RMSE).

## 4. Dataset Plan

-   **Source:** [Pokémon TCG Grading
    Dataset](https://huggingface.co/datasets/jyesr/pokemon-tcg-grading)
    on Hugging Face; the repository reports more than 20,000
    high-resolution front- and back-side card scans. A manageable subset
    of front-side images will be selected for the project.
-   **Classes:** Two pixel-level classes within the card boundary:
    -   **Defect-free:** Visible card surface without an identifiable
        physical defect.
    -   **Defective:** Visible card surface affected by identifiable
        physical defects, such as scratches, whitening, creases, or
        wear.
-   **Acquisition:** Download selected images and their metadata from
    the public dataset. Candidate clean examples may be identified using
    the grading metadata, but grades will not be treated as pixel-level
    defect labels or proof that a card is completely defect-free. Images
    will be inspected and manually annotated to create binary
    segmentation masks. The dataset will be divided into training,
    validation, and test sets by physical card to prevent images of the
    same card from appearing in multiple splits.

## 5. Technical Approach

-   **Architecture sketch:** Card image → card boundary detection and
    perspective correction → image preprocessing → semantic segmentation
    model → binary defect mask → calculation of defect-free area
    percentage.
-   **Model:** U-Net as the initial segmentation model, with DeepLabV3+
    as a comparison if the available annotated data and training
    resources permit.
-   **Output calculation:**\
    Defect-Free Area (%) = (Defect-Free Pixels / Pixels Inside Card Boundary) * 100
-   **Framework:** Python with PyTorch.
-   **Evaluation:** Segmentation masks will be evaluated using IoU, Dice
    score, precision, and recall. The calculated defect-free area
    percentage will be compared with the percentage derived from
    manually annotated ground-truth masks using MAE and RMSE.
-   **Hardware:** Local machine with an NVIDIA GeForce RTX 3050 Laptop
    GPU (6 GB VRAM) and 8 GB RAM. Image resizing or patch-based training
    and small batch sizes will be considered to accommodate hardware
    limitations.

## 6. Expected Challenges & Mitigations

-   **Challenge:** The selected dataset provides card images and grading
    metadata, but does not provide the pixel-level defect masks required
    for semantic segmentation.\
    **Solution:** Manually annotate a selected subset of images and
    establish consistent annotation guidelines for identifying physical
    defects.
-   **Challenge:** Some defects may be very small, subtle, or difficult
    to distinguish from printed artwork, holographic effects,
    reflections, and image noise.\
    **Solution:** Use high-resolution images, define clear
    defect-labeling criteria, and exclude unclear regions from
    annotation when they cannot be judged reliably.
-   **Challenge:** Variations in lighting, reflections, image angle, and
    resolution may affect defect visibility and model predictions.\
    **Solution:** Apply suitable preprocessing and data augmentation,
    use card-boundary detection and perspective correction where
    feasible, and evaluate the model on images captured under varying
    conditions when available.
-   **Challenge:** The dataset may be too large for the available local
    hardware, while training on high-resolution images may exceed GPU
    memory.\
    **Solution:** Begin with a manageable subset, resize images or use
    image patches, and train with small batch sizes.
