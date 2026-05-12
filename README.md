# Spatio-Temporal Prediction of Vegetation Change in the Sundarbans

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow 2.16](https://img.shields.io/badge/TensorFlow-2.16-orange.svg)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Predicting mangrove vegetation change in the Sundarbans using **pretrained Vision Transformers (ViT-B/16)** and **EfficientNetV2S** with multi-temporal Landsat NDVI imagery (2000–2024).

## Overview

This repository provides the complete pipeline for forecasting vegetation change (decrease vs. increase) in the Sundarbans mangrove forest — the world's largest contiguous mangrove ecosystem. Unlike prior work that classifies pre-computed spectral indices (a trivially solvable task), we formulate the problem as **genuine temporal forecasting**: given three consecutive NDVI observations at times *t−2*, *t−1*, and *t*, predict the binary vegetation change at time *t+1*.

### Key Findings

| Task | Metric | CNN (EfficientNetV2S) | ViT-B/16 |
|------|--------|----------------------|----------|
| Classification | Accuracy | 0.86 | **0.90** |
| Classification | Cohen's κ | 0.70 | **0.78** |
| Segmentation | Accuracy | **0.86** | 0.82 |
| Segmentation | mIoU | **0.74** | 0.69 |

### Prediction Horizon Analysis

The model maintains strong performance across forecast distances from 16 days to 3 months:

| Horizon | CNN Accuracy | ViT Accuracy | CNN κ | ViT κ |
|---------|-------------|-------------|-------|-------|
| 16-day | 0.86 | 0.82 | 0.70 | 0.63 |
| 1-month | **0.90** | 0.85 | **0.78** | 0.67 |
| 2-month | 0.89 | 0.85 | 0.78 | 0.70 |
| 3-month | 0.89 | 0.83 | 0.78 | 0.67 |

## Repository Structure

```
├── 02_data_preprocessing.py      # NDVI preprocessing with multi-horizon support
├── 03_vit_and_fair_comparison.py  # Model training (pretrained ViT + CNN)
├── 04_fig6_generation.py          # Spatial prediction maps across horizons
├── 04_generate_figures.py         # All publication figures (9 figures)
├── 07_fig_horizon_analysis.py     # Horizon analysis plots
├── figures/                       # Generated figures
├── processed/                     # Preprocessed NPZ data files
└── README.md
```

## Pipeline

```
Landsat 7+8 → NDVI + QA masking → Temporal stacking [t-2, t-1, t]
    → Binary change labelling (Decrease vs Increase)
        → Pretrained CNN (EfficientNetV2S) ──┐
        → Pretrained ViT-B/16 ───────────────┤→ Evaluation (OA, κ, mIoU, McNemar)
                                              └→ Horizon analysis (16d → 3mo)
```

### Step 1: Data Preprocessing

Reads Landsat NDVI GeoTIFFs, computes temporal change labels, and builds 3-channel input stacks.

```bash
# 16-day forecast
python 02_data_preprocessing.py \
    --data_dir ./landsat_data \
    --scenes 138044 138045 137045 136044 136045 \
    --horizon 16day

# 1-month forecast
python 02_data_preprocessing.py \
    --data_dir ./landsat_data \
    --scenes 138044 138045 137045 136044 136045 \
    --horizon 1month
```

**Supported horizons:** `16day`, `1month`, `2month`, `3month`

**Output:** `./processed/scenes_combined_predict_{horizon}.npz`

### Step 2: Model Training & Evaluation

Trains pretrained ViT-B/16 and EfficientNetV2S on identical data splits with frozen backbones.

```bash
# Classification + Segmentation
python 03_vit_and_fair_comparison.py \
    --data ./processed/scenes_combined_predict_16day.npz \
    --binary \
    --task both \
    --output_dir ./results_16day
```

**Arguments:**
| Argument | Description |
|----------|-------------|
| `--data` | Path to preprocessed NPZ file |
| `--binary` | Use binary task (Decrease vs Increase) |
| `--task` | `classification`, `segmentation`, or `both` |
| `--output_dir` | Directory for results and predictions |

### Step 3: Generate Figures

```bash
# All publication figures
python 04_generate_figures.py \
    --data_dir ./landsat_data \
    --processed ./processed/scenes_combined_predict_16day.npz \
    --results_dir ./results_16day \
    --output_dir ./figures \
    --scenes 138045 138044 137045 136044 136045

# Spatial prediction maps across all 4 horizons
python 04_fig6_generation.py \
    --results_16day ./results_16day \
    --results_1month ./results_1month \
    --results_2month ./results_2month \
    --results_3month ./results_3month \
    --output_dir ./figures

# Horizon analysis (line plots + grouped bar chart)
python 07_fig_horizon_analysis.py --output_dir ./figures
```

## Installation

### Requirements

- Python 3.8+
- TensorFlow 2.16+
- NVIDIA GPU with CUDA (recommended)

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/sundarbans-vegetation-prediction.git
cd sundarbans-vegetation-prediction

# Create conda environment
conda create -n sundarbans python=3.10
conda activate sundarbans

# Install dependencies
pip install tensorflow==2.16.1
pip install numpy==1.26.4
pip install scikit-learn scikit-image matplotlib seaborn scipy
pip install rasterio
pip install vit-keras
pip install opencv-python-headless

# Verify GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Data Download

NDVI imagery is downloaded from Google Earth Engine. Requires a [GEE account](https://earthengine.google.com/signup/).

```bash
pip install earthengine-api geemap
earthengine authenticate
```

## Study Area

The Sundarbans delta (21°30'–22°40'N, 88°05'–89°55'E), shared by Bangladesh and India, is the world's largest contiguous mangrove forest. Five Landsat WRS-2 scenes cover the study area:

| Scene (Path/Row) | Coverage |
|-------------------|----------|
| 136/044 | Western Sundarbans |
| 136/045 | Southwest coast |
| 137/045 | Eastern boundary |
| 138/044 | Central mangrove core |
| 138/045 | Southern coastline |

**Sensors:** Landsat 7 ETM+ (2000–2013) and Landsat 8 OLI (2013–2024)

## Methodology

### Task Formulation

We define the task as temporal forecasting rather than post-hoc classification:

- **Input:** 3-channel image `[NDVI(t-2), NDVI(t-1), NDVI(t)]` at 224 x 224 pixels
- **Target:** Binary change label at *t+1*
  - **Decrease:** NDVI(t+1) - NDVI(t) < -0.05
  - **Increase:** NDVI(t+1) - NDVI(t) > +0.05
- **Masked pixels:** |NDVI change| <= 0.05 or cloud-masked pixels are excluded from loss and evaluation

### Models

| Model | Backbone | Parameters | Pretrained On | Role |
|-------|----------|-----------|---------------|------|
| CNN | EfficientNetV2S | ~21M | ImageNet | Baseline |
| ViT | ViT-B/16 | ~86M | ImageNet-21k | Proposed |

Both backbones are **frozen** during training (feature extraction only) to prevent overfitting on the ~1,100-sample dataset. Only the task-specific classification/segmentation heads are trained.

### Training Protocol

- **Optimizer:** Adam (lr = 1e-3)
- **Loss:** Categorical cross-entropy (classification) / Masked sparse categorical cross-entropy (segmentation)
- **Class balancing:** Sklearn balanced class weights
- **Early stopping:** Patience = 15, monitoring validation accuracy
- **Batch size:** 16 (classification), 4 (segmentation)
- **Data augmentation:** Random flip, rotation, zoom, Gaussian noise (CNN only)

### Evaluation Metrics

- Overall Accuracy (OA)
- Cohen's Kappa (k)
- Mean Intersection-over-Union (mIoU)
- Per-class Precision, Recall, F1
- McNemar's test for statistical significance

## Figures Generated

| Figure | Description | Script |
|--------|-------------|--------|
| NDVI temporal trend | 24-year vegetation health across all scenes | `04_generate_figures.py` |
| Sample NDVI images | Representative snapshots (2000–2024) | `04_generate_figures.py` |
| Change distribution | Decrease vs Increase class balance | `04_generate_figures.py` |
| Model comparison | CNN vs ViT performance bar charts | `04_generate_figures.py` |
| Confusion matrices | Classification confusion matrices | `04_generate_figures.py` |
| Spatial predictions | Input, actual, CNN pred, ViT pred across horizons | `04_fig6_generation.py` |
| Decadal change | Vegetation change (2000s vs 2010s vs 2020s) | `04_generate_figures.py` |
| Methodology flowchart | Pipeline diagram | `04_generate_figures.py` |
| Environmental summary | Annual trends, data coverage, per-scene analysis | `04_generate_figures.py` |
| Horizon analysis | Accuracy degradation across forecast distances | `07_fig_horizon_analysis.py` |

## Quick Start

```bash
# 1. Preprocess (assuming Landsat data is in ./landsat_data/)
python 02_data_preprocessing.py --scenes 138044 138045 137045 136044 136045 --horizon 16day

# 2. Train and evaluate
python 03_vit_and_fair_comparison.py \
    --data ./processed/scenes_combined_predict_16day.npz \
    --binary --task both --output_dir ./results_16day

# 3. Generate all figures
python 04_generate_figures.py --output_dir ./figures
python 04_fig6_generation.py --output_dir ./figures
python 07_fig_horizon_analysis.py --output_dir ./figures
```

## Citation

If you use this code or methodology, please cite:

```bibtex
@article{sundarbans2025,
  title={Spatio-temporal prediction of vegetation change in the Sundarbans 
         mangrove forest using pretrained Vision Transformers and 
         multi-temporal Landsat NDVI},
  author={[Author Names]},
  journal={[Journal Name]},
  year={2025}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Acknowledgments

- Landsat imagery courtesy of [USGS](https://www.usgs.gov/) via [Google Earth Engine](https://earthengine.google.com/)
- ViT-B/16 pretrained weights from [vit-keras](https://github.com/faustomorales/vit-keras)
- EfficientNetV2S pretrained weights from [TensorFlow/Keras Applications](https://keras.io/api/applications/)
