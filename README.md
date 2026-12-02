# Forecasting Mangrove Vegetation Change from Multi-temporal Landsat Imagery with Pretrained CNNs and Vision Transformers

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![TensorFlow 2.16](https://img.shields.io/badge/TensorFlow-2.16-orange.svg)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code accompanying the manuscript *"Satellite-Based Forecasting of Mangrove Vegetation Change for Sustainable Coastal Ecosystem Monitoring: A Comparison of Pretrained CNN and Vision Transformer Models"* (under review).

The repository compares a pretrained CNN (**EfficientNetV2S**) and a pretrained Vision Transformer (**ViT-B/16**) for forecasting the direction of vegetation change in the Sundarbans, the world's largest contiguous mangrove forest, from multi-temporal Landsat NDVI imagery (2000-2024).

## Overview

We formulate vegetation monitoring as a spatiotemporal forecasting task: given three consecutive NDVI observations at times *t-2*, *t-1*, and *t*, predict the binary direction of vegetation change (decrease vs. increase) at time *t+1*. Pixels with near-stable change (|ΔNDVI| ≤ 0.05) are excluded to reduce label ambiguity. Both architectures are evaluated under identical conditions for image-level classification and pixel-level segmentation, and across forecast horizons from 16 days to 3 months.

### Key Findings

| Task | Metric | CNN (EfficientNetV2S) | ViT-B/16 |
|------|--------|----------------------|----------|
| Classification | Accuracy | **0.77** | 0.74 |
| Classification | Cohen's κ | **0.54** | 0.48 |
| Classification | mIoU | **0.62** | 0.58 |
| Segmentation | Accuracy | **0.93** | 0.90 |
| Segmentation | Cohen's κ | **0.86** | 0.80 |
| Segmentation | mIoU | **0.87** | 0.82 |

McNemar's test: the CNN's segmentation advantage is statistically significant (p < 0.001); the classification difference is not (p = 0.54).

### Prediction Horizon Analysis

| Horizon | CNN Accuracy | ViT Accuracy | CNN κ | ViT κ |
|---------|-------------|-------------|-------|-------|
| 16-day | **0.93** | 0.90 | 0.86 | 0.80 |
| 1-month | **0.92** | 0.89 | 0.82 | - |
| 2-month | **0.92** | 0.87 | 0.85 | - |
| 3-month | **0.92** | 0.86 | 0.85 | - |

The CNN's accuracy stays at 92-93% across horizons, while the ViT declines from 0.90 to 0.86. "-" indicates values not reported in the manuscript; they can be regenerated with the evaluation scripts below.

## Repository Structure

```
├── 02_data_preprocessing.py      # NDVI preprocessing with multi-horizon support
├── 03_vit_and_fair_comparison.py  # Model training (pretrained ViT + CNN)
├── 04_fig6_generation.py          # Spatial prediction maps across horizons
├── 04_generate_figures.py         # All publication figures (9 figures)
├── 07_fig_horizon_analysis.py     # Horizon analysis plots
├── processed/                     # Preprocessed NPZ data files
└── README.md
```

## Pipeline

```
Landsat 7+8 → NDVI + QA masking → Temporal smoothing → Temporal stacking [t-2, t-1, t]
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

- Python 3.9+ (required by TensorFlow 2.16)
- TensorFlow 2.16+
- NVIDIA GPU with CUDA (recommended)

### Setup

```bash
# Clone the repository
git clone https://github.com/jacobins3/vit_cnn_NDVI_forecasting.git
cd vit_cnn_NDVI_forecasting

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

The Sundarbans delta (21°30'-22°40'N, 88°05'-89°55'E), shared by Bangladesh and India, is the world's largest contiguous mangrove forest. Five Landsat WRS-2 scenes cover the study area:

| Scene (Path/Row) | Coverage |
|-------------------|----------|
| 136/044 | Western Sundarbans |
| 136/045 | Southwest coast |
| 137/045 | Eastern boundary |
| 138/044 | Central mangrove core |
| 138/045 | Southern coastline |

**Sensors:** Landsat 7 ETM+ (2000-2013) and Landsat 8 OLI (2013-2024), Collection 2 Level 2 surface reflectance, accessed via Google Earth Engine.

## Methodology

### Task Formulation

We define the task as temporal forecasting rather than post-hoc classification:

- **Input:** 3-channel image `[NDVI(t-2), NDVI(t-1), NDVI(t)]` at 224 x 224 pixels (NDVI exported at 90 m and resampled with bilinear interpolation)
- **Smoothing:** Per-pixel Savitzky-Golay filter (window = 7 observations, polynomial order = 2) applied before change computation
- **Target:** Binary change label at *t+1*
  - **Decrease:** NDVI(t+1) - NDVI(t) < -0.05
  - **Increase:** NDVI(t+1) - NDVI(t) > +0.05
- **Masked pixels:** |NDVI change| ≤ 0.05 or cloud-masked pixels are excluded from loss and evaluation
- **Samples:** ~1,175 temporal prediction pairs pooled across five scenes, with an 80/20 stratified train-test split

### Models

| Model | Backbone | Parameters | Pretrained On | Role |
|-------|----------|-----------|---------------|------|
| CNN | EfficientNetV2S | ~21M | ImageNet | CNN representative |
| ViT | ViT-B/16 | ~86M | ImageNet-21k | Transformer representative |

Both backbones are **frozen** during training (feature extraction only) to prevent overfitting on the ~1,175-sample dataset. Only the task-specific classification/segmentation heads are trained.

### Training Protocol

- **Optimizer:** Adam (lr = 1e-3)
- **Loss:** Categorical cross-entropy (classification) / Masked sparse categorical cross-entropy (segmentation)
- **Class balancing:** Sklearn balanced class weights
- **Early stopping:** Patience = 15, monitoring validation accuracy; learning rate halved after 5 epochs without improvement
- **Batch size:** 16 (classification), 4 (segmentation)
- **Data augmentation:** Random flip, rotation, zoom, Gaussian noise, applied equally to both models

### Evaluation Metrics

- Overall Accuracy (OA)
- Cohen's Kappa (κ)
- Mean Intersection-over-Union (mIoU)
- Per-class Precision, Recall, F1
- McNemar's test for statistical significance

## Limitations

- Experiments are conducted only in the Sundarbans; the results do not establish generalization to other mangrove regions.
- Reference labels are derived from Landsat NDVI differences, not independent field observations.
- Near-stable pixels are excluded, so reported accuracy reflects performance on clearer decrease/increase cases rather than full three-class vegetation dynamics.
- NDVI can saturate in dense canopies, and inputs are exported at 90 m, which may miss fine-scale creek-edge or canopy-gap changes.
- Backbones are frozen and a random 80/20 split is used; chronological or leave-one-scene-out validation would be a stricter test.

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

The manuscript is under review. If you use this code or methodology, please cite:

```bibtex
@unpublished{tesfaldet2026sundarbans,
  title={Pretrained Vision Foundation Architectures for Forecasting Mangrove
         Vegetation Change from Multi-temporal Landsat Imagery},
  author={Tesfaldet, Yacob T. and Fanous, Majdi and Chatrabgoun, Omid and
          Daneshkhah, Alireza},
  note={Manuscript under review},
  year={2026}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

- Landsat imagery courtesy of [USGS](https://www.usgs.gov/) via [Google Earth Engine](https://earthengine.google.com/)
- ViT-B/16 pretrained weights from [vit-keras](https://github.com/faustomorales/vit-keras)
- EfficientNetV2S pretrained weights from [TensorFlow/Keras Applications](https://keras.io/api/applications/)
