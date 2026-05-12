"""

Usage:
    python 04_generate_figures.py --data_dir ./landsat_data --processed ./processed/scenes_combined_predict.npz --output_dir ./figures
"""

import numpy as np
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
import datetime
import argparse
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
import seaborn as sns

# ─── STYLE ────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.15,
    'axes.grid': False,
})

# Custom colormaps
NDVI_CMAP = LinearSegmentedColormap.from_list('ndvi', [
    '#8B4513', '#D2B48C', '#F5DEB3', '#FFFF00',
    '#ADFF2F', '#32CD32', '#006400',
])

CHANGE_CMAP = LinearSegmentedColormap.from_list('change', [
    '#d73027', '#fc8d59', '#fee08b', '#d9ef8b', '#91cf60', '#1a9850',
])

# Discrete colormap for binary change maps: 0=NoData(gray), 1=Decrease(red), 2=Increase(green)
BINARY_CMAP = ListedColormap(['#e0e0e0', '#d73027', '#1a9850'])
BINARY_NORM = BoundaryNorm([0, 0.5, 1.5, 2.5], BINARY_CMAP.N)

MODEL_COLORS = {'CNN': '#2166ac', 'ViT': '#b2182b'}


# ─── LEGEND HELPER ────────────────────────────────────────────────────────────

def make_change_legend(fig, loc='lower center', ncol=3, bbox=(0.5, -0.01)):
    """Consistent legend for change maps across all figures."""
    patches = [
        mpatches.Patch(facecolor='#e0e0e0', edgecolor='#999999', linewidth=0.5, label='No Data'),
        mpatches.Patch(facecolor='#d73027', edgecolor='#999999', linewidth=0.5, label='Decrease'),
        mpatches.Patch(facecolor='#1a9850', edgecolor='#999999', linewidth=0.5, label='Increase'),
    ]
    legend = fig.legend(handles=patches, loc=loc, ncol=ncol, fontsize=11,
                        frameon=True, fancybox=True, shadow=False,
                        edgecolor='#cccccc', framealpha=0.95,
                        bbox_to_anchor=bbox)
    return legend


# ─── TIF READING ──────────────────────────────────────────────────────────────

def read_tif(filepath):
    try:
        from osgeo import gdal
        ds = gdal.Open(str(filepath))
        if ds is None:
            return None, None
        arr = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
        nodata = ds.GetRasterBand(1).GetNoDataValue()
        ds = None
        return arr, nodata
    except ImportError:
        pass
    try:
        import rasterio
        with rasterio.open(str(filepath)) as src:
            return src.read(1).astype(np.float32), src.nodata
    except ImportError:
        pass
    from PIL import Image
    return np.array(Image.open(str(filepath))).astype(np.float32), None


def parse_date(filename):
    try:
        return datetime.datetime.strptime(
            Path(filename).stem.split('_')[-1], "%Y%m%d").date()
    except ValueError:
        return None


def parse_sensor(filename):
    for p in Path(filename).stem.split('_'):
        if p in ('L7', 'L8'):
            return p
    return 'unknown'


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: NDVI TEMPORAL TREND
# ═══════════════════════════════════════════════════════════════════════════════

def fig1_ndvi_temporal_trend(data_dir, output_dir, scenes):
    print("  Figure 1: NDVI temporal trend...")

    fig, axes = plt.subplots(len(scenes), 1, figsize=(14, 4 * len(scenes)),
                             sharex=True)
    if len(scenes) == 1:
        axes = [axes]

    for ax, scene_id in zip(axes, scenes):
        scene_dir = Path(data_dir) / f'scene_{scene_id}'
        tifs = sorted(scene_dir.glob('NDVI_*.tif'))
        if not tifs:
            continue

        dates, means, sensors = [], [], []
        for tif in tifs:
            date = parse_date(tif.name)
            sensor = parse_sensor(tif.name)
            if date is None:
                continue
            arr, nodata = read_tif(tif)
            if arr is None:
                continue
            valid = arr[(arr != (nodata or 0)) & (arr >= -1) & (arr <= 1) & (arr != 0)]
            if len(valid) < 100:
                continue
            dates.append(date)
            means.append(np.mean(valid))
            sensors.append(sensor)

        dates = np.array(dates)
        means = np.array(means)
        sensors = np.array(sensors)

        for sensor, color, marker in [('L7', '#2166ac', 'o'), ('L8', '#b2182b', 's')]:
            mask = sensors == sensor
            if mask.sum() > 0:
                ax.scatter(dates[mask], means[mask], c=color, s=15,
                           alpha=0.6, label=f'Landsat {sensor[-1]}', marker=marker,
                           edgecolors='none')

        if len(dates) > 10:
            sorted_idx = np.argsort(dates)
            means_s = means[sorted_idx]
            dates_s = dates[sorted_idx]
            window = min(20, len(means_s) // 3)
            if window > 2:
                trend = np.convolve(means_s, np.ones(window)/window, mode='valid')
                trend_dates = dates_s[window//2: window//2 + len(trend)]
                ax.plot(trend_dates, trend, 'k-', linewidth=2, alpha=0.8,
                        label=f'Trend (rolling {window})')

        ax.set_ylabel('Mean NDVI')
        ax.set_title(f'Scene {scene_id} — Vegetation Health (2000–2024)',
                     fontweight='bold')
        ax.legend(loc='upper right', framealpha=0.95, edgecolor='#cccccc',
                  fancybox=True)
        ax.set_ylim(-0.1, 0.6)
        ax.axhline(y=0.3, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[-1].set_xlabel('Year')
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'fig1_ndvi_temporal_trend.png'))
    plt.close()
    print(f"    Saved: fig1_ndvi_temporal_trend.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: SAMPLE NDVI IMAGES
# ═══════════════════════════════════════════════════════════════════════════════

def fig2_sample_ndvi_images(data_dir, output_dir, scene_id='138044'):
    print("  Figure 2: Sample NDVI images...")

    scene_dir = Path(data_dir) / f'scene_{scene_id}'
    tifs = sorted(scene_dir.glob('NDVI_*.tif'))
    if not tifs:
        return

    indices = np.linspace(0, len(tifs) - 1, 8, dtype=int)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes_flat = axes.flatten()

    im = None
    for ax, idx in zip(axes_flat, indices):
        tif = tifs[idx]
        date = parse_date(tif.name)
        sensor = parse_sensor(tif.name)
        arr, nodata = read_tif(tif)
        if arr is None:
            continue
        arr_d = np.where((arr != (nodata or 0)) & (arr >= -1) & (arr <= 1) & (arr != 0),
                         arr, np.nan)
        im = ax.imshow(arr_d, cmap=NDVI_CMAP, vmin=-0.2, vmax=0.8)
        ax.set_title(f'{date}\n({sensor})', fontsize=10)
        ax.axis('off')

    if im is not None:
        cbar = fig.colorbar(im, ax=axes_flat, shrink=0.8, aspect=40, fraction=0.02,
                            pad=0.04, location='right')
        cbar.set_label('NDVI', fontsize=11)

    fig.suptitle(f'NDVI Snapshots — Scene {scene_id} (2000–2024)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 0.92, 0.95])
    fig.savefig(os.path.join(output_dir, 'fig2_sample_ndvi_images.png'))
    plt.close()
    print(f"    Saved: fig2_sample_ndvi_images.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: CHANGE DISTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════════

def fig3_change_distribution(processed_file, output_dir):
    print("  Figure 3: Change distribution...")

    data = np.load(processed_file)
    y_seg = data['y_segmentation']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    valid_labels = y_seg[y_seg > 0].flatten()
    dec_pct = np.sum((valid_labels == 1) | (valid_labels == 2)) / len(valid_labels) * 100
    nc_pct = np.sum(valid_labels == 3) / len(valid_labels) * 100
    inc_pct = np.sum((valid_labels == 4) | (valid_labels == 5)) / len(valid_labels) * 100

    cats = ['Vegetation\nDecrease', 'No Change', 'Vegetation\nIncrease']
    vals = [dec_pct, nc_pct, inc_pct]
    colors = ['#d73027', '#fee08b', '#1a9850']

    bars = ax1.bar(cats, vals, color=colors, edgecolor='white', linewidth=2, width=0.55)
    for bar, val in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{val:.1f}%', ha='center', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Percentage of Valid Pixels (%)')
    ax1.set_title('(a) Land Cover Change Distribution', fontweight='bold')
    ax1.set_ylim(0, max(vals) * 1.25)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Per-image timeline
    n = y_seg.shape[0]
    dec_ts, inc_ts = [], []
    for i in range(n):
        v = y_seg[i][y_seg[i] > 0]
        if len(v) == 0:
            dec_ts.append(0); inc_ts.append(0)
            continue
        dec_ts.append(np.sum((v == 1) | (v == 2)) / len(v) * 100)
        inc_ts.append(np.sum((v == 4) | (v == 5)) / len(v) * 100)

    ax2.fill_between(range(n), dec_ts, alpha=0.3, color='#d73027')
    ax2.fill_between(range(n), inc_ts, alpha=0.3, color='#1a9850')
    ax2.plot(dec_ts, color='#d73027', linewidth=1.2, label='Decrease')
    ax2.plot(inc_ts, color='#1a9850', linewidth=1.2, label='Increase')
    ax2.set_xlabel('Time Step (chronological)')
    ax2.set_ylabel('% of Valid Pixels')
    ax2.set_title('(b) Temporal Variation per Image', fontweight='bold')
    ax2.legend(loc='upper right', framealpha=0.95, edgecolor='#cccccc',
               fancybox=True)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'fig3_change_distribution.png'))
    plt.close()
    print(f"    Saved: fig3_change_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def fig4_model_comparison(output_dir):
    print("  Figure 4: Model comparison...")

    results = {
        'Classification': {
            'CNN': {'Accuracy': 0.870, 'Kappa': 0.735, 'mIoU': 0.766, 'F1': 0.869},
            'ViT': {'Accuracy': 0.870, 'Kappa': 0.737, 'mIoU': 0.767, 'F1': 0.870},
        },
        'Segmentation': {
            'CNN': {'Accuracy': 0.839, 'Kappa': 0.677, 'mIoU': 0.722, 'F1': 0.839},
            'ViT': {'Accuracy': 0.872, 'Kappa': 0.745, 'mIoU': 0.773, 'F1': 0.873},
        }
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    metrics = ['Accuracy', 'Kappa', 'mIoU', 'F1']
    x = np.arange(len(metrics))
    w = 0.32

    for ax, (task, models) in zip(axes, results.items()):
        cnn_v = [models['CNN'][m] for m in metrics]
        vit_v = [models['ViT'][m] for m in metrics]

        b1 = ax.bar(x - w/2, cnn_v, w, label='CNN (EfficientNetV2S)',
                    color=MODEL_COLORS['CNN'], edgecolor='white', linewidth=1.2)
        b2 = ax.bar(x + w/2, vit_v, w, label='ViT-B/16',
                    color=MODEL_COLORS['ViT'], edgecolor='white', linewidth=1.2)

        for bars in [b1, b2]:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.012,
                        f'{h:.3f}', ha='center', va='bottom', fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1.0)
        ax.set_title(f'({"a" if task == "Classification" else "b"}) {task}',
                     fontweight='bold')
        ax.legend(loc='upper right', framealpha=0.95, edgecolor='#cccccc',
                  fancybox=True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylabel('Score')

    fig.suptitle('CNN vs Vision Transformer — Performance Comparison',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(output_dir, 'fig4_model_comparison.png'))
    plt.close()
    print(f"    Saved: fig4_model_comparison.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5: CONFUSION MATRICES
# ═══════════════════════════════════════════════════════════════════════════════

def fig5_confusion_matrices(output_dir):
    print("  Figure 5: Confusion matrices...")
    # NOTE: Replace these with actual values from your run
    cm_cnn = np.array([[52, 20], [17, 44]])
    cm_vit = np.array([[54, 18], [15, 46]])
    labels = ['Decrease', 'Increase']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, cm, title in zip(axes, [cm_cnn, cm_vit],
                              ['(a) CNN (EfficientNetV2S)', '(b) ViT-B/16']):
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        annot = np.array([[f'{cm[i,j]}\n({cm_pct[i,j]:.1f}%)'
                           for j in range(2)] for i in range(2)])

        sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', ax=ax,
                    xticklabels=labels, yticklabels=labels,
                    linewidths=2, linecolor='white',
                    cbar_kws={'label': 'Count', 'shrink': 0.8})
        ax.set_title(title, fontweight='bold', pad=12)
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')

    fig.suptitle('Classification Confusion Matrices', fontsize=14,
                 fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(output_dir, 'fig5_confusion_matrices.png'))
    plt.close()
    print(f"    Saved: fig5_confusion_matrices.png")
    print(f"    NOTE: Update CM values with actual results from your run!")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 6: SPATIAL PREDICTION MAPS (3-row: input, actual, predicted)
# ═══════════════════════════════════════════════════════════════════════════════

def fig6_spatial_predictions(processed_file, output_dir, results_dir='./results'):
    """
    3-row figure:
      Row 1: NDVI input at time t
      Row 2: Actual change (ground truth)
      Row 3: ViT predicted change
    """
    print("  Figure 6: Spatial prediction maps...")

    data = np.load(processed_file)
    X_seg = data['X_segmentation']
    y_seg = data['y_segmentation']

    # Remap to binary: 0=ignored, 1=Decrease, 2=Increase
    y_binary = np.zeros_like(y_seg)
    y_binary[(y_seg == 1) | (y_seg == 2)] = 1
    y_binary[(y_seg == 4) | (y_seg == 5)] = 2

    # Try to load model predictions
    pred_path = os.path.join(results_dir, 'seg_predictions.npz')
    has_predictions = os.path.exists(pred_path)

    if has_predictions:
        preds = np.load(pred_path)
        y_pred_vit = preds['y_pred_vit']
        y_pred_cnn = preds['y_pred_cnn']
        y_test = preds['y_test']
        X_test = preds['X_test']
        print(f"    Loaded predictions: {y_pred_vit.shape}")
        n_rows = 4  # input, actual, CNN pred, ViT pred
        row_labels = ['NDVI Input (t)', 'Actual Change\n(t → t+1)',
                      'CNN Predicted', 'ViT Predicted']
    else:
        print(f"    No predictions found at {pred_path}")
        print(f"    Showing input + actual only (run step 3 with --save_predictions)")
        X_test = X_seg
        y_test = y_binary
        n_rows = 2
        row_labels = ['NDVI Input (t)', 'Actual Change\n(t → t+1)']
        y_pred_vit = None
        y_pred_cnn = None

    # Pick 4 images with best valid coverage
    if has_predictions:
        valid_fracs = [(y_test[i] != -1).sum() / y_test[i].size
                       for i in range(len(y_test))]
    else:
        valid_fracs = [(y_test[i] > 0).sum() / y_test[i].size
                       for i in range(len(y_test))]
    best_idx = np.argsort(valid_fracs)[-4:]

    n_cols = 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4.2 * n_rows))

    for col, idx in enumerate(best_idx):
        # Row 1: NDVI input (last channel = most recent)
        ndvi = X_test[idx, :, :, -1]
        ndvi_d = np.where(ndvi != 0, ndvi, np.nan)
        axes[0, col].imshow(ndvi_d, cmap=NDVI_CMAP, vmin=-0.2, vmax=0.8)
        axes[0, col].set_title(f'Sample {idx}', fontsize=11, fontweight='bold')
        axes[0, col].axis('off')

        # Row 2: Actual change
        if has_predictions:
            # Remap test labels: -1→0(nodata), 0→1(decrease), 1→2(increase)
            actual = np.full_like(y_test[idx], 0)
            actual[y_test[idx] == 0] = 1  # Decrease
            actual[y_test[idx] == 1] = 2  # Increase
            actual[y_test[idx] == -1] = 0  # NoData
        else:
            actual = y_test[idx]

        axes[1, col].imshow(actual, cmap=BINARY_CMAP, norm=BINARY_NORM,
                           interpolation='nearest')
        axes[1, col].axis('off')

        # Row 3 & 4: Model predictions (if available)
        if has_predictions:
            for row_idx, (y_pred, model_name) in enumerate(
                    [(y_pred_cnn, 'CNN'), (y_pred_vit, 'ViT')], start=2):
                pred_display = np.full_like(y_pred[idx], 0)
                pred_display[y_pred[idx] == 0] = 1  # Decrease
                pred_display[y_pred[idx] == 1] = 2  # Increase
                # Mask where actual is nodata
                pred_display[y_test[idx] == -1] = 0
                axes[row_idx, col].imshow(pred_display, cmap=BINARY_CMAP,
                                          norm=BINARY_NORM, interpolation='nearest')
                axes[row_idx, col].axis('off')

    # Row labels on left side
    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label, fontsize=12, fontweight='bold',
                                rotation=0, labelpad=80, va='center')

    # Legend at bottom
    make_change_legend(fig, loc='lower center', ncol=3,
                       bbox=(0.5, -0.02 / n_rows))

    fig.suptitle('Spatial Distribution of Vegetation Change — Input, Actual & Predicted',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout(rect=[0.08, 0.03, 1, 0.97])
    fig.savefig(os.path.join(output_dir, 'fig6_spatial_predictions.png'))
    plt.close()
    print(f"    Saved: fig6_spatial_predictions.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 7: DECADAL CHANGE
# ═══════════════════════════════════════════════════════════════════════════════

def fig7_decadal_change(data_dir, output_dir, scene_id='138044'):
    print("  Figure 7: Decadal vegetation change...")

    scene_dir = Path(data_dir) / f'scene_{scene_id}'
    tifs = sorted(scene_dir.glob('NDVI_*.tif'))
    if not tifs:
        return

    decades = {'2000–2005': [], '2010–2015': [], '2020–2024': []}
    for tif in tifs:
        date = parse_date(tif.name)
        if date is None:
            continue
        y = date.year
        if 2000 <= y <= 2005:
            decades['2000–2005'].append(tif)
        elif 2010 <= y <= 2015:
            decades['2010–2015'].append(tif)
        elif 2020 <= y <= 2024:
            decades['2020–2024'].append(tif)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5),
                             gridspec_kw={'width_ratios': [1, 1, 1, 1.15]})

    mean_images = {}
    for ax, (decade, files) in zip(axes[:3], decades.items()):
        if not files:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes)
            ax.set_title(decade)
            ax.axis('off')
            continue

        arrays = []
        for f in files[:30]:
            arr, nodata = read_tif(f)
            if arr is not None:
                arr_c = np.where((arr != (nodata or 0)) & (arr >= -1) & (arr <= 1) & (arr != 0),
                                  arr, np.nan)
                arrays.append(arr_c)
        if not arrays:
            continue

        mean_ndvi = np.nanmean(np.stack(arrays), axis=0)
        mean_images[decade] = mean_ndvi

        im = ax.imshow(mean_ndvi, cmap=NDVI_CMAP, vmin=-0.1, vmax=0.7)
        ax.set_title(f'({chr(97 + list(decades.keys()).index(decade))}) {decade}',
                     fontweight='bold')
        ax.axis('off')
        valid = mean_ndvi[~np.isnan(mean_ndvi)]
        if len(valid) > 0:
            ax.text(0.03, 0.03, f'μ={np.mean(valid):.3f}',
                    transform=ax.transAxes, fontsize=10,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85))

    # Difference map: 2020s - 2000s
    if '2000–2005' in mean_images and '2020–2024' in mean_images:
        diff = mean_images['2020–2024'] - mean_images['2000–2005']
        im_d = axes[3].imshow(diff, cmap=CHANGE_CMAP, vmin=-0.3, vmax=0.3)
        axes[3].set_title('(d) Change\n2020s − 2000s', fontweight='bold')
        axes[3].axis('off')
        cbar = fig.colorbar(im_d, ax=axes[3], shrink=0.8, aspect=25)
        cbar.set_label('ΔNDVI', fontsize=11)

        valid_diff = diff[~np.isnan(diff)]
        if len(valid_diff) > 0:
            pct_dec = np.sum(valid_diff < -0.05) / len(valid_diff) * 100
            pct_inc = np.sum(valid_diff > 0.05) / len(valid_diff) * 100
            axes[3].text(0.03, 0.03,
                         f'↓{pct_dec:.0f}%  ↑{pct_inc:.0f}%',
                         transform=axes[3].transAxes, fontsize=10,
                         bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85))
    else:
        axes[3].axis('off')
        axes[3].text(0.5, 0.5, 'Insufficient data', ha='center', va='center',
                     transform=axes[3].transAxes)

    fig.suptitle(f'Decadal Vegetation Change — Scene {scene_id}, Sundarbans',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(output_dir, 'fig7_decadal_change.png'))
    plt.close()
    print(f"    Saved: fig7_decadal_change.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 8: METHODOLOGY FLOWCHART
# ═══════════════════════════════════════════════════════════════════════════════

def fig8_methodology_flowchart(output_dir):
    print("  Figure 8: Methodology flowchart...")

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6)
    ax.axis('off')

    boxes = [
        (0.3, 2.8, 2.4, 1.8, 'Landsat 7+8\nSurface\nReflectance\n(2000–2024)', '#e3f2fd'),
        (3.2, 2.8, 2.4, 1.8, 'NDVI\nComputation\n& Cloud\nMasking', '#e8f5e9'),
        (6.1, 2.8, 2.4, 1.8, 'Temporal\nStacking\n[t-2, t-1, t]\n(3 channels)', '#fff3e0'),
        (9.5, 3.8, 2.8, 1.6, 'Pretrained\nViT-B/16\n(ImageNet)', '#ffebee'),
        (9.5, 1.2, 2.8, 1.6, 'Pretrained\nEfficientNetV2S\n(ImageNet)', '#e8eaf6'),
        (13.3, 2.8, 2.4, 1.8, 'Binary Change\nPrediction\nDecrease vs\nIncrease', '#f3e5f5'),
    ]

    for x, y, w, h, text, color in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h,
                                        boxstyle='round,pad=0.2',
                                        facecolor=color, edgecolor='#555555',
                                        linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=9.5, fontweight='bold', linespacing=1.3)

    ap = dict(arrowstyle='->', color='#555555', lw=2)
    ax.annotate('', xy=(3.2, 3.7), xytext=(2.7, 3.7), arrowprops=ap)
    ax.annotate('', xy=(6.1, 3.7), xytext=(5.6, 3.7), arrowprops=ap)
    ax.annotate('', xy=(9.5, 4.6), xytext=(8.5, 3.9), arrowprops=ap)
    ax.annotate('', xy=(9.5, 2.0), xytext=(8.5, 3.5), arrowprops=ap)
    ax.annotate('', xy=(13.3, 4.2), xytext=(12.3, 4.6), arrowprops=ap)
    ax.annotate('', xy=(13.3, 3.2), xytext=(12.3, 2.0), arrowprops=ap)

    ax.text(9.2, 3.5, 'Fair\nComparison', fontsize=9, ha='center',
            style='italic', color='#888888')

    ax.text(8, 5.6, 'Spatio-Temporal Change Prediction Pipeline',
            fontsize=15, fontweight='bold', ha='center')

    fig.savefig(os.path.join(output_dir, 'fig8_methodology_flowchart.png'))
    plt.close()
    print(f"    Saved: fig8_methodology_flowchart.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 9: ENVIRONMENTAL IMPACT SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def fig9_environmental_summary(data_dir, output_dir, scenes):
    print("  Figure 9: Environmental summary...")

    fig = plt.figure(figsize=(14, 9))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    # (a) Annual mean NDVI trend
    ax1 = fig.add_subplot(gs[0, :])
    all_yearly = {}
    for scene_id in scenes:
        scene_dir = Path(data_dir) / f'scene_{scene_id}'
        for tif in sorted(scene_dir.glob('NDVI_*.tif')):
            date = parse_date(tif.name)
            if date is None:
                continue
            arr, nodata = read_tif(tif)
            if arr is None:
                continue
            valid = arr[(arr != (nodata or 0)) & (arr >= -1) & (arr <= 1) & (arr != 0)]
            if len(valid) < 100:
                continue
            yr = date.year
            if yr not in all_yearly:
                all_yearly[yr] = []
            all_yearly[yr].append(np.mean(valid))

    if all_yearly:
        years = sorted(all_yearly.keys())
        means = [np.mean(all_yearly[y]) for y in years]
        stds = [np.std(all_yearly[y]) for y in years]

        ax1.fill_between(years, np.array(means) - np.array(stds),
                         np.array(means) + np.array(stds),
                         alpha=0.15, color='#2d6a4f')
        ax1.plot(years, means, 'o-', color='#2d6a4f', linewidth=2.5,
                 markersize=7, markerfacecolor='white', markeredgewidth=2,
                 label='Annual Mean NDVI (±1σ)')

        z = np.polyfit(years, means, 1)
        p = np.poly1d(z)
        ax1.plot(years, p(years), '--', color='#d73027', linewidth=2,
                 label=f'Linear trend: {z[0]:+.5f} NDVI/yr')

        ax1.set_xlabel('Year')
        ax1.set_ylabel('Mean NDVI')
        ax1.set_title('(a) Annual Vegetation Health — All Scenes', fontweight='bold')
        ax1.legend(loc='upper right', framealpha=0.95, edgecolor='#cccccc',
                   fancybox=True)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        direction = "declining" if z[0] < 0 else "stable/improving"
        ax1.text(0.02, 0.06,
                 f'Vegetation is {direction}\n({abs(z[0]*10):.4f} NDVI per decade)',
                 transform=ax1.transAxes, fontsize=10, style='italic',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#ffffcc', alpha=0.9))

    # (b) Sensor coverage
    ax2 = fig.add_subplot(gs[1, 0])
    for i, scene_id in enumerate(scenes):
        scene_dir = Path(data_dir) / f'scene_{scene_id}'
        for sensor, color in [('L7', '#2166ac'), ('L8', '#b2182b')]:
            tifs = sorted(scene_dir.glob(f'NDVI_{sensor}_*.tif'))
            dates = [parse_date(t.name) for t in tifs]
            dates = [d for d in dates if d is not None]
            if dates:
                y_pos = i + (0.12 if sensor == 'L8' else -0.12)
                ax2.scatter(dates, [y_pos]*len(dates), c=color, s=8, alpha=0.5)

    ax2.set_yticks(range(len(scenes)))
    ax2.set_yticklabels([f'{s}' for s in scenes], fontsize=10)
    ax2.set_xlabel('Year')
    ax2.set_title('(b) Data Availability by Scene', fontweight='bold')
    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=c,
               markersize=8, label=f'Landsat {n}')
               for n, c in [('7', '#2166ac'), ('8', '#b2182b')]]
    ax2.legend(handles=handles, loc='upper left', framealpha=0.95,
               edgecolor='#cccccc', fancybox=True, fontsize=9)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # (c) Per-scene recent vegetation
    ax3 = fig.add_subplot(gs[1, 1])
    scene_stats = []
    for scene_id in scenes:
        scene_dir = Path(data_dir) / f'scene_{scene_id}'
        tifs = sorted(scene_dir.glob('NDVI_*.tif'))
        all_m = []
        for tif in tifs[-30:]:
            arr, nodata = read_tif(tif)
            if arr is None:
                continue
            valid = arr[(arr != (nodata or 0)) & (arr >= -1) & (arr <= 1) & (arr != 0)]
            if len(valid) > 100:
                all_m.append(np.mean(valid))
        if all_m:
            scene_stats.append((scene_id, np.mean(all_m), np.std(all_m)))

    if scene_stats:
        ids, means, stds = zip(*scene_stats)
        colors = ['#2d6a4f', '#52b788', '#95d5b2'][:len(ids)]
        bars = ax3.bar(ids, means, yerr=stds, color=colors,
                       edgecolor='white', linewidth=1.5, capsize=6, width=0.5)
        ax3.set_ylabel('Mean NDVI')
        ax3.set_title('(c) Recent Vegetation by Scene (2020s)', fontweight='bold')
        ax3.set_xlabel('Scene ID')
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
        for bar, m in zip(bars, means):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                     f'{m:.3f}', ha='center', fontsize=11, fontweight='bold')

    fig.suptitle('Environmental Analysis — Sundarbans Mangrove Forest',
                 fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(output_dir, 'fig9_environmental_summary.png'))
    plt.close()
    print(f"    Saved: fig9_environmental_summary.png")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Generate publication figures')
    parser.add_argument('--data_dir', type=str, default='./landsat_data')
    parser.add_argument('--processed', type=str,
                        default='./processed/scenes_combined_predict.npz')
    parser.add_argument('--results_dir', type=str, default='./results',
                        help='Directory with seg_predictions.npz from step 3')
    parser.add_argument('--output_dir', type=str, default='./figures')
    parser.add_argument('--scenes', nargs='+', default=['138044', '138045', '137045'])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Generating Publication Figures (v2)")
    print(f"{'='*60}\n")

    generators = [
        ('Fig 1', lambda: fig1_ndvi_temporal_trend(args.data_dir, args.output_dir, args.scenes)),
        ('Fig 2', lambda: fig2_sample_ndvi_images(args.data_dir, args.output_dir, args.scenes[0])),
        ('Fig 3', lambda: fig3_change_distribution(args.processed, args.output_dir)),
        ('Fig 4', lambda: fig4_model_comparison(args.output_dir)),
        ('Fig 5', lambda: fig5_confusion_matrices(args.output_dir)),
        ('Fig 6', lambda: fig6_spatial_predictions(args.processed, args.output_dir, args.results_dir)),
        ('Fig 7', lambda: fig7_decadal_change(args.data_dir, args.output_dir, args.scenes[0])),
        ('Fig 8', lambda: fig8_methodology_flowchart(args.output_dir)),
        ('Fig 9', lambda: fig9_environmental_summary(args.data_dir, args.output_dir, args.scenes)),
    ]

    for name, gen in generators:
        try:
            gen()
        except Exception as e:
            print(f"    ERROR in {name}: {e}")

    print(f"\n{'='*60}")
    print(f"  All figures saved to: {os.path.abspath(args.output_dir)}")
    print(f"{'='*60}")
    for f in sorted(Path(args.output_dir).glob('fig*')):
        print(f"  {f.name:<45} ({f.stat().st_size/1024:.0f} KB)")


if __name__ == '__main__':
    main()
