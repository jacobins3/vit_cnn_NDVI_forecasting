"""
Usage:
    python 04_fig6_fixed.py --results_16day ./results_16day --results_1month ./results_1month --output_dir ./figures
"""

import numpy as np
import os
import datetime
import argparse
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches

NDVI_CMAP = LinearSegmentedColormap.from_list('ndvi', [
    '#8B4513', '#D2B48C', '#F5DEB3', '#FFFF00',
    '#ADFF2F', '#32CD32', '#006400',
])
BINARY_CMAP = ListedColormap(['#e0e0e0', '#d73027', '#1a9850'])
BINARY_NORM = BoundaryNorm([0, 0.5, 1.5, 2.5], BINARY_CMAP.N)

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'figure.dpi': 300, 'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def parse_date(filename):
    try:
        return datetime.datetime.strptime(
            Path(filename).stem.split('_')[-1], "%Y%m%d").date()
    except ValueError:
        return None


def reconstruct_dates(data_dir, scenes, n_past=3, max_gap_days=365,
                      target_days=16, min_days=10, max_days=25):
    """Reconstruct dates for a specific horizon."""
    all_dates = []
    for scene_id in scenes:
        scene_dir = Path(data_dir) / f'scene_{scene_id}'
        if not scene_dir.exists():
            continue
        tifs = sorted(scene_dir.glob('NDVI_*.tif'))
        scene_dates = []
        for tif in tifs:
            d = parse_date(tif.name)
            if d is not None and tif.stat().st_size > 5000:
                scene_dates.append(d)
        scene_dates.sort()

        for i in range(n_past - 1, len(scene_dates)):
            past_indices = list(range(i - n_past + 1, i + 1))
            date_t = scene_dates[i]

            # Check past gaps
            past_ok = True
            for k in range(len(past_indices) - 1):
                if (scene_dates[past_indices[k+1]] - scene_dates[past_indices[k]]).days > max_gap_days:
                    past_ok = False
                    break
            if not past_ok:
                continue

            # Find best future
            best_future_date = None
            best_diff = float('inf')
            for j in range(i + 1, len(scene_dates)):
                gap = (scene_dates[j] - date_t).days
                if gap < min_days:
                    continue
                if gap > max_days:
                    break
                diff = abs(gap - target_days)
                if diff < best_diff:
                    best_diff = diff
                    best_future_date = scene_dates[j]

            if best_future_date is not None:
                all_dates.append((date_t, best_future_date))

    return all_dates


def make_display(y, y_ref=None):
    """Convert binary labels to display: 0=NoData(gray), 1=Decrease(red), 2=Increase(green)."""
    display = np.full_like(y, 0, dtype=int)
    display[y == 0] = 1  # Decrease
    display[y == 1] = 2  # Increase
    if y_ref is not None:
        display[y_ref == -1] = 0  # Mask NoData
    return display


def pick_best_samples(y_te, n=2):
    """Pick samples with best valid coverage and mixed classes."""
    scores = []
    for i in range(len(y_te)):
        valid = (y_te[i] == 0) | (y_te[i] == 1)
        n_valid = valid.sum()
        if n_valid < 100:
            scores.append(-1)
            continue
        n_dec = (y_te[i] == 0).sum()
        n_inc = (y_te[i] == 1).sum()
        balance = min(n_dec, n_inc) / max(n_dec, n_inc) if max(n_dec, n_inc) > 0 else 0
        scores.append((n_valid / y_te[i].size) * (0.3 + 0.7 * balance))
    return np.argsort(scores)[-n:]


def load_predictions(results_dir):
    """Load saved predictions from a results directory."""
    pred_path = os.path.join(results_dir, 'seg_predictions.npz')
    if not os.path.exists(pred_path):
        return None
    preds = np.load(pred_path)
    return {
        'X_test': preds['X_test'],
        'y_test': preds['y_test'],
        'y_pred_cnn': preds['y_pred_cnn'],
        'y_pred_vit': preds['y_pred_vit'],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='./landsat_data')
    parser.add_argument('--processed_16day', type=str,
                        default='./processed/scenes_combined_predict_16day.npz')
    parser.add_argument('--processed_1month', type=str,
                        default='./processed/scenes_combined_predict_1month.npz')
    parser.add_argument('--results_16day', type=str, default='./results_16day')
    parser.add_argument('--results_1month', type=str, default='./results_1month')
    parser.add_argument('--output_dir', type=str, default='./figures')
    parser.add_argument('--scenes', nargs='+',
                        default=['138044', '138045', '137045', '136044', '136045'])
    parser.add_argument('--n_past', type=int, default=3)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load predictions for both horizons
    horizons = {}

    pred_16 = load_predictions(args.results_16day)
    if pred_16 is not None:
        horizons['16-day'] = pred_16
        print(f"Loaded 16-day predictions: {pred_16['X_test'].shape[0]} test images")
    else:
        print(f"WARNING: No 16-day predictions found at {args.results_16day}/seg_predictions.npz")

    pred_1m = load_predictions(args.results_1month)
    if pred_1m is not None:
        horizons['1-month'] = pred_1m
        print(f"Loaded 1-month predictions: {pred_1m['X_test'].shape[0]} test images")
    else:
        print(f"WARNING: No 1-month predictions found at {args.results_1month}/seg_predictions.npz")

    if not horizons:
        print("ERROR: No prediction files found. Run step 3 for both horizons first.")
        return

    # Reconstruct dates for each horizon
    dates_16day = reconstruct_dates(args.data_dir, args.scenes, n_past=args.n_past,
                                     target_days=16, min_days=10, max_days=25)
    dates_1month = reconstruct_dates(args.data_dir, args.scenes, n_past=args.n_past,
                                      target_days=32, min_days=25, max_days=45)

    # Get test indices for date mapping
    from sklearn.model_selection import train_test_split

    horizon_dates = {'16-day': dates_16day, '1-month': dates_1month}
    horizon_processed = {'16-day': args.processed_16day, '1-month': args.processed_1month}

    test_date_maps = {}
    for hname in horizons:
        proc_path = horizon_processed[hname]
        if os.path.exists(proc_path):
            data = np.load(proc_path)
            n_total = len(data['X_segmentation'])
            indices = np.arange(n_total)
            _, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
            test_idx = sorted(test_idx)
            dates_list = horizon_dates[hname]
            tdates = []
            for idx in test_idx:
                if idx < len(dates_list):
                    tdates.append(dates_list[idx])
                else:
                    tdates.append((None, None))
            test_date_maps[hname] = tdates

    # ─── BUILD THE FIGURE ─────────────────────────────────────────────
    n_samples_per_horizon = 2
    n_cols = n_samples_per_horizon * len(horizons)
    n_rows = 4  # NDVI input, Actual, CNN, ViT

    row_labels = [
        'NDVI Input\n(time t)',
        'Actual Change\n(ground truth)',
        'CNN Prediction\n(EfficientNetV2S)',
        'ViT Prediction\n(ViT-B/16)',
    ]

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4.2 * n_rows))

    col = 0
    for hname, pdata in horizons.items():
        X_te = pdata['X_test']
        y_te = pdata['y_test']
        yp_cnn = pdata['y_pred_cnn']
        yp_vit = pdata['y_pred_vit']

        best_idx = pick_best_samples(y_te, n=n_samples_per_horizon)
        tdates = test_date_maps.get(hname, [])

        for sample_pos in best_idx:
            # Column title with dates
            if sample_pos < len(tdates) and tdates[sample_pos][0] is not None:
                date_from = tdates[sample_pos][0].strftime('%Y-%m-%d')
                date_to = tdates[sample_pos][1].strftime('%Y-%m-%d')
                gap = (tdates[sample_pos][1] - tdates[sample_pos][0]).days
                col_title = f'{hname} forecast\nInput: {date_from}\nPredict: {date_to} ({gap}d)'
            else:
                col_title = f'{hname} forecast\nSample {sample_pos}'

            # Row 0: NDVI input
            ndvi = X_te[sample_pos, :, :, -1]
            ndvi_d = np.where(ndvi != 0, ndvi, np.nan)
            axes[0, col].imshow(ndvi_d, cmap=NDVI_CMAP, vmin=-0.2, vmax=0.8)
            axes[0, col].set_title(col_title, fontsize=10, fontweight='bold')
            axes[0, col].axis('off')

            # Row 1: Actual change
            actual = make_display(y_te[sample_pos])
            actual[y_te[sample_pos] == -1] = 0
            axes[1, col].imshow(actual, cmap=BINARY_CMAP, norm=BINARY_NORM,
                               interpolation='nearest')
            axes[1, col].axis('off')

            # Row 2: CNN prediction
            cnn_d = make_display(yp_cnn[sample_pos], y_ref=y_te[sample_pos])
            axes[2, col].imshow(cnn_d, cmap=BINARY_CMAP, norm=BINARY_NORM,
                               interpolation='nearest')
            axes[2, col].axis('off')

            # Row 3: ViT prediction
            vit_d = make_display(yp_vit[sample_pos], y_ref=y_te[sample_pos])
            axes[3, col].imshow(vit_d, cmap=BINARY_CMAP, norm=BINARY_NORM,
                               interpolation='nearest')
            axes[3, col].axis('off')

            col += 1

    # Add vertical separator between horizons
    if len(horizons) == 2:
        mid = n_samples_per_horizon
        for row in range(n_rows):
            axes[row, mid].spines['left'].set_visible(True)
            axes[row, mid].spines['left'].set_color('#999999')
            axes[row, mid].spines['left'].set_linewidth(2)

    # Row labels
    for row in range(n_rows):
        axes[row, 0].text(
            -0.15, 0.5, row_labels[row],
            transform=axes[row, 0].transAxes,
            fontsize=12, fontweight='bold',
            ha='right', va='center', rotation=90,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='#cccccc', alpha=0.9))

    # Legend
    patches = [
        mpatches.Patch(facecolor='#e0e0e0', edgecolor='#999999', linewidth=0.8,
                       label='No Data'),
        mpatches.Patch(facecolor='#d73027', edgecolor='#999999', linewidth=0.8,
                       label='Decrease'),
        mpatches.Patch(facecolor='#1a9850', edgecolor='#999999', linewidth=0.8,
                       label='Increase'),
    ]
    fig.legend(handles=patches, loc='lower center', ncol=3, fontsize=12,
               frameon=True, fancybox=True, edgecolor='#cccccc', framealpha=0.95,
               bbox_to_anchor=(0.5, 0.005))

    fig.suptitle('Vegetation Change Prediction: 16-day vs 1-month Forecast\n'
                 'NDVI Input, Ground Truth & Model Predictions',
                 fontsize=15, fontweight='bold', y=0.99)

    plt.tight_layout(rect=[0.06, 0.04, 1, 0.96])
    outpath = os.path.join(args.output_dir, 'fig6_spatial_predictions.png')
    fig.savefig(outpath)
    plt.close()
    print(f"\nSaved: {outpath}")

    # Print sample info
    print("\nSamples shown:")
    col = 0
    for hname, pdata in horizons.items():
        y_te = pdata['y_test']
        yp_vit = pdata['y_pred_vit']
        yp_cnn = pdata['y_pred_cnn']
        best_idx = pick_best_samples(y_te, n=n_samples_per_horizon)
        tdates = test_date_maps.get(hname, [])
        for pos in best_idx:
            valid = (y_te[pos] == 0) | (y_te[pos] == 1)
            n_valid = valid.sum()
            cnn_acc = ((yp_cnn[pos] == y_te[pos]) & valid).sum() / n_valid if n_valid > 0 else 0
            vit_acc = ((yp_vit[pos] == y_te[pos]) & valid).sum() / n_valid if n_valid > 0 else 0
            if pos < len(tdates) and tdates[pos][0] is not None:
                dstr = f"{tdates[pos][0]} -> {tdates[pos][1]}"
            else:
                dstr = "unknown"
            print(f"  Col {col+1} ({hname}): {dstr}  CNN={cnn_acc:.3f}  ViT={vit_acc:.3f}")
            col += 1


if __name__ == '__main__':
    main()
