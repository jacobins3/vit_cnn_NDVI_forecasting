"""
Usage:
    # 16-day forecast (default)
    python 02_improved_preprocessing.py --scenes 138044 138045 137045 136044 136045 --horizon 16day

    # 1-month forecast
    python 02_improved_preprocessing.py --scenes 138044 138045 137045 136044 136045 --horizon 1month
    
    # 2-month forecast
    python 02_improved_preprocessing.py --scenes 138044 138045 137045 136044 136045 --horizon 2month

    # 3-month forecast
    python 02_improved_preprocessing.py --scenes 138044 138045 137045 136044 136045 --horizon 3month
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

np.random.seed(42)

# ─── HORIZON CONFIGURATIONS ──────────────────────────────────────────────────

HORIZON_CONFIG = {
    '16day':  {'target': 16,  'min': 10,  'max': 25,  'label': '16-day'},
    '1month': {'target': 32,  'min': 25,  'max': 45,  'label': '1-month'},
    '2month': {'target': 64,  'min': 32,  'max': 77,  'label': '2-month'},
    '3month': {'target': 96,  'min': 48,  'max': 109,  'label': '2-month'},
}

# ─── TIF READING ──────────────────────────────────────────────────────────────

def read_tif(filepath):
    try:
        from osgeo import gdal
        ds = gdal.Open(str(filepath))
        if ds is None:
            return None, None
        band = ds.GetRasterBand(1)
        arr = band.ReadAsArray().astype(np.float32)
        nodata = band.GetNoDataValue()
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
        if p in ('L4', 'L5', 'L7', 'L8'):
            return p
    return 'unknown'


def create_validity_mask(arr, nodata=0.0):
    mask = (arr != nodata) & (~np.isnan(arr))
    mask &= (arr >= -1.0) & (arr <= 1.0)
    return mask


# ─── NDVI READING ────────────────────────────────────────────────────────────

def read_ndvi_from_tifs(scene_dir, img_size=224, min_valid_fraction=0.05):
    from skimage.transform import resize as sk_resize

    all_data = []
    skipped = 0
    tif_files = sorted(Path(scene_dir).glob('NDVI_*.tif'))
    if not tif_files:
        print(f"  No TIFs found in {scene_dir}")
        return []

    print(f"  Reading {len(tif_files)} TIF files...")

    for tif_path in tif_files:
        date = parse_date(tif_path.name)
        sensor = parse_sensor(tif_path.name)
        if date is None:
            continue

        arr, nodata = read_tif(tif_path)
        if arr is None:
            continue

        valid = create_validity_mask(arr, nodata if nodata is not None else 0.0)
        if valid.sum() / valid.size < min_valid_fraction:
            skipped += 1
            continue

        arr_clean = np.where(valid, arr, 0.0).astype(np.float32)
        if arr_clean.shape[0] != img_size or arr_clean.shape[1] != img_size:
            arr_clean = sk_resize(arr_clean, (img_size, img_size),
                                  preserve_range=True, anti_aliasing=True).astype(np.float32)
            valid = sk_resize(valid.astype(float), (img_size, img_size),
                              preserve_range=True, anti_aliasing=False) >= 0.5

        all_data.append((date, sensor, arr_clean, valid))

    all_data.sort(key=lambda x: x[0])
    if skipped > 0:
        print(f"  Skipped {skipped} sparse images (<{min_valid_fraction*100:.0f}% valid)")
    if all_data:
        print(f"  Kept {len(all_data)} images: {all_data[0][0]} to {all_data[-1][0]}")
        avg = np.mean([d[3].sum() / d[3].size for d in all_data])
        print(f"  Avg valid fraction: {avg*100:.1f}%")
    return all_data


def categorize_ndvi_change(ndvi_change, valid_mask):
    labels = np.full_like(ndvi_change, 3, dtype=np.int32)
    labels[(ndvi_change >= -1.0) & (ndvi_change < -0.5)] = 1
    labels[(ndvi_change >= -0.5) & (ndvi_change < -0.05)] = 2
    labels[(ndvi_change > 0.05) & (ndvi_change <= 0.5)] = 4
    labels[(ndvi_change > 0.5) & (ndvi_change <= 1.0)] = 5
    labels[~valid_mask] = 0
    return labels


# ─── BUILD TEMPORAL PREDICTION PAIRS ─────────────────────────────────────────

def build_temporal_prediction_pairs(ndvi_data, n_past=3, max_gap_days=365,
                                     target_horizon_days=16,
                                     min_horizon_days=10,
                                     max_horizon_days=25):
    """
    Build prediction pairs with configurable forecast horizon.

    For each time t, finds the closest future image within
    [min_horizon_days, max_horizon_days] of the target horizon.

    Input:  [NDVI(t-2), NDVI(t-1), NDVI(t)]
    Target: change from NDVI(t) to NDVI(t+horizon)
    """
    pairs = []
    skipped_gap = 0
    skipped_no_future = 0
    gaps_used = []

    for i in range(n_past - 1, len(ndvi_data)):
        past_indices = list(range(i - n_past + 1, i + 1))
        date_t = ndvi_data[i][0]

        # Check past window gaps are reasonable
        past_ok = True
        for k in range(len(past_indices) - 1):
            g = (ndvi_data[past_indices[k+1]][0] - ndvi_data[past_indices[k]][0]).days
            if g > max_gap_days:
                past_ok = False
                break
        if not past_ok:
            skipped_gap += 1
            continue

        # Find the best future image within the horizon window
        best_future = None
        best_diff = float('inf')
        best_gap = None

        for j in range(i + 1, len(ndvi_data)):
            gap = (ndvi_data[j][0] - date_t).days
            if gap < min_horizon_days:
                continue
            if gap > max_horizon_days:
                break
            diff = abs(gap - target_horizon_days)
            if diff < best_diff:
                best_diff = diff
                best_future = j
                best_gap = gap

        if best_future is None:
            skipped_no_future += 1
            continue

        date_next = ndvi_data[best_future][0]

        # Stack past NDVI snapshots: (H, W, n_past)
        past_ndvis = [ndvi_data[idx][2] for idx in past_indices]
        past_masks = [ndvi_data[idx][3] for idx in past_indices]
        ndvi_stack = np.stack(past_ndvis, axis=-1).astype(np.float32)

        # Joint validity across all past + future
        next_mask = ndvi_data[best_future][3]
        joint_valid = next_mask.copy()
        for m in past_masks:
            joint_valid &= m

        if joint_valid.sum() / joint_valid.size < 0.05:
            continue

        # Compute change t to t+horizon
        ndvi_t = ndvi_data[i][2]
        ndvi_next = ndvi_data[best_future][2]
        ndvi_change = np.where(joint_valid, ndvi_next - ndvi_t, 0.0)
        label = categorize_ndvi_change(ndvi_change, joint_valid)

        pairs.append({
            'dates_past': [ndvi_data[idx][0] for idx in past_indices],
            'date_next': date_next,
            'ndvi_stack': ndvi_stack,
            'label': label,
            'valid_mask': joint_valid,
            'actual_gap_days': best_gap,
        })
        gaps_used.append(best_gap)

    if skipped_gap > 0:
        print(f"  Skipped {skipped_gap} pairs (past gaps > {max_gap_days} days)")
    if skipped_no_future > 0:
        print(f"  Skipped {skipped_no_future} pairs (no future image in "
              f"{min_horizon_days}-{max_horizon_days} day window)")
    if gaps_used:
        print(f"  Built {len(pairs)} prediction pairs "
              f"(mean gap: {np.mean(gaps_used):.0f} days, "
              f"range: {min(gaps_used)}-{max(gaps_used)} days)")
    else:
        print(f"  No valid prediction pairs found")
    return pairs


# ─── DATA PREPARATION ────────────────────────────────────────────────────────

def prepare_classification_data(pairs):
    X, y = [], []
    for p in pairs:
        X.append(p['ndvi_stack'])
        lbl = p['label'][(p['label'] != 0) & (p['label'] != 3)]
        if len(lbl) > 50:
            values, counts = np.unique(lbl, return_counts=True)
            dominant = int(values[np.argmax(counts)])
        else:
            dominant = 3
        y.append(dominant)
    return np.array(X), np.array(y)


def prepare_segmentation_data(pairs):
    X, y = [], []
    for p in pairs:
        X.append(p['ndvi_stack'])
        y.append(p['label'].astype(np.int32))
    return np.array(X), np.array(y)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Preprocess Sundarbans NDVI with TEMPORAL CONTEXT',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # 16-day forecast (default)
    python 02_improved_preprocessing.py --scenes 138044 138045 137045 136044 136045 --horizon 16day

    # 1-month forecast
    python 02_improved_preprocessing.py --scenes 138044 138045 137045 136044 136045 --horizon 1month
        """)
    parser.add_argument('--data_dir', type=str, default='./landsat_data')
    parser.add_argument('--output_dir', type=str, default='./processed')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--scenes', nargs='+', default=None)
    parser.add_argument('--n_past', type=int, default=3)
    parser.add_argument('--min_valid_fraction', type=float, default=0.05)
    parser.add_argument('--max_gap_days', type=int, default=365)
    parser.add_argument('--horizon', type=str, default='16day',
                        choices=['16day', '1month', '2month', '3month'],
                        help='Prediction horizon: 16day or 1month')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    hcfg = HORIZON_CONFIG[args.horizon]

    if args.scenes is None:
        scene_dirs = sorted(Path(args.data_dir).glob('scene_*'))
        args.scenes = [d.name.replace('scene_', '') for d in scene_dirs]
        print(f"Auto-detected scenes: {args.scenes}")
    if not args.scenes:
        print(f"ERROR: No scenes in {args.data_dir}")
        return

    print(f"\n{'='*60}")
    print(f"  Spatio-Temporal NDVI Preprocessing")
    print(f"  Horizon:         {hcfg['label']} (~{hcfg['target']} days)")
    print(f"  Horizon window:  {hcfg['min']}-{hcfg['max']} days")
    print(f"  Input channels:  {args.n_past} past NDVI snapshots")
    print(f"{'='*60}")

    class_names = {0:'NoData', 1:'HighDec', 2:'Decrease', 3:'NoChange',
                   4:'Increase', 5:'HighInc'}

    all_X_cls, all_y_cls, all_X_seg, all_y_seg = [], [], [], []
    any_saved = False

    for scene_id in args.scenes:
        print(f"\n{'='*60}")
        print(f"Processing Scene {scene_id} (horizon: {hcfg['label']})")
        print(f"{'='*60}")

        scene_dir = Path(args.data_dir) / f'scene_{scene_id}'
        if not scene_dir.exists():
            print(f"  Directory not found: {scene_dir}")
            continue

        ndvi_data = read_ndvi_from_tifs(scene_dir, img_size=args.img_size,
                                         min_valid_fraction=args.min_valid_fraction)
        if not ndvi_data:
            print(f"  No usable data -- SKIPPED")
            continue

        pairs = build_temporal_prediction_pairs(
            ndvi_data, n_past=args.n_past, max_gap_days=args.max_gap_days,
            target_horizon_days=hcfg['target'],
            min_horizon_days=hcfg['min'],
            max_horizon_days=hcfg['max'])
        if not pairs:
            print(f"  No valid prediction samples -- SKIPPED")
            continue

        # Classification
        print(f"\n  Preparing classification data...")
        X_cls, y_cls = prepare_classification_data(pairs)
        print(f"  Classification: X={X_cls.shape}, y={y_cls.shape}")
        unique, counts = np.unique(y_cls, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"    {class_names[int(u)]:10s}: {c:4d} ({100*c/len(y_cls):.1f}%)")

        # Segmentation
        print(f"\n  Preparing segmentation data...")
        X_seg, y_seg = prepare_segmentation_data(pairs)
        print(f"  Segmentation: X={X_seg.shape}, y={y_seg.shape}")
        pix_u, pix_c = np.unique(y_seg, return_counts=True)
        total = pix_c.sum()
        for u, c in zip(pix_u, pix_c):
            print(f"    {class_names[int(u)]:10s}: {c:>12,d} ({100*c/total:.2f}%)")
        non_nd = pix_c[pix_u != 0].sum()
        print(f"  Valid (non-NoData): {non_nd:,} ({100*non_nd/total:.1f}%)")

        # Save per-scene with horizon in filename
        outfile = os.path.join(args.output_dir,
                               f'scene_{scene_id}_predict_{args.horizon}.npz')
        np.savez_compressed(outfile,
                            X_classification=X_cls, y_classification=y_cls,
                            X_segmentation=X_seg, y_segmentation=y_seg,
                            n_past=args.n_past, horizon=args.horizon)
        size_mb = os.path.getsize(outfile) / 1048576
        print(f"\n  Saved: {outfile} ({size_mb:.1f} MB)")
        any_saved = True

        all_X_cls.append(X_cls)
        all_y_cls.append(y_cls)
        all_X_seg.append(X_seg)
        all_y_seg.append(y_seg)

    # Save combined
    if len(all_X_cls) > 1:
        print(f"\n{'='*60}")
        print(f"  Saving combined dataset ({hcfg['label']} horizon)")
        print(f"{'='*60}")

        X_cls = np.concatenate(all_X_cls, axis=0)
        y_cls = np.concatenate(all_y_cls, axis=0)
        X_seg = np.concatenate(all_X_seg, axis=0)
        y_seg = np.concatenate(all_y_seg, axis=0)

        combined = os.path.join(args.output_dir,
                                f'scenes_combined_predict_{args.horizon}.npz')
        np.savez_compressed(combined,
                            X_classification=X_cls, y_classification=y_cls,
                            X_segmentation=X_seg, y_segmentation=y_seg,
                            n_past=args.n_past, horizon=args.horizon)
        size_mb = os.path.getsize(combined) / 1048576
        print(f"  Combined: X_cls={X_cls.shape}, X_seg={X_seg.shape}")
        print(f"  Saved: {combined} ({size_mb:.1f} MB)")

    print(f"\n{'='*60}")
    if any_saved:
        print(f"Done. Output: {os.path.abspath(args.output_dir)}")
        print(f"\nNext step:")
        print(f"  python 03_vit_and_fair_comparison.py "
              f"--data {args.output_dir}/scenes_combined_predict_{args.horizon}.npz "
              f"--binary --task both --output_dir ./results_{args.horizon}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
