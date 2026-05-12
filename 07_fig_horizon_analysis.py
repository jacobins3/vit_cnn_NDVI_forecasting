"""
Usage:
    python 07_fig_horizon_analysis.py --output_dir ./figures
"""

import numpy as np
import os
import argparse
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'figure.dpi': 300, 'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

RESULTS = {
    '16-day': {
        'days': 16,
        'cnn_accuracy': 0.86,  'cnn_kappa': 0.70,  'cnn_mIoU': 0.74,  'cnn_f1': 0.86,
        'vit_accuracy': 0.82,  'vit_kappa': 0.63,  'vit_mIoU': 0.69,  'vit_f1': 0.82,
    },
    '1-month': {
        'days': 32,
        'cnn_accuracy': 0.90,  'cnn_kappa': 0.78,  'cnn_mIoU': 0.80,  'cnn_f1': 0.89,
        'vit_accuracy': 0.85,  'vit_kappa': 0.67,  'vit_mIoU': 0.72,  'vit_f1': 0.85,
    },
    '2-month': {
        'days': 64,
        'cnn_accuracy': 0.89,  'cnn_kappa': 0.78,  'cnn_mIoU': 0.80,  'cnn_f1': 0.89,
        'vit_accuracy': 0.85,  'vit_kappa': 0.70,  'vit_mIoU': 0.74,  'vit_f1': 0.85,
    },
    '3-month': {
        'days': 96,
        'cnn_accuracy': 0.89,  'cnn_kappa': 0.78,  'cnn_mIoU': 0.80,  'cnn_f1': 0.89,
        'vit_accuracy': 0.83,  'vit_kappa': 0.67,  'vit_mIoU': 0.72,  'vit_f1': 0.83,
    },
}

CNN_COLOR = '#2166ac'
VIT_COLOR = '#b2182b'

METRIC_COLORS = {
    'Accuracy': '#8ecae6',
    'Kappa':    '#bde0fe',
    'mIoU':     '#caffbf',
    'F1':       '#ffd6a5',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='./figures')
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    valid = {k: v for k, v in RESULTS.items() if v['cnn_accuracy'] > 0}
    if not valid:
        print("ERROR: All results are zero.")
        return

    names = list(valid.keys())
    days = [valid[h]['days'] for h in names]

    cnn_acc = [valid[h]['cnn_accuracy'] for h in names]
    vit_acc = [valid[h]['vit_accuracy'] for h in names]
    cnn_kap = [valid[h]['cnn_kappa'] for h in names]
    vit_kap = [valid[h]['vit_kappa'] for h in names]
    cnn_iou = [valid[h]['cnn_mIoU'] for h in names]
    vit_iou = [valid[h]['vit_mIoU'] for h in names]
    cnn_f1  = [valid[h]['cnn_f1'] for h in names]
    vit_f1  = [valid[h]['vit_f1'] for h in names]

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.30, wspace=0.28)

    cnn_style = dict(marker='o', color=CNN_COLOR, linewidth=2.5, markersize=10,
                     markerfacecolor='white', markeredgewidth=2.5,
                     label='CNN (EfficientNetV2S)')
    vit_style = dict(marker='s', color=VIT_COLOR, linewidth=2.5, markersize=10,
                     markerfacecolor='white', markeredgewidth=2.5,
                     label='ViT-B/16')

    # ─── Row 1: Line plots ───────────────────────────────────────────

    line_configs = [
        ('(a) Overall accuracy', 'Accuracy', cnn_acc, vit_acc),
        ("(b) Cohen's kappa", "Cohen's kappa", cnn_kap, vit_kap),
        ('(c) Mean IoU', 'Mean IoU', cnn_iou, vit_iou),
    ]

    for col, (label, ylabel, cnn_vals, vit_vals) in enumerate(line_configs):
        ax = fig.add_subplot(gs[0, col])

        ax.plot(days, cnn_vals, **cnn_style)
        ax.plot(days, vit_vals, **vit_style)

        for x, yc, yv in zip(days, cnn_vals, vit_vals):
            ax.annotate(f'{yc:.2f}', (x, yc), textcoords="offset points",
                        xytext=(0, 12), fontsize=9, color=CNN_COLOR,
                        ha='center', fontweight='bold')
            ax.annotate(f'{yv:.2f}', (x, yv), textcoords="offset points",
                        xytext=(0, -18), fontsize=9, color=VIT_COLOR,
                        ha='center', fontweight='bold')

        all_vals = cnn_vals + vit_vals
        y_min = max(0, min(all_vals) - 0.10)
        y_max = min(1.0, max(all_vals) + 0.08)
        ax.set_ylim(y_min, y_max)

        ax.set_xlabel('Prediction horizon (days)', fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xticks(days)
        ax.set_xticklabels(names)

        if col == 0:
            ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.4, linewidth=1)
            ax.text(days[0] - 2, 0.51, 'Random', fontsize=8, color='gray', alpha=0.6)

        ax.legend(loc='lower left', framealpha=0.95, edgecolor='#cccccc',
                  fancybox=True, fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', alpha=0.2, linewidth=0.5)

        ax.text(0.02, 0.97, label, transform=ax.transAxes,
                fontsize=13, va='top', ha='left')

    # ─── Row 2: Grouped bar chart ────────────────────────────────────
    ax_bar = fig.add_subplot(gs[1, :])

    x = np.arange(len(names))
    n_metrics = 4
    bar_width = 0.08
    group_gap = 0.06  # gap between CNN and ViT within each metric pair

    metrics_data = [
        ('Accuracy', cnn_acc, vit_acc),
        ('Kappa',    cnn_kap, vit_kap),
        ('mIoU',     cnn_iou, vit_iou),
        ('F1',       cnn_f1,  vit_f1),
    ]

    # Total width per horizon group: 4 metrics × (2 bars + gap) + spacing
    metric_spacing = bar_width * 2 + group_gap + 0.02

    for i, (metric_name, cnn_v, vit_v) in enumerate(metrics_data):
        base_offset = (i - 1.5) * metric_spacing
        color = METRIC_COLORS[metric_name]

        # CNN: solid fill
        bars_c = ax_bar.bar(x + base_offset - bar_width/2, cnn_v, bar_width,
                            color=color, edgecolor=CNN_COLOR, linewidth=1.2,
                            label=f'{metric_name} (CNN)' if i == 0 else '')

        # ViT: hatched fill to distinguish from CNN
        bars_v = ax_bar.bar(x + base_offset + bar_width/2 + group_gap/2, vit_v, bar_width,
                            color=color, edgecolor=VIT_COLOR, linewidth=1.2,
                            hatch='///',
                            label=f'{metric_name} (ViT)' if i == 0 else '')

        # Value labels
        for bar in bars_c:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                        f'{h:.2f}', ha='center', va='bottom',
                        fontsize=7, rotation=90, color='#333333')
        for bar in bars_v:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                        f'{h:.2f}', ha='center', va='bottom',
                        fontsize=7, rotation=90, color='#333333')

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(names, fontsize=12)
    ax_bar.set_xlabel('Prediction horizon', fontsize=12)
    ax_bar.set_ylabel('Score', fontsize=12)
    ax_bar.set_ylim(0, 1.08)
    ax_bar.spines['top'].set_visible(False)
    ax_bar.spines['right'].set_visible(False)
    ax_bar.grid(axis='y', alpha=0.2, linewidth=0.5)

    # Custom legend: model + metric colors
    legend_items = [
        mpatches.Patch(facecolor='#dddddd', edgecolor=CNN_COLOR, linewidth=1.5,
                       label='CNN (EfficientNetV2S)'),
        mpatches.Patch(facecolor='#dddddd', edgecolor=VIT_COLOR, linewidth=1.5,
                       hatch='///', label='ViT-B/16'),
        mpatches.Patch(facecolor='white', edgecolor='white', label=''),  # spacer
        mpatches.Patch(facecolor=METRIC_COLORS['Accuracy'], edgecolor='#666666',
                       linewidth=0.5, label='Accuracy'),
        mpatches.Patch(facecolor=METRIC_COLORS['Kappa'], edgecolor='#666666',
                       linewidth=0.5, label='Kappa'),
        mpatches.Patch(facecolor=METRIC_COLORS['mIoU'], edgecolor='#666666',
                       linewidth=0.5, label='mIoU'),
        mpatches.Patch(facecolor=METRIC_COLORS['F1'], edgecolor='#666666',
                       linewidth=0.5, label='F1'),
    ]

    ax_bar.legend(handles=legend_items, loc='upper right', framealpha=0.95,
                  edgecolor='#cccccc', fancybox=True, ncol=4, fontsize=10,
                  handlelength=1.5, handleheight=1.2)

    ax_bar.text(0.01, 0.97, '(d) All metrics comparison', transform=ax_bar.transAxes,
                fontsize=13, va='top', ha='left')

    plt.savefig(os.path.join(args.output_dir, 'fig_horizon_analysis.png'))
    plt.close()
    print(f"Saved: {os.path.join(args.output_dir, 'fig_horizon_analysis.png')}")

    # Summary table
    print(f"\n{'='*80}")
    print(f"  SEGMENTATION HORIZON ANALYSIS")
    print(f"{'='*80}")
    print(f"  {'Horizon':<10} | {'CNN Acc':>8} {'CNN k':>8} {'CNN mIoU':>9} | "
          f"{'ViT Acc':>8} {'ViT k':>8} {'ViT mIoU':>9} | {'Winner':>6}")
    print(f"  {'-'*78}")
    for h in names:
        r = valid[h]
        w = 'CNN' if r['cnn_accuracy'] > r['vit_accuracy'] else 'ViT'
        if abs(r['cnn_accuracy'] - r['vit_accuracy']) < 0.005:
            w = 'Tied'
        print(f"  {h:<10} | {r['cnn_accuracy']:>8.2f} {r['cnn_kappa']:>8.2f} "
              f"{r['cnn_mIoU']:>9.2f} | {r['vit_accuracy']:>8.2f} {r['vit_kappa']:>8.2f} "
              f"{r['vit_mIoU']:>9.2f} | {w:>6}")


if __name__ == '__main__':
    main()