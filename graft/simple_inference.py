"""Generate a few example windows and plot PPG / real ECG / generated ECG.

Windows are grouped by how much of them falls inside an annotated event, so
the figure shows the model on normal, mixed and disease-dominated input rather
than on whatever happens to come first in the test set.

    python simple_inference.py \
        --checkpoint ./checkpoints/graft_sdb --epoch 50 \
        --data-dir ./data/sdb --out ./figures
"""

import argparse
import os

import torch
import matplotlib.pyplot as plt
import numpy as np
from load_model import load_trained_model, generate_ecg_from_ppg
from data import get_datasets, extract_r_peaks
from torch.utils.data import DataLoader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="directory holding checkpoint_epoch*.pth")
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--data-dir", required=True, help="dataset directory")
    ap.add_argument("--out", default="./figures", help="where the PNGs are written")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-windows", type=int, default=1000, help="how many test windows to scan")
    ap.add_argument("--per-group", type=int, default=5, help="windows to save per group")
    ap.add_argument("--disease-threshold", type=float, default=70.0,
                    help="percent of the window inside an event, above which it counts as disease")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    graft, cond_net1, cond_net2, cond_net3, cond_net4 = load_trained_model(
        checkpoint_path=args.checkpoint,
        epoch=args.epoch,
        device=args.device,
        num_heads=8,
        nT=10
    )

    _, dataset_test = get_datasets(data_dir=args.data_dir)
    test_dataloader = DataLoader(dataset_test, batch_size=1, shuffle=False)
    print(f"test windows: {len(dataset_test)}")

    saved = {"normal": 0, "mixed": 0, "disease": 0}

    for i, (y_ecg, x_ppg, masking_array) in enumerate(test_dataloader):
        if all(v >= args.per_group for v in saved.values()):
            break
        if i >= args.max_windows:
            print(f"scanned {args.max_windows} windows, stopping")
            break

        masking_np = masking_array.numpy()[0, 0]
        disease_mask = (masking_np >= 2).astype(np.float32)          # 2, 3
        roi_mask = ((masking_np == 1) | (masking_np == 3)).astype(np.float32)  # 1, 3
        disease_ratio = disease_mask.sum() / len(disease_mask) * 100

        if disease_ratio == 0:
            group = "normal"
        elif disease_ratio < args.disease_threshold:
            group = "mixed"
        else:
            group = "disease"

        if saved[group] >= args.per_group:
            continue

        generated_ecg = generate_ecg_from_ppg(
            graft, cond_net1, cond_net2, cond_net3, cond_net4, x_ppg, args.device
        )

        save_path = os.path.join(args.out, f"window_{i+1}_{group}.png")
        save_comparison_plot(
            x_ppg.numpy()[0, 0],
            y_ecg.numpy()[0, 0],
            generated_ecg.cpu().numpy()[0, 0],
            disease_mask=disease_mask,
            roi_mask=roi_mask,
            save_path=save_path,
        )
        saved[group] += 1
        print(f"[{group}] window {i+1}, event coverage {disease_ratio:.1f}% -> {save_path}")

    print(f"saved: {saved}")


def save_comparison_plot(ppg, original_ecg, generated_ecg,
                         disease_mask=None, roi_mask=None, save_path="comparison.png"):
    """Plot PPG, real ECG and generated ECG on a shared time axis.

    The event and ROI regions are shaded, and R-peaks detected on the real ECG
    are marked, so a displaced or attenuated complex inside an event is visible
    directly rather than only in the aggregate error.

    Args:
        ppg: 1-D PPG window.
        original_ecg: 1-D real ECG window.
        generated_ecg: 1-D generated ECG window.
        disease_mask: binary event mask, or None.
        roi_mask: binary QRS mask, or None.
        save_path: output PNG path.
    """
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))

    try:
        r_peaks = extract_r_peaks(original_ecg, fs=128)
    except Exception as e:
        print(f"  R-peak detection failed: {e}")
        r_peaks = np.array([])

    def plot_signal_with_annotations(ax, signal, color, title, show_r_peaks=False):
        ax.plot(signal, color=color, linewidth=1, label='Signal', zorder=3)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylabel('Amplitude', fontsize=12)
        ax.grid(True, alpha=0.3, zorder=1)

        legend_elements = []

        if show_r_peaks and len(r_peaks) > 0:
            valid_r_peaks = r_peaks[r_peaks < len(signal)]
            ax.scatter(valid_r_peaks, signal[valid_r_peaks], color='red', s=50, zorder=4,
                       marker='o', edgecolors='darkred', linewidths=1.5, label='R-peaks')
            legend_elements.append(plt.Line2D([0], [0], marker='o', color='w',
                                              markerfacecolor='red', markeredgecolor='darkred',
                                              markersize=8, label=f'R-peaks ({len(valid_r_peaks)})'))

        if disease_mask is not None and len(disease_mask) > 0:
            binary = (disease_mask > 0.5).astype(int)
            diff = np.diff(np.concatenate(([0], binary, [0])))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            for idx, (start, end) in enumerate(zip(starts, ends)):
                ax.axvspan(start, end, alpha=0.3, color='red', zorder=2,
                           label='Clinical event' if idx == 0 else "")
            if len(starts) > 0:
                legend_elements.append(plt.Rectangle((0, 0), 1, 1, fc='red', alpha=0.3,
                                                     label='Clinical event'))

        if roi_mask is not None and len(roi_mask) > 0:
            binary = (roi_mask > 0.5).astype(int)
            diff = np.diff(np.concatenate(([0], binary, [0])))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            for idx, (start, end) in enumerate(zip(starts, ends)):
                ax.axvspan(start, end, alpha=0.15, color='blue', zorder=2,
                           label='ROI (QRS)' if idx == 0 else "")
            if len(starts) > 0:
                legend_elements.append(plt.Rectangle((0, 0), 1, 1, fc='blue', alpha=0.15,
                                                     label='ROI (QRS)'))

        if legend_elements:
            ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    plot_signal_with_annotations(axes[0], ppg, 'b', 'Input PPG', show_r_peaks=False)
    plot_signal_with_annotations(axes[1], original_ecg, 'g', 'Real ECG', show_r_peaks=True)
    plot_signal_with_annotations(axes[2], generated_ecg, 'r', 'Generated ECG', show_r_peaks=False)
    axes[2].set_xlabel('Time (samples)', fontsize=12)

    title_parts = []
    if disease_mask is not None and len(disease_mask) > 0:
        ratio = (disease_mask > 0.5).sum() / len(disease_mask) * 100
        n_events = len(np.where(np.diff(np.concatenate(([0], (disease_mask > 0.5).astype(int), [0]))) == 1)[0])
        title_parts.append(f'Clinical events: {n_events} ({ratio:.1f}%)' if n_events > 0
                           else 'No clinical event')

    if roi_mask is not None and len(roi_mask) > 0:
        ratio = (roi_mask > 0.5).sum() / len(roi_mask) * 100
        n_roi = len(np.where(np.diff(np.concatenate(([0], (roi_mask > 0.5).astype(int), [0]))) == 1)[0])
        title_parts.append(f'QRS complexes: {n_roi} ({ratio:.1f}%)')

    if title_parts:
        fig.suptitle(' | '.join(title_parts), fontsize=16, fontweight='bold', y=0.995)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    main()
