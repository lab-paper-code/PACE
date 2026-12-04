"""Reconstruct continuous ECG from whole-recording PPG: GRAFT windows joined by SUTURE.

Each recording goes through steps 2-6.5 of preprocessing/total_preprocessing.py,
and every clean span of at least L samples is reconstructed on its own.

    P2E_SHARD_ROOT=/path/to/shards \
    python reconstruct.py --checkpoint ../checkpoints/graft_sdb --epoch 50 \
        --split ../cache/split.json --out ../reconstructed

One .npz per recording, <OUT>/<dataset>/<recording_id>.npz
    ecg     (sum(length),) float32, the reconstructed spans back to back
    start   (S,) int64, first sample of each span on the 128 Hz grid
    length  (S,) int64, samples per span
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "graft"))
from load_model import generate_ecg_from_ppg, load_trained_model  # noqa: E402
from suture import DELTA_L, L, ppg_windows, suture  # noqa: E402
from total_preprocessing import bad_sample_mask, prepare_recording, score_channels  # noqa: E402


def clean_spans(bad):
    edges = np.diff(np.r_[0, (~bad).astype(np.int8), 0])
    return [(s, e) for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            if e - s >= L]


def reconstruct(model, p, device, batch_size):
    windows = ppg_windows(p)
    generated = [generate_ecg_from_ppg(*model, torch.from_numpy(windows[i:i + batch_size]),
                                       device)[:, 0].cpu().numpy()
                 for i in range(0, len(windows), batch_size)]
    return suture(np.concatenate(generated))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True, help="directory holding checkpoint_epoch*.pth")
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--split", required=True, help="split.json written by total_preprocessing.py")
    ap.add_argument("--fold", default="test", choices=("train", "test"))
    ap.add_argument("--datasets", default="ABC,CFS,MESA")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=5678)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model = load_trained_model(args.checkpoint, args.epoch, device=args.device)
    with open(args.split) as f:
        split = json.load(f)

    for dataset in (d.strip().upper() for d in args.datasets.split(",") if d.strip()):
        os.makedirs(os.path.join(args.out, dataset), exist_ok=True)
        for sid in split[dataset][args.fold]:
            ch = score_channels(prepare_recording(dataset, sid))
            p = ch["ppg"]["signal"]
            spans = clean_spans(bad_sample_mask(ch)["bad"])
            ecg = [reconstruct(model, p[s:e], args.device, args.batch_size) for s, e in spans]
            np.savez(os.path.join(args.out, dataset, f"{sid}.npz"),
                     ecg=np.concatenate(ecg) if ecg else np.empty(0, np.float32),
                     start=np.array([s + DELTA_L for s, _ in spans], dtype=np.int64),
                     length=np.array([len(x) for x in ecg], dtype=np.int64))
            print(f"{dataset}/{sid}: {len(spans)} spans, {sum(map(len, ecg)) / 128 / 3600:.2f} h",
                  flush=True)


if __name__ == "__main__":
    main()
