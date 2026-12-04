"""Assemble the preprocessing cache into the arrays the model reads. (step 2 of 2)

total_preprocessing.py writes one .npz per recording, holding the 4 s windows,
each window's start time, the event annotations and the beats detected on the
continuous signal. This script turns those caches into six arrays per split and
builds the four-region mask along the way.

    0 non-disease non-ROI    2 disease non-ROI
    1 non-disease ROI        3 disease ROI

The mask is built with the functions in graft/data.py, so training and
preprocessing cannot drift apart.

R-peaks are read from the cache rather than detected again. Detecting them per
window would miss the beats at both edges of a 4 s segment.

Every surviving window is kept. The paper's experiments additionally subsample
the windows; that selection is not part of the method and is not included here.

Outputs, for split in {train, test}
    ecg_{split}_4sec.npy          (N, 512) float32 in [-1, 1]
    ppg_{split}_4sec.npy          (N, 512) float32 in [-1, 1]
    masking_{split}_4sec.npy      (N, 512) int8 in {0, 1, 2, 3}
    window_start_times_{split}_4sec.npy  (N,) float32, seconds from recording start
    patient_ids_{split}_4sec.npy  (N,) <U32
    dataset_ids_{split}_4sec.npy  (N,) <U32

Equal index means equal time across all of them. The split comes from the
cache's split.json, which is by patient, so no window of one patient can
appear in two folds.

Usage
    python build_dataset.py --cache /path/to/cache --out /path/to/dataset
    python build_dataset.py --cache CACHE --out OUT --datasets MESA --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "graft"))
from data import (create_apnea_array, create_masking_array,  # noqa: E402
                  create_roi_array, detect_q_s_points)

TARGET_FS = 128
WINDOW_SEC = 4
WINDOW_SIZE = TARGET_FS * WINDOW_SEC


def build_masks(ecg_windows, window_times, beats, starts, durations):
    """Four-region mask for every window of one recording.

    Args:
        ecg_windows: (n_windows, WINDOW_SIZE) float array.
        window_times: (n_windows,) start time of each window, in seconds.
        beats: R-peak indices into the *continuous* signal.
        starts: event start times, in seconds.
        durations: event durations, in seconds.

    Returns:
        (n_windows, WINDOW_SIZE) int8 array with values in {0, 1, 2, 3}.
    """
    n_win, size = ecg_windows.shape
    out = np.zeros((n_win, size), dtype=np.int8)
    beats = np.sort(np.asarray(beats, dtype=int))
    events = [{"start_s": float(s), "duration_s": float(d)}
              for s, d in zip(starts, durations)]

    for i in range(n_win):
        t0 = float(window_times[i])
        # Cut the continuous beat list down to this window, in local indices.
        offset = int(round(t0 * TARGET_FS))
        lo, hi = np.searchsorted(beats, [offset, offset + size])
        local = beats[lo:hi] - offset

        roi = np.zeros(size)
        if len(local):
            q, s = detect_q_s_points(ecg_windows[i], local, fs=TARGET_FS)
            roi = create_roi_array((size,), local, q, s)

        disease = create_apnea_array((size,), events, t0,
                                     window_duration=WINDOW_SEC, fs=TARGET_FS)
        out[i] = create_masking_array(roi, disease).astype(np.int8)
    return out


def event_array(d, name):
    """Read an event array, accepting the older `apnea_*` key names."""
    for key in (f"disease_{name}", f"apnea_{name}"):
        if key in d:
            return np.asarray(d[key], dtype=np.float64)
    raise KeyError(f"neither disease_{name} nor apnea_{name} in the cache")


def load_one(args):
    """One recording: read its cache and build the mask."""
    dataset, sid, cache_root = args
    try:
        with np.load(os.path.join(cache_root, dataset, f"{sid}.npz")) as d:
            ecg = np.asarray(d["ecg"], dtype=np.float32)
            ppg = np.asarray(d["ppg"], dtype=np.float32)
            times = np.asarray(d["window_times"], dtype=np.float32)
            beats = np.asarray(d["beats_ecg"], dtype=np.int64)
            starts = event_array(d, "start_s")
            durs = event_array(d, "duration_s")

        if len(ecg) == 0:
            return dict(dataset=dataset, sid=sid, error="no window in cache")

        masking = build_masks(ecg, times, beats, starts, durs)
        return dict(dataset=dataset, sid=sid, error=None,
                    ecg=ecg, ppg=ppg, masking=masking, times=times)
    except Exception:                                    # noqa: BLE001
        return dict(dataset=dataset, sid=sid,
                    error=traceback.format_exc(limit=3))


def build_split(split_name, recordings, cache_root, out_dir, workers):
    """Build and write one split. `recordings` is a list of (dataset, sid)."""
    print(f"\n[{split_name}] {len(recordings)} recordings")
    tasks = [(ds, sid, cache_root) for ds, sid in recordings]

    parts = []
    with ProcessPoolExecutor(workers) as ex:
        futures = [ex.submit(load_one, t) for t in tasks]
        for done, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            if r["error"]:
                print(f"  ! {r['dataset']}/{r['sid']}: "
                      f"{str(r['error']).splitlines()[-1]}")
            else:
                parts.append(r)
            if done % 25 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)}", flush=True)

    if not parts:
        print(f"  nothing to write for {split_name}")
        return 0

    # Sort so the row order is reproducible regardless of completion order.
    parts.sort(key=lambda r: (r["dataset"], str(r["sid"])))
    ecg = np.concatenate([p["ecg"] for p in parts])
    ppg = np.concatenate([p["ppg"] for p in parts])
    masking = np.concatenate([p["masking"] for p in parts])
    times = np.concatenate([p["times"] for p in parts])
    pids = np.concatenate([np.full(len(p["ecg"]), str(p["sid"]), dtype="<U32")
                           for p in parts])
    dids = np.concatenate([np.full(len(p["ecg"]), p["dataset"], dtype="<U32")
                           for p in parts])

    os.makedirs(out_dir, exist_ok=True)
    s = split_name
    for name, arr in ((f"ecg_{s}_{WINDOW_SEC}sec", ecg),
                      (f"ppg_{s}_{WINDOW_SEC}sec", ppg),
                      (f"masking_{s}_{WINDOW_SEC}sec", masking),
                      (f"window_start_times_{s}_{WINDOW_SEC}sec", times),
                      (f"patient_ids_{s}_{WINDOW_SEC}sec", pids),
                      (f"dataset_ids_{s}_{WINDOW_SEC}sec", dids)):
        np.save(os.path.join(out_dir, name + ".npy"), arr)

    disease_rate = float((masking >= 2).any(1).mean())
    roi_rate = float(((masking == 1) | (masking == 3)).mean())
    print(f"  -> {len(ecg):,} windows from {len(parts)} recordings")
    print(f"     windows overlapping an event  {disease_rate * 100:5.2f} %")
    print(f"     samples inside a QRS region   {roi_rate * 100:5.2f} %")

    # Without a disease region the mask is binary, stages 3 and 4 train
    # against an all-zero target, and the total loss comes out lower than a
    # correct run -- so the training log gives no sign of it. Warn here.
    if disease_rate == 0.0:
        print(f"     WARNING  no window overlaps an event: the mask holds only "
              f"0 and 1.")
        print(f"              GRAFT would train its disease stages against an "
              f"all-zero target.")
        print(f"              Check the \"events\" key in DATASET_SPECS "
              f"(preprocessing/total_preprocessing.py).")
    return len(ecg)


def main():
    ap = argparse.ArgumentParser(
        description="Assemble the preprocessing cache into training arrays")
    ap.add_argument("--cache", required=True,
                    help="cache root written by total_preprocessing.py")
    ap.add_argument("--out", required=True, help="output dataset directory")
    ap.add_argument("--datasets", default="ABC,CFS,MESA")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    datasets = [d.strip().upper() for d in args.datasets.split(",") if d.strip()]
    with open(os.path.join(args.cache, "split.json")) as f:
        split = json.load(f)

    print(f"{args.cache} -> {args.out}")
    counts = {}
    for name in ("train", "test"):
        recordings = [(ds, sid) for ds in datasets for sid in split[ds][name]
                      if os.path.exists(os.path.join(args.cache, ds, f"{sid}.npz"))]
        counts[name] = build_split(name, recordings, args.cache, args.out,
                                   args.workers)

    with open(os.path.join(args.out, "dataset.json"), "w") as f:
        json.dump({"cache": args.cache, "datasets": datasets,
                   "window_sec": WINDOW_SEC, "fs": TARGET_FS,
                   "n_train": counts["train"], "n_test": counts["test"],
                   "sampling": "every surviving window is kept",
                   "mask": "0 non-disease non-ROI, 1 non-disease ROI, "
                           "2 disease non-ROI, 3 disease ROI"},
                  f, indent=2)

    print(f"\ndone  train {counts['train']:,}  test {counts['test']:,}"
          f"   -> {args.out}")


if __name__ == "__main__":
    main()
