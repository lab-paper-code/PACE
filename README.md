# PACE — PPG-to-ECG Across Clinical Events

Reference implementation of **PACE**, a diffusion framework that reconstructs
continuous ECG from PPG while preserving the waveform features that matter
inside a clinical event. It has two modules:

* **GRAFT** (Generative Region-Aware Four-stage Translation) generates 4 s ECG
  windows from PPG.
* **SUTURE** assembles the generated windows into one continuous ECG by edge
  trimming and QRS-anchored amplitude alignment.

Existing PPG-to-ECG objectives weight every sample equally, yet the intervals
that carry the diagnosis are rare — windows overlapping an annotated event are
about 11 % of the data in both tasks reported in the paper. The error inside
them is too small a share of the aggregate to influence training, and QRS
complexes generated inside an event come out displaced and attenuated.

GRAFT crosses a **disease-interval axis** with a **QRS axis** into a
four-region mask and denoises the four regions in turn at every noise level,
supervised by differentiable R-peak position and amplitude losses.

This repository contains the two modules and the signal preprocessing only.
Evaluation code, the downstream detectors and the baseline implementations are
not included.

## Layout

```
graft/
  data.py             four-region mask construction and the dataset interface
  model.py            ConditionNet and the cross/self-attention U-Net denoiser
  diffusion.py        the four-stage diffusion process, training and sampling
  lr_scheduler.py     linear warmup + cosine annealing
  train.py            training entry point
  load_model.py       load a checkpoint, generate ECG from PPG
  simple_inference.py generate example windows and plot them

suture/
  suture.py           edge trimming and piece-level alignment
  reconstruct.py      whole recordings -> continuous ECG, GRAFT + SUTURE

preprocessing/
  total_preprocessing.py   raw recordings -> 4 s ECG/PPG window cache
  build_dataset.py         cache -> the arrays the model reads, with the mask

configs/
  sdb.json            sleep-disordered breathing
  ectopy.json         ectopic beats
  suture.json         SUTURE parameters, shared by every task
```

## The four regions

Every sample of a 4 s window is labelled on two orthogonal axes, which are
crossed into a single mask `M`:

|            | non-ROI | ROI (QRS) |
| ---------- | :-----: | :-------: |
| non-disease |   `0`  |    `1`    |
| disease     |   `2`  |    `3`    |

* **disease** — the sample lies inside an annotated clinical event.
* **ROI** — the sample lies inside a QRS complex, defined as the Q–S interval
  widened by half its own width on each side: `ROI = [Q − d/2, S + d/2]` with
  `d = S − Q`. The margin is beat-adaptive rather than a fixed sample count,
  so beats with a wider QRS keep their onset and offset inside the region.

One reverse diffusion step runs four U-Nets in sequence, each shrinking the
support of the remaining noise:

| stage | from | to | what it resolves |
| --- | --- | --- | --- |
| 1 | full noise | noise on `M != 0` | coarse, non-disease |
| 2 | noise on `M != 0` | noise on `M >= 2` | non-disease QRS |
| 3 | noise on `M >= 2` | noise on `M == 3` | coarse, disease |
| 4 | noise on `M == 3` | next noise level | disease QRS |

Stages 2 and 4 — the two that resolve QRS complexes — carry the auxiliary
R-peak position and amplitude losses. Stages 2 and 4 also cross-attend to the
bottleneck features of the stage before them, which is what makes the four a
cascade rather than four independent denoisers.

With `nT` diffusion steps the number of function evaluations is `4 * nT`; the
reported runs use `nT = 10`.

The mask is a *training* signal only. Inference needs the PPG alone: the
sampler runs the four stages unconditionally on `M`.

## Setup

```bash
pip install -r requirements.txt
```

## Preprocessing

`preprocessing/total_preprocessing.py` turns raw polysomnography recordings
into a cache of 4 s window pairs. Its module docstring documents all seven
steps and the reasoning behind each one; in brief:

1. load
2. channel construction (two-electrode ECG is subtracted on the raw signal)
3. filtering, at the original sampling rate
4. resample to 128 Hz
5. z-score per recording
6.5 mark bad spans — flatlines and beat gaps — **before** windowing
6. cut non-overlapping 4 s windows from the clean spans
7. per-window min-max to `[-1, 1]`

```bash
P2E_SHARD_ROOT=/path/to/shards \
python total_preprocessing.py --out-root /path/to/cache
```

Input is one pickle per recording, `{channel: {"signal": 1-D array, "fs": float},
"<EventKey>": [{"concept": str, "start_s": float, "duration_s": float}, ...]}`.
Adapt `DATASET_SPECS` for a new cohort: the channel names, the filename prefix,
the regex that maps a recording id to a subject id, and `"events"`.

State `"events"` explicitly. The disease axis is built from that list, and a
recording whose events are not found contributes no disease region: stages 3
and 4 then train against an all-zero target, and the total loss comes out
*lower* than a correct run, so the training log gives no sign of it. A
recording carrying its events under an unexpected key is rejected outright,
and a cohort that yields no events at all is reported as a warning by both
`total_preprocessing.py` and `build_dataset.py`.

Output is one `.npz` per recording holding the windows, each window's start
time in seconds, the event annotations, the detected beats, and the spans that
were discarded. Beats are detected once on the continuous signal, so the mask
can be built without re-detecting per window.

## Building the dataset

`preprocessing/build_dataset.py` turns the cache into the arrays the model
reads and builds the four-region mask on the way:

```bash
cd preprocessing
python build_dataset.py --cache /path/to/cache --out /path/to/dataset
```

```
ecg_{split}_4sec.npy                 (N, 512) float32 in [-1, 1]
ppg_{split}_4sec.npy                 (N, 512) float32 in [-1, 1]
masking_{split}_4sec.npy             (N, 512) int8 in {0, 1, 2, 3}
window_start_times_{split}_4sec.npy  (N,) float32, seconds from recording start
patient_ids_{split}_4sec.npy         (N,) <U32
dataset_ids_{split}_4sec.npy         (N,) <U32
```

Equal index means equal time across all of them. R-peaks come from the cache,
where they were detected once on the continuous signal, and are cut to window
boundaries; detecting them per window would miss the beats at both edges of a
4 s segment. The mask itself is built with `detect_q_s_points`,
`create_roi_array`, `create_apnea_array` and `create_masking_array` from
`graft/data.py`, so training and preprocessing cannot drift apart.

The split comes from the cache's `split.json` and is by patient, so no window
of one patient appears in two folds. Every surviving window is kept: the
paper's experiments additionally subsample the windows, but that selection is
not part of the method and is not included here.

## Training

```bash
cd graft
python train.py --config ../configs/sdb.json
```

Everything that varies between experiments lives in the JSON — the model code
is the same for every run. For two or more GPUs, set `"device_ids": [0, 1]`,
turn `"use_checkpoint"` off and launch with
`torchrun --nproc_per_node=2 train.py --config ../configs/sdb.json`;
`batch_size` is then per GPU. Checkpoints and `train.log` are written to
`PATH`, and `"resume": "auto"` picks up the latest one.

## Inference

```bash
cd graft
python load_model.py --checkpoint ../checkpoints/graft_sdb --epoch 50 \
    --data-dir ../data/sdb

python simple_inference.py --checkpoint ../checkpoints/graft_sdb --epoch 50 \
    --data-dir ../data/sdb --out ../figures
```

`simple_inference.py` groups test windows by how much of each falls inside an
annotated event and saves a few from each group, so the figures show the model
on normal, mixed and event-dominated input rather than on whatever comes first
in the test set.

## Continuous reconstruction with SUTURE

Generating disjoint 4 s windows and concatenating them leaves two artifacts:
the right edge of each window degrades, because PPG delayed by pulse transit
falls outside the window, and per-window normalization leaves an amplitude step
at every join. SUTURE removes both.

```bash
cd suture
P2E_SHARD_ROOT=/path/to/shards \
python reconstruct.py --checkpoint ../checkpoints/graft_sdb --epoch 50 \
    --split /path/to/cache/split.json --out ../reconstructed
```

Each recording is preprocessed up to the bad-span mask, as in
`total_preprocessing.py`, and every clean span of at least one window is
reconstructed on its own:

1. **Strided inference.** PPG windows of `L = 512` samples start every
   `σ` samples, each min-max scaled to `[-1, 1]`, and GRAFT generates one ECG
   window from each.
2. **Edge trimming.** Samples `δℓ .. L − δr − 1` of every window are kept.
   Since the kept length equals the stride, the pieces meet exactly.
3. **Piece-level alignment.** R peaks are detected once on the joined pieces.
   Each piece's median `μ` is moved toward the average of the `m` surrounding
   medians by a monotone piecewise-linear map that keeps the piece's minimum,
   maximum and QRS anchor `κ` fixed, so most R-peak amplitudes are unchanged.

The parameters are fixed across recordings and live in `configs/suture.json`;
`σ` and `m` are derived from them in `suture/suture.py`:

| paper | config | value |
| --- | --- | --- |
| `L` | `L` | 512 samples (GRAFT window) |
| `δℓ`, `δr` | `delta_l`, `delta_r` | 0, 38 samples |
| `σ` | — | `L − δℓ − δr` = 474 samples |
| `η` | `eta` | 19 samples (seam guard) |
| `θ` | `theta` | 0.05 (minimum excursion fraction) |
| `m` | `baseline_sec` | 60 s, i.e. `round(60 · 128 / σ)` = 16 pieces |
| `g_min`, `g_max` | `g_min`, `g_max` | 0.25, 4.0 |

R peaks are detected with NeuroKit2, through the same `detect_beats` the
preprocessing uses.

Output is one `.npz` per recording: `ecg` holds the reconstructed spans back to
back, `start` the first sample of each span on the 128 Hz grid, and `length`
its sample count, so `np.split(ecg, np.cumsum(length)[:-1])` recovers the
spans. `suture.suture(windows)` takes a `(J, 512)` array of generated windows
directly, for windows produced elsewhere.

## Data

The sleep cohorts used in the paper are available from the National Sleep
Research Resource under its own data access agreement. No data, annotation or
trained checkpoint is redistributed here.

## Third-party code

`graft/lr_scheduler.py` is not original to this work. It adapts the scheduler
proposed in [DebadityaQU/RDDM#6](https://github.com/DebadityaQU/RDDM/pull/6),
adding bounds checking, support for zero warmup, and an optional absolute
learning-rate floor.
