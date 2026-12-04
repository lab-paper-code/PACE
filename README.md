# PACE — PPG-to-ECG Across Clinical Events

Reference implementation of **PACE**, a diffusion framework that reconstructs
continuous ECG from PPG while preserving the waveform features that matter
inside a clinical event. It has two modules:

* **GRAFT** (Generative Region-Aware Four-stage Translation) generates 4 s ECG
  windows from PPG.
* **SUTURE** assembles the generated windows into one continuous ECG by edge
  trimming and QRS-anchored amplitude alignment.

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

## Setup

```bash
pip install -r requirements.txt
```

## Preprocessing

```bash
cd preprocessing
P2E_SHARD_ROOT=/path/to/shards \
python total_preprocessing.py --out-root /path/to/cache
python build_dataset.py --cache /path/to/cache --out /path/to/dataset
```

Input is one pickle per recording, `{channel: {"signal": 1-D array, "fs": float},
"<EventKey>": [{"concept": str, "start_s": float, "duration_s": float}, ...]}`.
Adapt `DATASET_SPECS` in `total_preprocessing.py` for a new cohort.

## Training

```bash
cd graft
python train.py --config ../configs/sdb.json
```

## Inference

```bash
cd graft
python load_model.py --checkpoint ../checkpoints/graft_sdb --epoch 50 \
    --data-dir ../data/sdb

python simple_inference.py --checkpoint ../checkpoints/graft_sdb --epoch 50 \
    --data-dir ../data/sdb --out ../figures
```

## Continuous reconstruction with SUTURE

```bash
cd suture
P2E_SHARD_ROOT=/path/to/shards \
python reconstruct.py --checkpoint ../checkpoints/graft_sdb --epoch 50 \
    --split /path/to/cache/split.json --out ../reconstructed
```

Parameters are in `configs/suture.json`. `suture.suture(windows)` assembles a
`(J, 512)` array of generated windows directly.

## Data

The sleep cohorts used in the paper are available from the National Sleep
Research Resource under its own data access agreement. No data, annotation or
trained checkpoint is redistributed here.

## Third-party code

`graft/lr_scheduler.py` is not original to this work. It adapts the scheduler
proposed in [DebadityaQU/RDDM#6](https://github.com/DebadityaQU/RDDM/pull/6),
adding bounds checking, support for zero warmup, and an optional absolute
learning-rate floor.
