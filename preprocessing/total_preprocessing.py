"""Shared preprocessing: raw polysomnography recordings -> 4 s ECG/PPG windows.

It writes one .npz cache per recording. The arrays the model reads
(ecg_*.npy, ppg_*.npy, masking_*.npy) are assembled from those caches; the
four-region mask is built with the functions in graft/data.py.

[1] Load
    Read the per-recording pickle and check the channels and sampling rates.

[2] Channel construction
    ABC and CFS store two ECG electrodes, each referenced to Fpz; subtracting
    them cancels the reference and leaves the inter-electrode lead.

        ABC, CFS :  ECG = ECG1 - ECG2      PPG = Pleth / PlethWV
        MESA     :  ECG = EKG              PPG = Pleth

    The subtraction must happen on the *raw* channels, before filtering and
    z-scoring. z-score uses a per-channel mean and standard deviation, so
    z(a) - z(b) != z(a - b): subtracting afterwards would subtract two
    differently rescaled signals and the lead would no longer mean anything.

[3] Filtering
    ECG  nk.ecg_clean(method="pantompkins1985")
    PPG  nk.ppg_clean

    Applied at the *original* sampling rate, before resampling, so that
    high-frequency content cannot alias back into the band during downsampling.

[4] Resample to 128 Hz
    scipy.signal.resample_poly (polyphase, anti-aliasing filter included)

        ABC, MESA :  256 -> 128
        CFS  ECG  :  256 -> 128
        CFS  PPG  :  128 -> 128 (unchanged, no interpolation)

    ECG and PPG are then truncated to min(len): channels that started at
    different rates can end up one or two samples apart.

[5] z-score
    Per recording, one mu/sigma per channel: (x - mu) / sigma.

    This does not change the shape of the waveform -- it is a positive scale
    plus an offset, so only the y axis moves -- and step 7's per-window
    min-max is invariant to exactly that family of transforms, so the final
    output is identical with or without it. It is kept for consistency with
    the reference pipeline, and its mu/sigma are a useful per-recording
    measure of signal strength for anyone consuming the intermediate output.

[5b] Beat detection
    ECG  nk.ecg_peaks(method="neurokit")
    PPG  nk.ppg_findpeaks(method="elgendi")

    Run once over the continuous signal. Detecting per 4 s segment misses the
    beats at both edges, which makes clean segments look empty. For PPG, the
    bishop method takes 7.6 s per 60 s of signal and is unusable over a whole
    night; elgendi takes effectively no time at comparable accuracy.

[6.5] Mark and remove bad spans  -- *before* windowing
    Three rules, all span-based and free of tuned thresholds.

        signal flatline   >= 2 s of *exactly* identical values in the raw signal
        ECG beat gap      > 4 s between R-peaks
        PPG pulse gap     > 4 s between pulse peaks

        bad = bad_ecg | bad_ppg -- either channel failing discards the pair,
        because a span where only one channel is intact cannot serve as a
        PPG-to-ECG training example.

    Why the two masks are computed at different points
        A flatline is visible only in the *unfiltered* signal: a filter mixes
        neighbouring samples, so exactly-equal values become slightly unequal
        and the evidence disappears. Beat gaps, conversely, need a detector
        that assumes a filtered signal. The two masks are aligned in time and
        combined (downsample_mask).

    Why spans rather than windows
        Cutting windows first discards a full 4 s whenever a defect touches it
        at all. Excising spans instead keeps the clean signal adjacent to the
        defect; on ABC/CFS this changed the loss from 12-13 % to 2-3 %.

    Deliberately not used
        template-match quality score   rejects arrhythmia patients wholesale
        clipping detection             selectively removes patients with tall R waves
        noise thresholds               sensitive to the value, and severe noise
                                       already shows up as a beat gap

[6] 4 s windowing
    128 Hz * 4 s = 512 samples, non-overlapping, cut from the start of each
    surviving clean span. Window boundaries are therefore *not* fixed at
    0, 4, 8 s, so each window's start time in seconds is stored alongside it;
    that is what later aligns a window with the event annotations.

[7] Per-window min-max to [-1, 1]
    Each window is stretched so its own minimum is -1 and its maximum +1.
    This is the normalisation that actually acts on the data; the step-5
    z-score is absorbed by it.

    Because the scale differs per window, amplitude is no longer comparable
    across windows: a low-amplitude window is stretched as far as a tall one.
    Only the shape of the waveform survives.

    A window of constant value (lost signal) has equal min and max and cannot
    be divided; sklearn.minmax_scale leaves the scale at 1, so every sample
    becomes -1. No NaN appears, but a window that is not a waveform does pass
    through quietly.

Usage
-----
    python total_preprocessing.py --out-root OUT
    python total_preprocessing.py --out-root OUT --limit 2       # 2 per dataset
    python total_preprocessing.py --out-root OUT --datasets MESA

    Existing .npz files are skipped; pass --overwrite to rebuild them.

Outputs
-------
    <OUT_ROOT>/split.json               patient-level 80:20, fixed seed, written once
    <OUT_ROOT>/<dataset>/<recording_id>.npz
    <OUT_ROOT>/index.csv                per-recording window counts and loss rates

    One .npz holds (uncompressed)
        ecg, ppg          (N, 512) float32 in [-1, 1]; equal index = equal time
        window_times      (N,)     float32  start time of each window, in seconds.
                          Boundaries are not fixed (bad spans are skipped), so
                          this is not index * 4 s and has to be stored.
        disease_concept   (E,) <U32     event type, e.g. 'hypopnea'
        disease_start_s   (E,) float32  event start time
        disease_duration_s (E,) float32 event duration
        beats_ecg         (P,) int32    R-peak positions (128 Hz sample index)
        beats_ppg         (Q,) int32    pulse-peak positions
                          Detected once on the continuous signal, so the ROI
                          (QRS) mask can be built without re-detecting per window.
        bad_ecg_flat / bad_ecg_gap / bad_ppg_flat / bad_ppg_gap
                          each (K, 2) float32: [start_s, end_s] of a discarded span
        meta_*            window count, count had there been no mask, duration, fs

    The file path identifies the dataset and the patient; the array index is
    which window of that patient it is.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import random
import re
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction

import numpy as np
import neurokit2 as nk
import sklearn.preprocessing as skp
from scipy.signal import resample_poly

warnings.filterwarnings("ignore")

# Where the per-recording shards live, one <recording_id>.pkl per recording.
# Override with the environment variable.
ROOT = os.environ.get("P2E_SHARD_ROOT", "./shards")

ECG_CLEAN_METHOD = "pantompkins1985"
TARGET_FS = 128
WINDOW_SEC = 4


# ---- Dataset adapters ------------------------------------------------------
# prefix     : filename prefix to keep. ABC uses the baseline visit only.
# subject_re : regex pulling the subject id out of the recording id, used to
#              keep every recording of one subject inside the same fold.
# ppg        : PPG channel name
# ecg        : ECG channel(s). One name is used as is; two are subtracted (a - b).
# events     : key the recording stores its event list under. Optional, but
#              state it for a new cohort: the disease axis is built from it,
#              and a wrong name costs half the model (see disease_events_of).

DATASET_SPECS = {
    "ABC": {
        "path": f"{ROOT}/ABC/shards",
        "prefix": "abc-baseline-",
        "subject_re": r"(\d+)$",
        "ppg": "Pleth",
        "ecg": ("ECG1", "ECG2"),
        "events": "ApneaEvents",
    },
    "CFS": {
        "path": f"{ROOT}/CFS/shards",
        "prefix": "",
        "subject_re": r"(\d+)$",
        "ppg": "PlethWV",
        "ecg": ("ECG1", "ECG2"),
        "events": "ApneaEvents",
    },
    "MESA": {
        "path": f"{ROOT}/MESA/shards",
        "prefix": "",
        "subject_re": r"^(.*)$",
        "ppg": "Pleth",
        "ecg": ("EKG",),
        "events": "ApneaEvents",
    },
}


# Fallback keys, tried when DATASET_SPECS[dataset]["events"] is not set. The
# name differs by dataset; the element format does not:
#     {'concept': str, 'start_s': float, 'duration_s': float}
DISEASE_EVENT_KEYS = ("ApneaEvents", "ArrhythmiaEvents")


# ---- Loading ---------------------------------------------------------------

def list_recordings(dataset: str) -> list:
    """Sorted recording ids of this dataset."""
    spec = DATASET_SPECS[dataset]
    names = [f[:-4] for f in os.listdir(spec["path"]) if f.endswith(".pkl")]
    if spec["prefix"]:
        names = [n for n in names if n.startswith(spec["prefix"])]
    return sorted(names)


def load_recording(dataset: str, recording_id: str) -> dict:
    """Read one recording: {channel: {signal, fs}, <event key>: [...]}."""
    path = os.path.join(DATASET_SPECS[dataset]["path"], f"{recording_id}.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def _looks_like_events(value) -> bool:
    """True for a list whose first element carries the event fields."""
    return (isinstance(value, (list, tuple)) and len(value) > 0
            and isinstance(value[0], dict)
            and {"start_s", "duration_s"} <= set(value[0]))


def disease_events_of(record: dict, dataset: str = None) -> list:
    """Event list of this recording, or an empty list.

    Only the key name differs between datasets; the element format does not.
    If both keys were present the first would win.

    An empty list and a missing key are deliberately not distinguished here.
    A recording with no events is not thereby known to be free of the
    condition, so this function does not decide: it reports
    n_disease_events = 0 and leaves the judgement downstream.

    It does, however, refuse one case outright. If the recording carries an
    event list under some *other* name, the key is simply configured wrong,
    and letting that pass would be expensive: the mask would contain no
    disease region, stages 3 and 4 would train against an all-zero target,
    and the total loss would come out *lower* than a correct run, so nothing
    in the training log would look wrong.
    """
    keys = DISEASE_EVENT_KEYS
    named = DATASET_SPECS.get(dataset, {}).get("events") if dataset else None
    if named:
        keys = (named,) + tuple(k for k in keys if k != named)

    for key in keys:
        if key in record:
            return list(record[key] or [])

    elsewhere = [k for k, v in record.items() if _looks_like_events(v)]
    if elsewhere:
        raise KeyError(
            f"{dataset or '?'}: no event list under {keys}, but this recording "
            f"has one under {elsewhere}. Set \"events\" in DATASET_SPECS to the "
            f"right key -- otherwise the mask would hold no disease region.")
    return []


def channels_of(record: dict) -> list:
    """Signal channel names only, excluding metadata such as the event list."""
    return [k for k, v in record.items()
            if isinstance(v, dict) and "signal" in v and "fs" in v]


# ---- [2] Channel construction ----------------------------------------------

def sanitize(signal: np.ndarray) -> np.ndarray:
    """Promote to float64 and replace NaN/inf with 0, so nothing propagates."""
    sig = np.asarray(signal, dtype=np.float64)
    if not np.all(np.isfinite(sig)):
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    return sig


def build_channels(record: dict, dataset: str) -> dict:
    """Build the PPG and ECG this recording will contribute.

    Two ECG names are subtracted. In ABC and CFS both electrodes are stored
    referenced to Fpz, so the difference cancels the reference and leaves the
    inter-electrode lead. The subtraction is done on the raw signals: the
    later z-score is per channel, so subtracting afterwards would subtract two
    differently rescaled signals.

    `parts` keeps the pre-subtraction channels, for plotting.
    """
    spec = DATASET_SPECS[dataset]

    ppg_name = spec["ppg"]
    if ppg_name not in record:
        raise KeyError(f"PPG channel {ppg_name!r} missing (have: {sorted(record)})")

    ecg_names = spec["ecg"]
    missing = [k for k in ecg_names if k not in record]
    if missing:
        raise KeyError(f"ECG channels {missing} missing (have: {sorted(record)})")

    fs_list = {float(record[k]["fs"]) for k in ecg_names}
    if len(fs_list) > 1:
        raise ValueError(f"{dataset}: ECG channels disagree on fs: {fs_list}")
    ecg_fs = fs_list.pop()

    parts = [(k, sanitize(record[k]["signal"])) for k in ecg_names]
    if len(parts) == 1:
        (label, ecg), = parts
    else:
        (n1, a), (n2, b) = parts
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        parts = [(n1, a), (n2, b)]
        ecg = a - b
        label = f"{n1} - {n2}"

    ppg_raw = sanitize(record[ppg_name]["signal"])
    ppg_fs = float(record[ppg_name]["fs"])

    # `sources` keeps the *unfiltered* channels at their original rate: the
    # flatline rule can only be evaluated there, since a filter smears a
    # saturated span and its exactly-equal values are lost.
    return {
        "ppg": {"signal": ppg_raw, "fs": ppg_fs, "label": ppg_name,
                "sources": [(ppg_name, ppg_raw, ppg_fs)]},
        "ecg": {"signal": ecg, "fs": ecg_fs, "label": label, "parts": parts,
                "sources": [(n, s, ecg_fs) for n, s in parts]},
    }


# ---- [3] Filtering ---------------------------------------------------------
# At the original rate, before resampling. Reversing the order lets
# out-of-band high frequencies fold into the passband during downsampling,
# after which they cannot be told apart from the signal.

def filter_ecg(ecg: np.ndarray, fs: float) -> np.ndarray:
    return nk.ecg_clean(ecg, sampling_rate=fs, method=ECG_CLEAN_METHOD)


def filter_ppg(ppg: np.ndarray, fs: float) -> np.ndarray:
    return nk.ppg_clean(ppg, sampling_rate=fs)


def filter_channels(channels: dict) -> dict:
    """Filter the constructed channels, keeping the originals under "raw"."""
    out = {}
    for kind, fn in (("ecg", filter_ecg), ("ppg", filter_ppg)):
        ch = dict(channels[kind])
        ch["raw"] = ch["signal"]
        ch["signal"] = fn(ch["signal"], ch["fs"])
        out[kind] = ch
    return out


# ---- [4] Resampling --------------------------------------------------------

def resample_signal(signal: np.ndarray, orig_fs: float,
                    target_fs: int = TARGET_FS) -> np.ndarray:
    """Polyphase resample to target_fs; the anti-aliasing filter is built in."""
    if float(orig_fs) == float(target_fs):
        return np.asarray(signal, dtype=np.float64)
    ratio = Fraction(float(target_fs) / float(orig_fs)).limit_denominator(1000)
    return resample_poly(signal, ratio.numerator, ratio.denominator).astype(np.float64)


def resample_channels(channels: dict, target_fs: int = TARGET_FS) -> dict:
    """Bring ECG and PPG to target_fs and align their lengths.

    Channels that started at different rates (CFS: ECG 256, PPG 128) can come
    out one or two samples apart, so both are truncated to min(len).
    """
    out = {}
    for kind in ("ecg", "ppg"):
        ch = dict(channels[kind])
        ch["signal"] = resample_signal(ch["signal"], ch["fs"], target_fs)
        ch["source_fs"] = ch["fs"]
        ch["fs"] = float(target_fs)
        out[kind] = ch

    n = min(len(out["ecg"]["signal"]), len(out["ppg"]["signal"]))
    for kind in ("ecg", "ppg"):
        out[kind]["signal"] = out[kind]["signal"][:n]
    return out


# ---- [5] z-score -----------------------------------------------------------

def zscore_normalize(signal: np.ndarray) -> np.ndarray:
    """Standardise over the whole recording; one mu/sigma per channel."""
    std = float(signal.std())
    if std == 0:
        return np.zeros_like(signal)
    return (signal - float(signal.mean())) / std


def zscore_channels(channels: dict) -> dict:
    """Standardise ECG and PPG, recording the mu/sigma used."""
    out = {}
    for kind in ("ecg", "ppg"):
        ch = dict(channels[kind])
        sig = ch["signal"]
        ch["mu"], ch["sigma"] = float(sig.mean()), float(sig.std())
        ch["signal"] = zscore_normalize(sig)
        out[kind] = ch
    return out


def prepare_recording(dataset: str, recording_id: str,
                      target_fs: int = TARGET_FS) -> dict:
    """Steps 2-5 over a whole recording: construct, filter, resample, z-score.

    From step 5 on, recording-wide statistics are needed, so a span cannot be
    processed in isolation.
    """
    rec = load_recording(dataset, recording_id)
    ch = build_channels(rec, dataset)
    ch = filter_channels(ch)
    ch = resample_channels(ch, target_fs)
    ch = zscore_channels(ch)
    # Carry the events along so the source need not be read again.
    ch["disease_events"] = disease_events_of(rec, dataset)
    return ch


def detect_beats(sig: np.ndarray, kind: str, fs: int) -> np.ndarray:
    """Find beat positions in the continuous signal: R-peaks, or pulse peaks.

    Treating both channels the same way lets one span rule cover them both:
    a stretch with no beat at all is not a physiological signal, and saying so
    needs no threshold.
    """
    n = len(sig)
    try:
        if kind == "ecg":
            _, info = nk.ecg_peaks(sig, sampling_rate=fs, method="neurokit",
                                   correct_artifacts=True, show=False)
            peaks = info["ECG_R_Peaks"]
        else:
            info = nk.ppg_findpeaks(sig, sampling_rate=fs, show=False)
            peaks = info["PPG_Peaks"]
        peaks = np.asarray(peaks, dtype=float)
        peaks = peaks[np.isfinite(peaks)].astype(int)
    except Exception:                                    # noqa: BLE001
        return np.empty(0, dtype=int)
    return peaks[(peaks >= 0) & (peaks < n)]


def score_channels(channels: dict, target_fs: int = TARGET_FS) -> dict:
    """Beat positions and a quality score, on the continuous signal.

    A 4 s window holds only four to six beats, too few to build a reliable
    template from; the NeuroKit documentation warns that if most beats are bad
    then being close to their average is also bad. So this is computed once
    per recording.

    templatematch correlates each beat against the mean beat, in [0, 1].
    The score is stored for reference but, as the module docstring explains,
    is not used to discard anything.
    """
    out = {}
    for kind in ("ecg", "ppg"):
        ch = dict(channels[kind])
        sig = ch["signal"]
        n = len(sig)

        ch["beats"] = detect_beats(sig, kind, target_fs)
        if kind == "ecg":
            ch["r_peaks"] = ch["beats"]                   # kept under its old name too
            quality_fn, kwargs = nk.ecg_quality, {"method": "templatematch"}
        else:
            quality_fn, kwargs = nk.ppg_quality, {"method": "templatematch"}

        try:
            q = np.asarray(quality_fn(sig, sampling_rate=target_fs, **kwargs),
                           dtype=float)
            if q.size < n:                               # pad a short result with NaN
                q = np.concatenate([q, np.full(n - q.size, np.nan)])
            ch["quality"] = q[:n]
        except Exception:                                # noqa: BLE001
            ch["quality"] = np.full(n, np.nan)

        out[kind] = ch
    return out


# ---- [6.5] Per-sample bad mask ---------------------------------------------
# Bad spans are marked *before* windowing and windows are cut only from what
# survives. Cutting windows first would discard a full 4 s for any defect that
# touches it.
#
# Three rules, all span-based and therefore independent of the window length.
#     flatline       exactly equal values for >= FLAT_SEC in the raw signal
#     ECG beat gap   R-peak interval > GAP_SEC
#     PPG pulse gap  pulse interval  > GAP_SEC

FLAT_SEC = 2.0      # longer than one cardiac cycle: unchanging values mean a dead signal
GAP_SEC = 4.0       # the window length: no beat for this long cannot fill a window


def constant_run_mask(x: np.ndarray, min_len: int) -> np.ndarray:
    """Spans of >= min_len samples holding exactly the same value.

    Must be called on the raw signal: filtering perturbs the values slightly,
    the exact equality breaks, and the evidence of clipping or a dead sensor
    disappears.

    The test is "equal values", not "small amplitude", because of the ECG
    baseline: it looks flat but noise keeps it moving by one quantisation
    step, so an amplitude test would not fire on it -- and should not.
    """
    n = len(x)
    if n < 2 or min_len < 2:
        return np.zeros(n, dtype=bool)
    same = x[1:] == x[:-1]
    d = np.diff(np.r_[0, same.astype(np.int8), 0])
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0]
    mask = np.zeros(n, dtype=bool)
    for s, e in zip(starts, ends):
        if (e - s) + 1 >= min_len:                   # number of equal samples
            mask[s:e + 1] = True
    return mask


def downsample_mask(mask: np.ndarray, fs_in: float,
                    n_out: int, fs_out: int) -> np.ndarray:
    """Carry a mask from the source grid to the target grid, aligned in time.

    A target sample is bad if any source sample it spans is bad.
    """
    if n_out == 0 or len(mask) == 0:
        return np.zeros(n_out, dtype=bool)
    ratio = fs_in / fs_out
    lo = np.minimum((np.arange(n_out) * ratio).astype(int), len(mask))
    hi = np.minimum((np.arange(1, n_out + 1) * ratio).astype(int), len(mask))
    hi = np.maximum(hi, lo + 1)
    csum = np.r_[0, np.cumsum(mask.astype(np.int64))]
    return (csum[hi] - csum[lo]) > 0


def beat_gap_mask(beats: np.ndarray, n: int, fs: int,
                  gap_sec: float = GAP_SEC) -> np.ndarray:
    """Spans where consecutive beats are more than gap_sec apart.

    This is "a window with no beats" restated as a span, which makes it
    independent of where the window boundaries fall. The stretch before the
    first beat and after the last one count too, so a recording with no
    detected beat is one long gap.
    """
    mask = np.zeros(n, dtype=bool)
    gap = int(gap_sec * fs)
    edges = np.r_[0, np.sort(np.asarray(beats, dtype=int)), n]
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a > gap:
            mask[a:b] = True
    return mask


def bad_sample_mask(channels: dict, target_fs: int = TARGET_FS,
                    flat_sec: float = FLAT_SEC,
                    gap_sec: float = GAP_SEC) -> dict:
    """Combine the three rules into one bad mask on the target grid.

    A span is discarded for both channels if either fails: a span where only
    one channel is intact cannot serve as a PPG-to-ECG training example.
    """
    n = min(len(channels[k]["signal"]) for k in ("ecg", "ppg"))
    reasons = {}
    for kind in ("ecg", "ppg"):
        ch = channels[kind]
        flat = np.zeros(n, dtype=bool)
        for _, raw, fs in ch["sources"]:             # each pre-subtraction channel
            m = constant_run_mask(np.asarray(raw, dtype=np.float64),
                                  int(flat_sec * fs))
            flat |= downsample_mask(m, fs, n, target_fs)
        beats = np.asarray(ch.get("beats", np.empty(0, dtype=int)), dtype=int)
        reasons[kind] = {"flat": flat,
                         "beat_gap": beat_gap_mask(beats[beats < n], n, target_fs,
                                                   gap_sec)}
    bad_ecg = reasons["ecg"]["flat"] | reasons["ecg"]["beat_gap"]
    bad_ppg = reasons["ppg"]["flat"] | reasons["ppg"]["beat_gap"]
    return {"n": n, "reasons": reasons, "bad_ecg": bad_ecg, "bad_ppg": bad_ppg,
            "bad": bad_ecg | bad_ppg}


def good_window_starts(bad: np.ndarray, window_size: int) -> np.ndarray:
    """Start indices, cutting window_size samples from each clean span.

    Boundaries are not fixed at 0, 4, 8 s: each clean span is cut from its own
    start, so signal adjacent to a defect survives. A remainder shorter than
    window_size at the end of a span is dropped.
    """
    good = (~bad).astype(np.int8)
    d = np.diff(np.r_[0, good, 0])
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0]
    out = []
    for s, e in zip(starts, ends):
        k = (e - s) // window_size
        if k:
            out.append(s + np.arange(k) * window_size)
    return np.concatenate(out) if out else np.empty(0, dtype=int)


def segment_masked(channels: dict, bad: np.ndarray,
                   window_sec: int = WINDOW_SEC,
                   target_fs: int = TARGET_FS) -> dict:
    """Step 6: cut windows from the clean spans only, skipping bad ones."""
    size = target_fs * window_sec
    starts = good_window_starts(bad, size)
    out = {}
    for kind in ("ecg", "ppg"):
        ch = dict(channels[kind])
        sig = ch["signal"]
        ch["windows"] = (np.stack([sig[s:s + size] for s in starts])
                         if len(starts) else np.empty((0, size)))
        ch["window_starts"] = starts
        ch["window_times"] = starts / float(target_fs)
        out[kind] = ch
    return out


def mask_report(mask: dict, target_fs: int = TARGET_FS) -> list:
    """How much of the signal each span rule covered, in percent."""
    n = mask["n"]
    lines = []
    for kind in ("ecg", "ppg"):
        r = mask["reasons"][kind]
        parts = "  ".join(f"{k} {v.mean() * 100:5.2f}%" for k, v in r.items())
        lines.append(f"      {kind.upper():<4} {mask[f'bad_{kind}'].mean() * 100:5.2f}%"
                     f"   ({parts})")
    lines.append(f"      union {mask['bad'].mean() * 100:5.2f}%   "
                 f"= {mask['bad'].sum() / target_fs / 60:.1f} min of "
                 f"{n / target_fs / 3600:.1f} h")
    return lines


# ---- [7] Per-window min-max ------------------------------------------------

def minmax_windows(windows: np.ndarray) -> np.ndarray:
    """Stretch each window to [-1, 1]; a constant window becomes all -1, not NaN."""
    if len(windows) == 0:
        return windows.astype(np.float32)
    return skp.minmax_scale(windows, feature_range=(-1, 1), axis=1).astype(np.float32)


def minmax_channels(channels: dict) -> dict:
    """Normalise the ECG and PPG windows, counting the flat ones."""
    out = {}
    for kind in ("ecg", "ppg"):
        ch = dict(channels[kind])
        W = ch["windows"]
        ch["windows_before"] = W
        ch["windows"] = minmax_windows(W)
        ch["n_flat"] = int(((W.max(1) - W.min(1)) < 1e-12).sum()) if len(W) else 0
        out[kind] = ch
    return out


def process_recording(dataset: str, recording_id: str,
                      window_sec: int = WINDOW_SEC,
                      target_fs: int = TARGET_FS,
                      flat_sec: float = FLAT_SEC,
                      gap_sec: float = GAP_SEC,
                      drop_bad: bool = True) -> dict:
    """Steps 2-7 for one recording, producing the windows used for training.

        2 construct -> 3 filter -> 4 resample -> 5 z-score
          -> beat detection and quality score (continuous signal)
          -> 6.5 per-sample bad mask
          -> 6 windowing over clean spans only
          -> 7 per-window min-max

    The mask comes before windowing: cutting first discards a full 4 s for any
    defect that touches it, while excising spans keeps the adjacent signal.

    With drop_bad=False the mask is ignored and the whole recording is cut,
    for comparison.
    """
    ch = prepare_recording(dataset, recording_id, target_fs)
    # score_channels returns a fresh dict holding only ecg/ppg, so keep these.
    events = ch.get("disease_events", [])
    ch = score_channels(ch, target_fs)

    mask = bad_sample_mask(ch, target_fs, flat_sec, gap_sec)
    use = mask["bad"] if drop_bad else np.zeros(mask["n"], dtype=bool)

    beats = {k: np.asarray(ch[k].get("beats", []), dtype=np.int32)
             for k in ("ecg", "ppg")}
    ch = segment_masked(ch, use, window_sec, target_fs)
    n_possible = mask["n"] // (target_fs * window_sec)   # count had there been no mask
    ch = minmax_channels(ch)
    ch["disease_events"] = events
    ch["beats"] = beats
    ch["mask"] = mask
    ch["n_windows_if_no_mask"] = n_possible
    return ch


# ---- Writing the cache -----------------------------------------------------

OUT_ROOT = os.environ.get("P2E_CACHE_ROOT", "./cache")

SPLIT_SEED = 42
TEST_RATIO = 0.20

INDEX_COLS = ["dataset", "sid", "split", "hours",
              "n_windows", "n_windows_possible", "loss_pct",
              "n_disease_events", "bad_pct", "bad_ecg_pct", "bad_ppg_pct",
              "seconds", "mb"]


# ---- Patient-level split ---------------------------------------------------

def subject_of(dataset: str, sid: str) -> str:
    """The patient a recording belongs to.

    With ABC restricted to the baseline visit this is 1:1 today, but parsing
    the subject id keeps the split correct if other visits are added.
    """
    m = re.search(DATASET_SPECS[dataset]["subject_re"], str(sid))
    return m.group(1) if m else str(sid)


def build_split(datasets: list, out_root: str,
                seed: int = SPLIT_SEED, test_ratio: float = TEST_RATIO) -> dict:
    """Patient-level 80:20. An existing split.json is reused, never redrawn."""
    path = os.path.join(out_root, "split.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    rng = random.Random(seed)
    split = {}
    for ds in datasets:
        ids = list_recordings(ds)
        by_subject = {}
        for sid in ids:
            by_subject.setdefault(subject_of(ds, sid), []).append(sid)
        subjects = sorted(by_subject)
        rng.shuffle(subjects)
        n_test = int(round(len(subjects) * test_ratio))
        test = sorted(s for sub in subjects[:n_test] for s in by_subject[sub])
        train = sorted(s for sub in subjects[n_test:] for s in by_subject[sub])
        split[ds] = {"train": train, "test": test}

    os.makedirs(out_root, exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f, indent=2)
    return split


# ---- One recording ---------------------------------------------------------

def spans_sec(mask: np.ndarray, fs: int) -> np.ndarray:
    """True spans as a list of [start_s, end_s]."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    s = np.nonzero(d == 1)[0]
    e = np.nonzero(d == -1)[0]
    if len(s) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return np.stack([s / fs, e / fs], axis=1).astype(np.float32)


def build_one(args) -> dict:
    dataset, sid, split_name, out_root = args
    t0 = time.time()
    try:
        ch = process_recording(dataset, sid)
        fs = TARGET_FS
        ecg = ch["ecg"]["windows"]
        ppg = ch["ppg"]["windows"]
        mask = ch["mask"]
        r = mask["reasons"]

        events = ch.get("disease_events", [])
        concept = np.array([str(e.get("concept", "")).split("|")[0] for e in events],
                           dtype="<U32")
        start = np.array([float(e.get("start_s", 0)) for e in events], dtype=np.float32)
        dur = np.array([float(e.get("duration_s", 0)) for e in events], dtype=np.float32)

        out_dir = os.path.join(out_root, dataset)
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{sid}.npz")
        np.savez(                                        # uncompressed
            path,
            ecg=ecg, ppg=ppg,
            window_times=ch["ecg"]["window_times"].astype(np.float32),
            disease_concept=concept, disease_start_s=start, disease_duration_s=dur,
            bad_ecg_flat=spans_sec(r["ecg"]["flat"], fs),
            bad_ecg_gap=spans_sec(r["ecg"]["beat_gap"], fs),
            bad_ppg_flat=spans_sec(r["ppg"]["flat"], fs),
            bad_ppg_gap=spans_sec(r["ppg"]["beat_gap"], fs),
            beats_ecg=ch["beats"]["ecg"], beats_ppg=ch["beats"]["ppg"],
            meta_n_windows=np.int64(len(ecg)),
            meta_n_windows_possible=np.int64(ch["n_windows_if_no_mask"]),
            meta_hours=np.float32(mask["n"] / fs / 3600),
            meta_fs=np.int64(fs),
            meta_window_sec=np.int64(WINDOW_SEC),
        )

        possible = ch["n_windows_if_no_mask"]
        return dict(
            dataset=dataset, sid=sid, split=split_name,
            hours=round(mask["n"] / fs / 3600, 3),
            n_windows=len(ecg), n_windows_possible=possible,
            loss_pct=round((possible - len(ecg)) / possible * 100, 3) if possible else 0.0,
            n_disease_events=len(events),
            bad_pct=round(mask["bad"].mean() * 100, 3),
            bad_ecg_pct=round(mask["bad_ecg"].mean() * 100, 3),
            bad_ppg_pct=round(mask["bad_ppg"].mean() * 100, 3),
            seconds=round(time.time() - t0, 1),
            mb=round(os.path.getsize(path) / 1e6, 1), error=None)

    except Exception:                                    # noqa: BLE001
        return dict(dataset=dataset, sid=sid, error=traceback.format_exc(limit=3))


# ---- Driver ----------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Build the preprocessing cache")
    ap.add_argument("--datasets", default="ABC,CFS,MESA")
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--limit", type=int, default=0, help="first N recordings per dataset")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--overwrite", action="store_true",
                    help="rebuild .npz files that already exist")
    args = ap.parse_args()

    datasets = [d.strip().upper() for d in args.datasets.split(",") if d.strip()]
    split = build_split(datasets, args.out_root)
    print(f"split (patient level, seed {SPLIT_SEED})")
    for ds in datasets:
        print(f"  {ds:5} train {len(split[ds]['train']):>4}  test {len(split[ds]['test']):>3}")

    tasks, skipped = [], 0
    for ds in datasets:
        for name in ("train", "test"):
            ids = split[ds][name]
            if args.limit:
                ids = ids[:args.limit]
            for sid in ids:
                p = os.path.join(args.out_root, ds, f"{sid}.npz")
                if os.path.exists(p) and not args.overwrite:
                    skipped += 1
                    continue
                tasks.append((ds, sid, name, args.out_root))

    print(f"\nprocessing {len(tasks)}" + (f"  ({skipped} already present, skipped)" if skipped else ""))
    if not tasks:
        return

    rows, failed, done, t0 = [], [], 0, time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        futures = [ex.submit(build_one, t) for t in tasks]
        for fut in as_completed(futures):
            r = fut.result()
            done += 1
            if r.get("error"):
                failed.append((r["dataset"], r["sid"]))
                print(f"  ! {r['dataset']}/{r['sid']}: {r['error'].splitlines()[-1]}")
            else:
                rows.append(r)
            if done % 25 == 0 or done == len(tasks):
                el = time.time() - t0
                print(f"  {done}/{len(tasks)}   elapsed {el/60:.1f} min   "
                      f"eta {el/done*(len(tasks)-done)/60:.1f} min")

    path = os.path.join(args.out_root, "index.csv")
    old = []
    if os.path.exists(path):
        with open(path) as f:
            old = [r for r in csv.DictReader(f)
                   if (r["dataset"], r["sid"]) not in {(x["dataset"], str(x["sid"]))
                                                       for x in rows}]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(old + rows, key=lambda x: (x["dataset"], str(x["sid"]))):
            w.writerow(r)

    print(f"\n{args.out_root}   ({len(failed)} failed)")
    print(f"{'':6}{'records':>9}{'windows':>12}{'possible':>12}{'loss':>8}{'size':>10}")
    for ds in datasets:
        v = [r for r in rows if r["dataset"] == ds]
        if not v:
            continue
        a = sum(r["n_windows_possible"] for r in v)
        b = sum(r["n_windows"] for r in v)
        print(f"{ds:6}{len(v):>9}{b:>12,}{a:>12,}{(a-b)/a*100:>7.1f}%"
              f"{sum(r['mb'] for r in v)/1000:>9.1f}GB")
    a = sum(r["n_windows_possible"] for r in rows)
    b = sum(r["n_windows"] for r in rows)
    if a:
        print(f"\ntotal  {b:,} windows of {a:,} possible   loss {(a-b)/a*100:.1f}%   "
              f"{sum(r['mb'] for r in rows)/1000:.1f}GB")

    # The disease axis is built from these events. A cohort that yields none
    # trains a model with two regions instead of four, and nothing downstream
    # raises, so say it here.
    silent = [r for r in rows if r["n_disease_events"] == 0]
    if silent:
        print(f"\nWARNING  {len(silent)} of {len(rows)} recordings carry no event "
              f"annotation.")
        print("         They contribute no disease region, so their mask holds "
              "only 0 and 1.")
        if len(silent) == len(rows):
            print("         Every recording. Check the \"events\" key in "
                  "DATASET_SPECS before training.")



if __name__ == "__main__":
    main()
