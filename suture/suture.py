"""SUTURE: assemble generated ECG windows into one continuous ECG.

Edge trimming keeps samples DELTA_L .. L-DELTA_R-1 of every window; the kept
length SIGMA is also the inference stride, so the pieces meet exactly.
Piece-level alignment then moves each piece's median toward a slowly varying
target with a monotone piecewise-linear amplitude map that fixes the piece's
minimum, maximum and QRS anchor.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
sys.path.insert(0, os.path.join(ROOT, "preprocessing"))
from total_preprocessing import TARGET_FS as FS, detect_beats, minmax_windows  # noqa: E402

with open(os.path.join(ROOT, "configs", "suture.json")) as f:
    CONFIG = json.load(f)
L = CONFIG["L"]
DELTA_L, DELTA_R = CONFIG["delta_l"], CONFIG["delta_r"]
SIGMA = L - DELTA_L - DELTA_R
ETA = CONFIG["eta"]
THETA = CONFIG["theta"]
M = round(CONFIG["baseline_sec"] * FS / SIGMA)
G_MIN, G_MAX = CONFIG["g_min"], CONFIG["g_max"]


def ppg_windows(p):
    """Length-L windows of p starting at every n*SIGMA, each min-max scaled to [-1, 1]."""
    return minmax_windows(np.lib.stride_tricks.sliding_window_view(p, L)[::SIGMA])


def trim(windows):
    """Edge trimming: keep each window's centre piece and join the pieces."""
    return np.asarray(windows, dtype=np.float64)[:, DELTA_L:L - DELTA_R].reshape(-1)


def qrs_anchor(piece, peaks, mu, lo, hi):
    """Stage 2: the anchor kappa of one piece."""
    amp = piece[peaks]
    min_excursion = THETA * (hi - lo)
    pos = amp[amp - mu >= min_excursion]
    neg = amp[mu - amp >= min_excursion]
    if len(pos) and (not len(neg) or np.median(pos - mu) >= np.median(mu - neg)):
        return float(np.quantile(pos, 0.10))
    if len(neg):
        return float(np.quantile(neg, 0.90))
    return hi if hi - mu >= mu - lo else lo


def baseline_targets(mu):
    """Stage 3: average of the M medians around each piece, ends replicated."""
    left = M // 2
    padded = np.pad(mu, (left, M - 1 - left), mode="edge")
    return np.convolve(padded, np.ones(M), mode="valid") / M


def warp(piece, mu, target, kappa, lo, hi):
    """Stages 3-5: clip the target to the gain limits and map mu to it."""
    eps = max((hi - lo) * 1e-12, np.finfo(np.float64).eps)
    if not lo + eps < mu < hi - eps:
        return piece
    a, b = (kappa, hi) if kappa < mu else (lo, kappa)
    tau = np.clip(target,
                  max(a + G_MIN * (mu - a), b - G_MAX * (b - mu)),
                  min(a + G_MAX * (mu - a), b - G_MIN * (b - mu)))
    if lo + eps < kappa < mu:
        xs, ys = [lo, kappa, mu, hi], [lo, kappa, tau, hi]
    elif mu < kappa < hi - eps:
        xs, ys = [lo, mu, kappa, hi], [lo, tau, kappa, hi]
    else:
        xs, ys = [lo, mu, hi], [lo, tau, hi]
    return np.interp(piece, xs, ys)


def align(y, rpeaks):
    """Piece-level alignment of the trimmed ECG y, given its R peaks."""
    pieces = y.reshape(-1, SIGMA)
    mu = np.median(pieces, axis=1)
    lo, hi = pieces.min(axis=1), pieces.max(axis=1)
    kappa = np.empty(len(pieces))
    for n in range(len(pieces)):
        start = n * SIGMA
        local = rpeaks[(rpeaks >= start + ETA) & (rpeaks < start + SIGMA - ETA)] - start
        kappa[n] = qrs_anchor(pieces[n], local, mu[n], lo[n], hi[n])
    target = baseline_targets(mu)
    return np.concatenate([warp(pieces[n], mu[n], target[n], kappa[n], lo[n], hi[n])
                           for n in range(len(pieces))]).astype(np.float32)


def suture(windows):
    """(J, L) generated windows -> continuous ECG of J*SIGMA samples."""
    y = trim(windows)
    return align(y, detect_beats(y, "ecg", FS))
