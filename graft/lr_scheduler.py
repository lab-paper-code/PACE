# -*- coding: utf-8 -*-
"""Linear warmup + cosine annealing LR schedule, on top of PyTorch LambdaLR.

Adapted from the scheduler proposed in https://github.com/DebadityaQU/RDDM/pull/6,
with bounds checking (T_max > T_warmup >= 0), support for zero warmup, a floor
at min_multiplier past the last step, and an optional absolute min_lr.

    scheduler = CosineAnnealingLRWarmup(optim, T_max=1000, T_warmup=20)
"""

from __future__ import annotations

import math
from functools import partial
from typing import Callable, List

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def _cosine_value(p: float, *, min_multiplier: float) -> float:
    """Cosine decay from 1 to min_multiplier over p in [0, 1].

    p = 0 gives 1.0, p = 1 gives min_multiplier.
    """
    cos_part = 0.5 * (1.0 + math.cos(math.pi * p))  # 0→1:1→0
    return min_multiplier + (1.0 - min_multiplier) * cos_part


def _cosine_decay_warmup(
    step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    min_multiplier: float = 0.0,
) -> float:
    """Linear warmup 0 -> 1, then cosine decay 1 -> min_multiplier.

    `step` is whatever LambdaLR passes in.
    """
    if total_steps <= 0:
        raise ValueError(f"'total_steps' must be > 0, got {total_steps}")
    if warmup_steps < 0:
        raise ValueError(f"'warmup_steps' must be >= 0, got {warmup_steps}")
    if total_steps <= warmup_steps:
        raise ValueError(
            f"'total_steps'({total_steps}) must be > 'warmup_steps'({warmup_steps})"
        )
    if not (0.0 <= min_multiplier <= 1.0):
        raise ValueError(f"'min_multiplier' must be in [0,1], got {min_multiplier}")

    # Hold the floor past the end of the schedule.
    if step >= total_steps:
        return float(min_multiplier)

    # No warmup.
    if warmup_steps == 0:
        p = min(max(step / total_steps, 0.0), 1.0)
        return _cosine_value(p, min_multiplier=min_multiplier)

    # Warmup phase.
    if step <= warmup_steps:
        return float(step) / float(warmup_steps)

    # Cosine decay phase.
    p = (step - warmup_steps) / (total_steps - warmup_steps)
    p = min(max(p, 0.0), 1.0)
    return _cosine_value(p, min_multiplier=min_multiplier)


def CosineAnnealingLRWarmup(
    optimizer: Optimizer,
    T_max: int,
    T_warmup: int = 0,
    *,
    min_lr: float | None = None,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    CosineAnnealingLRWarmup(optim, T_max=..., T_warmup=...)

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
    T_max : int
        Total number of steps the schedule spans.
    T_warmup : int, optional
        Warmup steps (default 0).
    min_lr : float or None, optional
        Absolute lr floor. None lets the lr decay to zero.
    last_epoch : int, optional
        Passed through to LambdaLR (default -1).

    Returns
    -------
    torch.optim.lr_scheduler.LambdaLR
    """

    total_steps = T_max
    warmup_steps = T_warmup

    if min_lr is None:
        fn = partial(
            _cosine_decay_warmup,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_multiplier=0.0,
        )
        return LambdaLR(optimizer, lr_lambda=fn, last_epoch=last_epoch)

    # With min_lr given, the multiplier depends on each group's base_lr.
    base_lrs: List[float] = [g["lr"] for g in optimizer.param_groups]

    def make_lambda(base_lr: float) -> Callable[[int], float]:
        if base_lr == 0:
            return lambda step: 0.0
        min_mult = max(min_lr / base_lr, 0.0)
        return partial(
            _cosine_decay_warmup,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_multiplier=min_mult,
        )

    fns = [make_lambda(blr) for blr in base_lrs]
    return LambdaLR(optimizer, lr_lambda=fns, last_epoch=last_epoch)


__all__ = ["CosineAnnealingLRWarmup"]
