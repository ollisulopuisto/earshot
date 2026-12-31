"""``comb``'s heaviest step on the GPU of an Apple Mac, through MLX.

Reading the signal at a new phase and transforming its frames was 60 to 75 % of the time of
the hum search, and it is the same small sum for every sample. The rest stays on the
processor: refining the phase waits for its own result eight times a round, and was slower
on the GPU for ten seconds of sound (M1 Max, 2026-12-29).

A GPU has no 64-bit numbers, and in 32 a position in a minute of sound is off by up to an
eighth of a sample. So a position is a whole number and the way on from there.
"""

from __future__ import annotations

import numpy as np

from .mlx_gpu import mlx

KNOTS = 8  # per mains cycle; between them the phase is taken to run evenly


def on_gpu(cubics: np.ndarray):
    """The spline of a signal, for ``frames``."""
    mx = mlx()
    there = mx.array(cubics.astype(np.float32))
    mx.eval(there)  # now: another thread may be the first to use it
    return there


def frames(cubics, phase: np.ndarray, at: np.ndarray, taper: np.ndarray, per_cycle: int, hop: int,
           lines: np.ndarray, beside: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The bins ``lines`` of every frame, and the mean power of the bins ``beside`` them."""
    mx = mlx()
    first, last = int(np.ceil(phase[0])), int(np.floor(phase[-1]))
    knots = np.interp(np.arange(first * KNOTS, last * KNOTS + 1) / KNOTS, phase, at)
    whole = np.floor(knots[:-1])
    start = mx.array((knots[:-1] - whole).astype(np.float32))[:, None]
    stride = mx.array(np.diff(knots).astype(np.float32))[:, None]
    t = start + stride * (mx.arange(per_cycle // KNOTS) * (KNOTS / per_cycle))
    further = mx.floor(t)
    t = t - further
    sample = mx.array(whole.astype(np.int32))[:, None] + further.astype(mx.int32)
    a, b, c, d = mx.moveaxis(cubics[mx.minimum(sample, len(cubics) - 1)], -1, 0)
    warped = (((d * t + c) * t + b) * t + a).reshape(-1)
    length = len(taper)
    count = (len(warped) - length) // hop + 1
    spectrum = mx.fft.rfft(mx.as_strided(warped, (count, length), (hop, 1))
                           * mx.array(taper.astype(np.float32)), axis=1)
    k = mx.array(lines.astype(np.int32))
    between = sum(mx.square(z.real) + mx.square(z.imag)
                  for z in (spectrum[:, k + offset] for offset in beside)) / len(beside)
    found = spectrum[:, k]
    mx.eval(found, between)
    return np.array(found), np.array(between)
