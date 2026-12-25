"""Take out ticks: samples no neighbour predicts, replaced by what they predict.

    earshot restore talk.wav --engine declick

For digital ticks and crackle (buffer glitches, a bad cable) up to a couple of
milliseconds long. No model. Samples that are not part of a tick come back
exactly, but a clean recording is not always returned untouched: a dry mouth
clicks too, and the engine cannot tell whose click it is. It is therefore not
part of ``route``. Numbers: ``results/2026-12-23-declick-ears.json``.
"""

from __future__ import annotations

import numpy as np

from . import EngineError, Loaded, register
from .fillgaps import _solve

FRAME_S, ORDER = 0.030, 32
# A tick stands alone. The pulses of the vocal folds are as sudden, but one
# comes every 3 to 12 ms, so the prediction error is compared with the largest
# one on either side: beyond the tick itself, within a pitch period.
OWN_S, BESIDE_S = 0.0008, 0.012
# Ratio to call it a tick. At 3, 17 places in 10 s of clean EARS speech were
# replaced instead of 2, for 0.05 more PESQ on ticked speech (4 excerpts).
ALONE = 6.0
EDGE = 1.0  # a found tick extends for as long as the error exceeds its neighbours
LONGEST_S = 0.002
CONTEXT_S, FILL_ORDER = 0.020, 64
PASSES = 2  # the largest of two close ticks hides the other


def _error(x: np.ndarray, rate: int) -> np.ndarray:
    """What a short-term predictor does not foresee, sample by sample."""
    from scipy import signal
    from scipy.linalg import solve_toeplitz

    half = int(FRAME_S * rate) // 2
    size = 2 * half
    window = np.hanning(size + 1)[:-1]
    padded = np.pad(x, size)
    out = np.zeros(len(padded))
    for start in range(0, len(padded) - size + 1, half):
        frame = padded[start : start + size]
        if not frame.any():
            continue
        # Limited, so that the tick does not teach the predictor to expect it.
        limit = 6 * np.median(np.abs(frame)) + 1e-9
        power = np.abs(np.fft.rfft(np.clip(frame, -limit, limit) * window, 2 * size)) ** 2
        lags = np.fft.irfft(power)[: ORDER + 1]
        lags[0] = lags[0] * (1 + 1e-5) + 1e-14
        predictor = np.r_[1.0, -solve_toeplitz(lags[:ORDER], lags[1:])]
        lead = max(0, start - ORDER)
        out[start : start + size] += (
            signal.lfilter(predictor, 1, padded[lead : start + size])[-size:] * window)
    return np.abs(out[size:-size])


def ticks(x: np.ndarray, rate: int) -> list[tuple[int, int]]:
    """Where a tick begins and ends, in samples."""
    from scipy import ndimage

    own, beside = int(OWN_S * rate), int(BESIDE_S * rate)
    if len(x) < 6 * beside or not np.any(x):
        return []
    error = _error(x, rate)
    width = beside - own
    largest = ndimage.maximum_filter1d(error, width)
    shift = own + width // 2
    around = np.maximum(np.roll(largest, shift), np.roll(largest, -shift))
    ratio = error / (around + 1e-5 * np.sqrt(np.mean(x**2)) + 1e-9)
    ratio[: 2 * beside] = ratio[-2 * beside :] = 0.0  # nothing on one side to compare with
    seed = ratio > ALONE
    if not seed.any():
        return []
    whole = ndimage.binary_propagation(
        seed, mask=seed | ndimage.binary_closing(ratio > EDGE, np.ones(5)))
    labels, _ = ndimage.label(ndimage.binary_dilation(whole, iterations=2))
    found = [(part.start, part.stop) for part, in ndimage.find_objects(labels)]
    return [(a, b) for a, b in found if b - a <= LONGEST_S * rate]


class DeclickEngine:
    name = "declick"

    def __init__(self):
        self.repaired = 0

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        y = np.array(audio, dtype=np.float64).reshape(-1)
        out = np.array(audio, dtype=np.float32).reshape(-1)
        context = int(CONTEXT_S * rate)
        self.repaired = 0
        for _ in range(PASSES):
            found = ticks(y, rate)
            for start, stop in found:
                left, right = max(0, start - context), min(len(y), stop + context)
                filled = _solve(y[left:right], start - left, stop - left, FILL_ORDER)
                loudest = max(np.abs(y[left:start]).max(), np.abs(y[stop:right]).max())
                y[start:stop] = np.clip(filled, -loudest, loudest)
                out[start:stop] = y[start:stop]
            self.repaired += len(found)
            if not found:
                break
        return out


@register("declick")
def _load(argument: str) -> Loaded:
    if argument:
        raise EngineError(f"declick takes no options, got {argument!r}")
    return Loaded(DeclickEngine())
