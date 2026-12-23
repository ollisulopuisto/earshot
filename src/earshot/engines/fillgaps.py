"""Lost packets, filled from the voice on either side.

    earshot bench --engine fillgaps

A remote track with a lost packet holds a run of exact zeros in the middle of
a word. Sixteen real files had this in up to 0.3 % of their speech (see
``platform-upload`` in ``earshot.degrade``). The voice on both sides is
intact, and over a few hundredths of a second a voice is predictable: the gap
is solved by least squares so that a linear predictor, fitted to 60 ms each
side and long enough to hold a pitch period, is surprised as little as
possible (Janssen, Veldhuis and Vries, 1986).

Everything outside a gap is returned exactly, except the two milliseconds next
to a gap that fades in and out rather than cutting. A file without gaps comes
back bit for bit.

Silence is not a gap. Zeros are filled only when they are short and have
speech on both sides; a platform's gated pauses stay as they are, and so does
anything longer than ``MAX_GAP_S``, where filling would be inventing speech.
"""

from __future__ import annotations

import numpy as np

from . import Loaded, register
from .declip import _runs

WINDOW = 32  # samples that must match before two places are the same
MIN_GAP_S = 0.0025  # shorter runs of zeros also occur in quiet audio
MAX_GAP_S = 0.080

CONTEXT_S = 0.060
ORDER_S = 0.020  # a pitch period down to 50 Hz
PASSES = 2

# Speech on both sides: the 10 ms next to the gap against the file's RMS over
# its non-zero samples. -20 dB.
BESIDE_S = 0.010
BESIDE_LEVEL = 0.1

# A concealed packet may be faded rather than cut. A 2 ms fade leaves an eighth
# of the level in the half millisecond beside the zeros and three eighths in
# the next; a voice crossing zero does the first now and then, seldom both.
FADE_S = 0.002
FADED = (0.25, 0.6)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def replays(x: np.ndarray, rate: int) -> list[tuple[int, int]]:
    """Where a buffer is played again instead of the next one arriving.

    A stretch that equals, bit for bit, the one just before it. A voice never
    does that, not even a held vowel, and neither does noise; silence can, so
    windows that hold a single value are not counted.
    """
    if len(x) < 2 * WINDOW:
        return []
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    # One hash per window, so that equal windows meet when sorted. An odd
    # multiplier has an inverse modulo 2**64, which slides the window exactly.
    odd = 0x9E3779B97F4A7C15
    power = np.cumprod(np.r_[np.uint64(1), np.full(len(x), odd, np.uint64)])
    inverse = np.cumprod(np.r_[np.uint64(1), np.full(len(x), pow(odd, -1, 2**64), np.uint64)])
    total = np.r_[np.uint64(0), np.cumsum((bits + np.uint64(1)) * power[:-1])]
    code = (total[WINDOW:] - total[:-WINDOW]) * inverse[: len(x) - WINDOW + 1]
    changes = np.r_[0, np.cumsum(np.diff(x) != 0)]
    varied = np.flatnonzero(changes[WINDOW - 1 :] - changes[: len(x) - WINDOW + 1] >= WINDOW // 2)
    order = varied[np.argsort(code[varied], kind="stable")]
    same = (code[order[1:]] == code[order[:-1]])
    later, lag = order[1:][same], (order[1:] - order[:-1])[same]
    near = lag <= MAX_GAP_S * rate
    lags = np.zeros(len(x), dtype=np.int64)
    lags[later[near]] = lag[near]
    found = []
    edges = np.flatnonzero(np.diff(np.r_[0, lags, 0]))
    for start, stop in zip(edges[:-1], edges[1:]):
        back = int(lags[start])
        length = stop - start + WINDOW - 1
        if back and length >= max(MIN_GAP_S * rate, 0.9 * back):
            found.append((int(start), int(start + length)))
    return found


def gaps(audio: np.ndarray, rate: int) -> list[tuple[int, int]]:
    """(start, stop) of each stretch that ``fillgaps`` would fill: a run of
    zeros or a replayed buffer, inside speech."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    zero = x == 0.0
    sounding = np.count_nonzero(~zero)
    if not sounding:
        return []
    floor = BESIDE_LEVEL * np.sqrt(np.sum(x**2) / sounding)
    beside = int(BESIDE_S * rate)
    found = []
    for start, stop in sorted([*map(tuple, _runs(zero)), *replays(x, rate)]):
        if not MIN_GAP_S * rate <= stop - start <= MAX_GAP_S * rate:
            continue
        before, after = x[max(0, start - beside) : start], x[stop : stop + beside]
        if min(len(before), len(after)) == beside and min(_rms(before), _rms(after)) >= floor:
            found.append((int(start), int(stop)))
    return found


def _fades(beside: np.ndarray, step: int) -> bool:
    """Whether ``beside``, read away from the gap, comes up from nothing."""
    level = _rms(beside[2 * step : 10 * step])
    return all(_rms(beside[i * step : (i + 1) * step]) < share * level
               for i, share in enumerate(FADED))


def _solve(frame: np.ndarray, start: int, stop: int, order: int) -> np.ndarray:
    """``frame[start:stop]`` as the rest of the frame predicts it."""
    from scipy.linalg import solve_toeplitz

    frame = frame.copy()
    n, missing = len(frame), stop - start
    taper = np.hanning(n + 2)[1:-1]
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    for _ in range(PASSES):
        power = np.abs(np.fft.rfft(frame * taper, size)) ** 2
        lags = np.fft.irfft(power)[: order + 1]
        lags[0] = lags[0] * (1 + 1e-7) + 1e-12
        predictor = np.r_[1.0, -solve_toeplitz(lags[:order], lags[1:])]
        kernel = np.correlate(predictor, predictor, "full")
        column = np.zeros(missing)
        reach = min(missing, order + 1)
        column[:reach] = kernel[order : order + reach]
        column[0] *= 1 + 1e-9
        known = frame.copy()
        known[start:stop] = 0.0
        rhs = -np.convolve(known, kernel)[order : order + n][start:stop]
        frame[start:stop] = solve_toeplitz(column, rhs)
    return frame[start:stop]


class FillGapsEngine:
    name = "fillgaps"

    def __init__(self):
        self.filled = 0

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        found = gaps(x, rate)
        self.filled = len(found)
        if not found:
            return np.array(audio, dtype=np.float32).reshape(-1)
        y = x.copy()
        context, step, fade = (int(s * rate) for s in (CONTEXT_S, FADE_S / 4, FADE_S))
        # Zeros that will not be filled are not context either.
        silent = [(a, b) for a, b in _runs(x == 0.0) if b - a >= MIN_GAP_S * rate]
        for start, stop in found:
            left = max([0, start - context, *(b for a, b in silent
                                              if b < start and (a, b) not in found)])
            right = min([len(x), stop + context, *(a for a, _ in silent if a > stop)])
            early = _fades(x[max(0, start - 10 * step) : start][::-1], step)
            late = _fades(x[stop : stop + 10 * step], step)
            start, stop = start - fade * early, stop + fade * late
            known = (start - left) + (right - stop)
            order = min(int(ORDER_S * rate), known // 3)
            if order < 10 or start <= left or stop >= right:
                continue
            filled = _solve(y[left:right], start - left, stop - left, order)
            # A predictor near instability must not shout over the voice.
            loudest = max(np.abs(y[left:start]).max(), np.abs(y[stop:right]).max())
            y[start:stop] = np.clip(filled, -loudest, loudest)
        return y.astype(np.float32)


@register("fillgaps")
def _load(argument: str) -> Loaded:
    return Loaded(FillGapsEngine())
