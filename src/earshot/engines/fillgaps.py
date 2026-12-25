"""Lost packets, filled from the voice on either side.

    earshot bench --engine fillgaps          # exact zeros and exact replays
    earshot bench --engine fillgaps:hidden   # also gaps a codec has blurred
    earshot bench --engine fillgaps:long     # also losses of up to 250 ms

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

``long`` goes on to ``LONG_GAP_S`` in the same way. A syllable that was lost is
not brought back: the voices on both sides are carried into the hole and die
away towards its middle, which is a dip where there was a hole. On EARS this
scored within 0.1 PESQ of cutting UniPASE's invented speech into the same holes,
and it cannot sound like somebody else (``results/2026-12-23-long-gaps-ears.json``).

An MP3 made of such a file leaves no exact zeros, and comfort noise leaves none
either. ``hidden`` looks for the hole itself: a drop and a return too sudden and
too deep for a mouth. It is not the default because it is a judgement, where a
run of zeros is a fact.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from . import EngineError, Loaded, register
from .declip import _runs

WINDOW = 32  # samples that must match before two places are the same
MARK_BITS = 20  # of a window's hash: a table that fits in the cache
MIN_GAP_S = 0.0025  # shorter runs of zeros also occur in quiet audio
MAX_GAP_S = 0.080
LONG_GAP_S = 0.250

CONTEXT_S = 0.060
ORDER_S = 0.020  # a pitch period down to 50 Hz
PASSES = 2
# For gaps past MAX_GAP_S, which reach further than one pitch period can say.
LONG_CONTEXT_S, LONG_ORDER_S = 0.120, 0.040

# Speech on both sides: the 10 ms next to the gap against the file's RMS over
# its non-zero samples. -20 dB.
BESIDE_S = 0.010
BESIDE_LEVEL = 0.1

# A concealed packet may be faded rather than cut. A 2 ms fade leaves an eighth
# of the level in the half millisecond beside the zeros and three eighths in
# the next; a voice crossing zero does the first now and then, seldom both.
FADE_S = 0.002
FADED = (0.25, 0.6)

# A hidden gap, in levels of 2 ms frames every millisecond. A stop consonant
# also goes quiet, but over ten milliseconds or so and to a murmur.
FRAME_S, STEP_S = 0.002, 0.001
HIDDEN_MIN_S = 0.008  # shorter dips are the pauses between glottal pulses
HIDDEN_DB = 24.0  # the middle of the hole, under the sound before and after
EDGE_DB = 20.0  # reached within EDGE_S of either edge
EDGE_S = 0.004
SPEECH_DB = 20.0  # both sides within this of the file's louder quarter
SMEAR_S = 0.002  # what a codec spreads across an edge, solved again as well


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
    # Sorting them all takes longer than the rest together, and nearly every recording
    # has no replay. A replay long enough to count covers a window of every ``apart``,
    # so when none of these has an equal there is nothing to sort for.
    apart = max(1, int(MIN_GAP_S * rate) - WINDOW + 1)
    marked = np.zeros(1 << MARK_BITS, dtype=bool)
    marked[code[::apart] >> (64 - MARK_BITS)] = True
    alike = code[varied]
    alike = np.sort(alike[marked[alike >> (64 - MARK_BITS)]])
    if not np.any(alike[1:] == alike[:-1]):
        return []
    order = varied[np.argsort(code[varied], kind="stable")]
    same = (code[order[1:]] == code[order[:-1]])
    later, lag = order[1:][same], (order[1:] - order[:-1])[same]
    near = lag <= MAX_GAP_S * rate
    lags = np.zeros(len(x), dtype=np.int64)
    lags[later[near]] = lag[near]
    found = []
    edges = np.flatnonzero(np.diff(np.r_[0, lags, 0]))
    for start, stop in pairwise(edges):
        back = int(lags[start])
        length = stop - start + WINDOW - 1
        if back and length >= max(MIN_GAP_S * rate, 0.9 * back):
            found.append((int(start), int(start + length)))
    return found


def gaps(audio: np.ndarray, rate: int, longest: float = MAX_GAP_S) -> list[tuple[int, int]]:
    """(start, stop) of each stretch that ``fillgaps`` would fill: a run of
    zeros up to ``longest`` seconds or a replayed buffer, inside speech."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    zero = x == 0.0
    sounding = np.count_nonzero(~zero)
    if not sounding:
        return []
    floor = BESIDE_LEVEL * np.sqrt(np.sum(x**2) / sounding)
    beside = int(BESIDE_S * rate)
    found = []
    for start, stop in sorted([*map(tuple, _runs(zero)), *replays(x, rate)]):
        if not MIN_GAP_S * rate <= stop - start <= longest * rate:
            continue
        before, after = x[max(0, start - beside) : start], x[stop : stop + beside]
        if min(len(before), len(after)) == beside and min(_rms(before), _rms(after)) >= floor:
            found.append((int(start), int(stop)))
    return found


def hidden_gaps(audio: np.ndarray, rate: int) -> list[tuple[int, int]]:
    """(start, stop) of holes in speech that are no longer exact zeros."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    step, frame = max(1, int(STEP_S * rate)), max(2, int(FRAME_S * rate))
    if len(x) < frame + step:
        return []
    total = np.r_[0.0, np.cumsum(x**2)]
    starts = np.arange(0, len(x) - frame, step)
    level = 10 * np.log10(np.maximum(total[starts + frame] - total[starts], 0) / frame + 1e-12)
    speech = np.percentile(level, 75) - SPEECH_DB
    beside, edge = round(BESIDE_S / STEP_S), round(EDGE_S / STEP_S)
    longest, shortest = round(MAX_GAP_S / STEP_S), round(HIDDEN_MIN_S / STEP_S)
    # The level beside a frame: a mean of the 10 ms before it, or after it.
    summed = np.r_[0.0, np.cumsum(level)]
    mean = (summed[beside:] - summed[:-beside]) / beside
    found, at = [], beside
    last = len(level) - beside - edge
    places = np.arange(beside, max(beside, last))
    sides = mean[places - beside]
    for place in places[(sides >= speech) & (level[places + edge] <= sides - EDGE_DB)]:
        if place < at:
            continue
        before = mean[place - beside]
        at = int(place)
        low = level[at : at + longest + 2 * edge] < before - EDGE_DB
        first = int(np.argmax(low))
        back = np.flatnonzero(~low[first:])
        if not len(back):
            continue
        begin, end = at + first, at + first + int(back[0])
        if shortest <= end - begin <= longest + edge and end + edge + beside <= len(level):
            after = mean[end + edge]
            middle = float(np.median(level[begin:end]))
            sudden = level[max(0, end - edge) : end].min() <= after - EDGE_DB
            if after >= speech and sudden and middle <= min(before, after) - HIDDEN_DB:
                # A frame is low only once all of it is in the hole.
                found.append((begin * step, min(len(x), (end - 1) * step + frame)))
                at = end + edge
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

    def __init__(self, hidden: bool = False, long: bool = False):
        self.filled = 0
        self.hidden = hidden
        self.longest = LONG_GAP_S if long else MAX_GAP_S
        if hidden or long:
            self.name = f"fillgaps({'hidden' if hidden else 'long'})"

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        found = gaps(x, rate, self.longest)
        smeared = set()
        if self.hidden:
            smear = int(SMEAR_S * rate)
            for a, b in hidden_gaps(x, rate):
                a, b = max(0, a - smear), min(len(x), b + smear)
                if all(b <= start or a >= stop for start, stop in found):
                    smeared.add((a, b))
            found = sorted([*found, *smeared])
        self.filled = len(found)
        if not found:
            return np.array(audio, dtype=np.float32).reshape(-1)
        y = x.copy()
        step, fade = int(FADE_S / 4 * rate), int(FADE_S * rate)
        # Zeros that will not be filled are not context either.
        silent = [(a, b) for a, b in _runs(x == 0.0) if b - a >= MIN_GAP_S * rate]
        for start, stop in found:
            far = stop - start > MAX_GAP_S * rate
            context = int((LONG_CONTEXT_S if far else CONTEXT_S) * rate)
            left = max([0, start - context, *(b for a, b in silent
                                              if b < start and (a, b) not in found)])
            right = min([len(x), stop + context, *(a for a, _ in silent if a > stop)])
            exact = (start, stop) not in smeared
            early = exact and _fades(x[max(0, start - 10 * step) : start][::-1], step)
            late = exact and _fades(x[stop : stop + 10 * step], step)
            start, stop = start - fade * early, stop + fade * late
            known = (start - left) + (right - stop)
            order = min(int((LONG_ORDER_S if far else ORDER_S) * rate), known // 3)
            if order < 10 or start <= left or stop >= right:
                continue
            filled = _solve(y[left:right], start - left, stop - left, order)
            # A predictor near instability must not shout over the voice.
            loudest = max(np.abs(y[left:start]).max(), np.abs(y[stop:right]).max())
            y[start:stop] = np.clip(filled, -loudest, loudest)
        return y.astype(np.float32)


@register("fillgaps")
def _load(argument: str) -> Loaded:
    if argument not in ("", "hidden", "long"):
        raise EngineError(f"fillgaps takes nothing, 'hidden' or 'long'; got {argument!r}")
    return Loaded(FillGapsEngine(hidden=argument == "hidden", long=argument == "long"))
