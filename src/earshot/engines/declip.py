"""Clipped peaks, rebuilt from what survived around them.

    earshot bench --engine declip          # sparse, then autoregressive
    earshot bench --engine declip:cubic    # the first version, for old results
    earshot bench --engine declip:hidden   # also clipping a codec has blurred

A clipped run is a plateau at the rail, with the waveform that should have
been there cut off. Two things are known about it: every sample outside the
plateau is exact, and every sample inside was at least as large as the rail.
Neither engine here uses a model, and both return everything that is not
clipped exactly. A file without clipping comes back bit for bit.

``declip`` rebuilds in two stages and averages them:

* **Sparse.** Voiced speech is a few ridges in a spectrogram, while clipping
  sprays distortion over all of it. The spectrogram is shrunk towards its
  ridges while it is held to the known samples and to the rail as a lower
  bound (persistent empirical Wiener shrinkage; Siedenburg, Kowalski and
  Doerfler, "Audio declipping with social sparsity", ICASSP 2014).
* **Autoregressive.** Shrinkage underestimates the weak upper spectrum. The
  gaps are solved again by least squares with a linear predictor fitted to
  the first stage's output (Janssen, Veldhuis and Vries, 1986), which knows
  the formants.

Averaging beat either stage alone on development speakers. Measured numbers
are in ``results/2026-12-23-declip-sparse-ears.json``, made by
``scripts/measure_declip.py``.

An MP3 made of a clipped file has no flat plateaus left: they wobble around the
rail by several per cent. ``declip:hidden`` finds the rail by where the peaks of
the waveform pile up, which a voice's own peaks never do, and takes everything
near it as cut off.

``declip:cubic`` draws a cubic through each plateau of up to 3 ms. Results
stored under the name ``declip`` are its results.
"""

from __future__ import annotations

import numpy as np

from . import EngineError, Loaded, register

# A plateau: at least this many consecutive samples at the rail.
MIN_RUN = 3

# Within this fraction of the file's peak counts as "at the rail". Real
# converters clip a hair under full scale, not exactly on it.
RAIL_FRACTION = 0.999

# Samples of context either side used for the fit.
CONTEXT = 12

# Longer plateaus are not redrawn by the cubic. 3 ms is about a quarter-period
# of a 80 Hz fundamental.
MAX_RUN_S = 0.003

# What tells a plateau from the top of a slow wave, which also stays within
# RAIL_FRACTION for a few samples: a plateau is this flat all along, but for a
# sample at each end, and a rounded top only for the middle third.
FLAT_FRACTION = 0.9999

# Past this a plateau is not a flattened voice but a stuck converter or a
# constant: it is more than half a period of any voice.
MAX_SPARSE_RUN_S = 0.010

# The settings below were chosen on EARS speakers p001-p003 at 6, 12 and 18 dB
# of overload; p004 was held out (results/2026-12-23-declip-sparse-ears.json).
WINDOW_S = 0.064
ITERATIONS = 100
NEIGHBOURHOOD = (3, 3)  # frames, bins
THRESHOLDS = (1e-1, 1e-4)  # of the largest coefficient, first to last pass
MOMENTUM = 0.9
AR_WINDOW_S = 0.0213
AR_ORDER = 32  # at 48 kHz; scaled down with the rate

# Hidden clipping. Peaks of the waveform are counted in bins this wide, relative
# to the loudest; one bin holding PILE_UP times its lower neighbours is a rail.
# On EARS and seven podcast tracks healthy speech stayed at 1.1 or below, and
# 6 dB of clipping through a 128 kbit/s MP3 gave 3.5 to 15 (2026-12-23).
PEAK_SPACING_S = 0.0007
LOWEST_PEAK = 0.3
PILE_BIN = 0.04
PILE_UP = 3.0
MIN_PILED = 20  # peaks; fewer say nothing about how peaks are spread
# Of the rail: where the wobble of a blurred plateau ends. 0.8, 0.86 and 0.92 were
# tried on four EARS speakers; at 14 dB the lowest was best on every one.
BLUR = 0.80
# 16-bit audio this quiet has under 200 levels to choose from, and its peaks pile
# up on them. Near-silence in a real call looked clipped until this was added.
QUIETEST_TOP = 0.005

# Processed in blocks so that a whole episode at once does not need its whole
# spectrogram in memory.
BLOCK_S = 10.0


def _runs(mask: np.ndarray):
    """(start, stop) of each run of True."""
    edges = np.empty(len(mask) + 1, dtype=np.bool_)
    edges[0] = mask[0] if mask.size else False
    edges[-1] = mask[-1] if mask.size else False
    np.not_equal(mask[1:], mask[:-1], out=edges[1:-1])
    # False sentinels at both ends make the transitions alternate start/stop.
    changes = np.flatnonzero(edges)
    return zip(changes[::2], changes[1::2])


class DeclipEngine:
    """The cubic: short plateaus only, each on its own."""

    name = "declip"

    def __init__(self):
        self.repaired = 0

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        from scipy.interpolate import CubicSpline

        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        y = x.copy()
        self.repaired = 0
        peak = np.max(np.abs(x)) if len(x) else 0.0
        if peak <= 0:
            return y.astype(np.float32)
        longest = max(MIN_RUN, int(MAX_RUN_S * rate))
        rail = peak * RAIL_FRACTION

        for sign in (1.0, -1.0):
            at_rail = sign * x >= rail
            for start, stop in _runs(at_rail):
                length = stop - start
                if length < MIN_RUN or length > longest:
                    continue
                left = np.arange(max(0, start - CONTEXT), start)
                right = np.arange(stop, min(len(x), stop + CONTEXT))
                # The context must itself be unclipped, or the fit is fitted
                # to another plateau.
                left = left[sign * x[left] < rail]
                right = right[sign * x[right] < rail]
                if len(left) < 3 or len(right) < 3:
                    continue
                known = np.concatenate([left, right])
                fit = CubicSpline(known, x[known])
                inside = np.arange(start, stop)
                guess = fit(inside)
                # Never back inside the rail: the true value was at least
                # as large as what was recorded.
                y[inside] = sign * np.maximum(sign * guess, sign * x[inside])
                self.repaired += length
        return y.astype(np.float32)


class _Frames:
    """A tight windowed Fourier frame: ``synthesis(analysis(x)) == x``."""

    def __init__(self, n: int, window: int):
        self.n, self.window, self.hop = n, window, window // 4
        self.count = -(-(n + window) // self.hop) + 1
        self.padded = (self.count - 1) * self.hop + window
        taper = np.hanning(window + 1)[:-1]
        self.taper = (taper / np.sqrt(np.sum(taper**2) / self.hop)).astype(np.float32)

    def analysis(self, x: np.ndarray) -> np.ndarray:
        from scipy import fft

        padded = np.zeros(self.padded, np.float32)
        padded[self.window : self.window + self.n] = x
        frames = np.lib.stride_tricks.sliding_window_view(padded, self.window)[:: self.hop]
        return fft.rfft(frames * self.taper, axis=1, norm="ortho")

    def synthesis(self, spectrum: np.ndarray) -> np.ndarray:
        from scipy import fft

        frames = fft.irfft(spectrum, self.window, axis=1, norm="ortho") * self.taper
        out = np.zeros(self.padded, np.float32)
        # Every fourth frame abuts the next, so they are added as one piece.
        for offset in range(4):
            piece = frames[offset::4]
            start = offset * self.hop
            out[start : start + piece.size] += piece.reshape(-1)
        return out[self.window : self.window + self.n]


def _sparse(x: np.ndarray, high: np.ndarray, low: np.ndarray, rate: int) -> np.ndarray:
    """The sparsest spectrogram that agrees with what is known of ``x``."""
    from scipy.fft import next_fast_len
    from scipy.ndimage import uniform_filter

    x = x.astype(np.float32)
    # 44.1 kHz would land on 8 x 353 samples and take twice as long.
    frames = _Frames(len(x), 4 * next_fast_len(max(4, round(WINDOW_S * rate / 4))))
    shrunk = frames.analysis(x)
    ahead = shrunk.copy()
    largest = float(np.abs(shrunk).max())
    for threshold in largest * np.geomspace(*THRESHOLDS, ITERATIONS):
        miss = x - frames.synthesis(ahead)
        # Beyond the rail is no error: that is where the true value was.
        miss[high] = np.maximum(miss[high], 0)
        miss[low] = np.minimum(miss[low], 0)
        ahead += frames.analysis(miss)
        energy = uniform_filter(ahead.real**2 + ahead.imag**2, NEIGHBOURHOOD, mode="constant")
        keep = np.maximum(0, 1 - threshold**2 / np.maximum(energy, 1e-20))
        previous, shrunk = shrunk, ahead * keep
        ahead = shrunk + MOMENTUM * (shrunk - previous)
    return frames.synthesis(shrunk).astype(np.float64)


def _autoregressive(x: np.ndarray, start: np.ndarray, high: np.ndarray,
                    low: np.ndarray, rate: int) -> np.ndarray:
    """``start`` with its clipped samples solved again by linear prediction."""
    from scipy.linalg import solve_toeplitz

    window = max(64, 2 * round(AR_WINDOW_S * rate / 2))
    hop = window // 2
    order = int(np.clip(round(AR_ORDER * rate / 48000), 10, AR_ORDER))
    taper = np.hanning(window + 2)[1:-1]
    clipped = high | low
    total, weight = np.zeros(len(x)), np.zeros(len(x))
    if len(x) < window:
        return start
    for begin in sorted({*range(0, len(x) - window, hop), len(x) - window}):
        here = slice(begin, begin + window)
        gaps = np.flatnonzero(clipped[here])
        # With four fifths missing the predictor only echoes the first stage.
        if not len(gaps) or len(gaps) > 0.8 * window:
            continue
        frame = start[here].copy()
        tapered = frame * taper
        lags = np.correlate(tapered, tapered, "full")[window - 1 : window + order]
        lags[0] = lags[0] * (1 + 1e-9) + 1e-12
        predictor = np.r_[1.0, -solve_toeplitz(lags[:order], lags[1:])]
        kernel = np.correlate(predictor, predictor, "full")
        column = np.zeros(window)
        column[: order + 1] = kernel[order:]
        normal = column[np.abs(gaps[:, None] - gaps[None])]
        normal[np.diag_indices(len(gaps))] += 1e-9 * column[0]
        rail = x[here][gaps]
        sign = np.where(high[here][gaps], 1.0, -1.0)
        # A sample the solve leaves inside the rail is pinned to the rail and
        # the others are solved again around it.
        free = np.ones(len(gaps), dtype=bool)
        for _ in range(4):
            known = frame.copy()
            known[gaps] = np.where(free, 0.0, rail)
            rhs = -np.convolve(known, kernel)[order : order + window][gaps[free]]
            value = rail.copy()
            value[free] = np.linalg.solve(normal[np.ix_(free, free)], rhs)
            inside = sign * value < sign * rail
            frame[gaps] = np.where(inside, rail, value)
            free &= ~inside
            if not inside.any() or not free.any():
                break
        total[here] += frame * taper
        weight[here] += taper
    out = start.copy()
    solved = clipped & (weight > 0)
    out[solved] = total[solved] / weight[solved]
    return out


def _at_rail(x: np.ndarray, longest: int) -> np.ndarray:
    """Samples cut off at the upper rail, which need not mirror the lower one:
    a preamp with a DC offset flattens one side sooner than the other."""
    none = np.zeros(len(x), dtype=bool)
    top = float(np.max(x)) if len(x) else 0.0
    if top <= 0:
        return none
    mask = x >= RAIL_FRACTION * top
    plateau = False
    for start, stop in _runs(mask):
        if stop - start > longest:
            mask[start:stop] = False
            continue
        flat = np.count_nonzero(x[start:stop] >= FLAT_FRACTION * top)
        plateau |= flat >= max(MIN_RUN, stop - start - 2)
    # Any file has one sample at its peak; only a plateau says "clipped". Once
    # one has, the shorter touches of the rail were cut off as well.
    return mask if plateau else none


def clipped(audio: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Which samples ``declip`` would rebuild: at the upper rail, at the lower."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    longest = max(MIN_RUN, int(MAX_SPARSE_RUN_S * rate))
    return _at_rail(x, longest), _at_rail(-x, longest)


def _blurred_rail(x: np.ndarray, rate: int) -> float | None:
    """The level at which the upper peaks of ``x`` pile up, if they do."""
    from scipy.signal import find_peaks

    top = float(np.percentile(x, 99.99)) if len(x) else 0.0
    if top < QUIETEST_TOP:
        return None
    places, _ = find_peaks(x, height=LOWEST_PEAK * top,
                           distance=max(1, int(PEAK_SPACING_S * rate)))
    count, edges = np.histogram(x[places] / top, bins=np.arange(LOWEST_PEAK, 1.6, PILE_BIN))
    fullest = 3 + int(np.argmax(count[3:]))
    below = max(1.0, float(np.median(count[max(0, fullest - 5) : fullest])))
    if count[fullest] < MIN_PILED or count[fullest] < PILE_UP * below:
        return None
    return top * float(edges[fullest] + PILE_BIN / 2)


def hidden_clipped(audio: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Samples near a rail that a codec has blurred, upper and lower, and the
    signal with those samples set to the least they can have been."""
    x = np.array(audio, dtype=np.float64).reshape(-1)
    longest = max(MIN_RUN, int(MAX_SPARSE_RUN_S * rate))
    masks = []
    for sign in (1.0, -1.0):
        rail = _blurred_rail(sign * x, rate)
        mask = np.zeros(len(x), dtype=bool)
        if rail is not None:
            mask = sign * x >= BLUR * rail
            for start, stop in _runs(mask.copy()):
                if stop - start > longest:
                    mask[start:stop] = False
            x[mask] = sign * BLUR * rail
        masks.append(mask)
    return masks[0], masks[1], x


def rebuild(x: np.ndarray, high: np.ndarray, low: np.ndarray, rate: int) -> np.ndarray:
    """``x`` with the samples in ``high`` and ``low`` drawn again. What ``x`` holds
    there is taken as the least they can have been, and the rest as exact."""
    either = high | low
    peak = np.max(np.abs(x))
    x = x / peak
    y = x.copy()
    block, margin = int(BLOCK_S * rate), 2 * int(WINDOW_S * rate)
    for begin in range(0, len(x), block):
        hits = begin + np.flatnonzero(either[begin : begin + block])
        if not len(hits):
            continue
        # Only as much around the clipping as the windows reach.
        here = slice(max(0, hits[0] - margin), hits[-1] + 1 + margin)
        sparse = _sparse(x[here], high[here], low[here], rate)
        # The predictor must see the exact samples where there are any.
        sparse = np.where(either[here], sparse, x[here])
        sparse[high[here]] = np.maximum(sparse[high[here]], x[here][high[here]])
        sparse[low[here]] = np.minimum(sparse[low[here]], x[here][low[here]])
        solved = _autoregressive(x[here], sparse, high[here], low[here], rate)
        # Least squares can run away in a long gap; the shrinkage cannot.
        solved = np.clip(solved, -2 * np.abs(sparse), 2 * np.abs(sparse))
        y[hits] = 0.5 * (sparse + solved)[hits - here.start]
    return peak * y


class SparseDeclipEngine:
    # Not "declip": results stored under that name are the cubic's.
    name = "declip(sparse)"

    def __init__(self, hidden: bool = False):
        self.repaired = 0
        self.hidden = hidden
        if hidden:
            self.name = "declip(hidden)"

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        self.repaired = 0
        peak = np.max(np.abs(x)) if len(x) else 0.0
        if peak <= 0:
            return x.astype(np.float32)
        high, low = clipped(x, rate)
        if self.hidden and not (high.any() or low.any()):
            high, low, x = hidden_clipped(x, rate)
        either = high | low
        if not either.any():
            return np.array(audio, dtype=np.float32).reshape(-1)
        y = np.array(audio, dtype=np.float64).reshape(-1)
        y[either] = rebuild(x, high, low, rate)[either]
        self.repaired = int(np.count_nonzero(either))
        return y.astype(np.float32)


@register("declip")
def _load(argument: str) -> Loaded:
    if argument not in ("", "cubic", "hidden"):
        raise EngineError(f"declip takes nothing, 'cubic' or 'hidden'; got {argument!r}")
    if argument == "cubic":
        return Loaded(DeclipEngine())
    return Loaded(SparseDeclipEngine(hidden=argument == "hidden"))
