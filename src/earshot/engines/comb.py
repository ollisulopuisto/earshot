"""One phase for the whole mains family: what ``dehum`` runs first.

``DehumEngine`` looks for each harmonic of a buzz on its own, through the
speech, and most of them are too weak to be found that way. But they are not
independent: every one is a multiple of the same mains phase, and the pauses
show them all. So this fits one thing, the mains phase over time, to every
harmonic at once, and then reads off each harmonic's strength.

* **Warp.** The signal is resampled so that one mains cycle is always the same
  number of samples. Harmonics then sit exactly on spectral bins, however the
  mains drifts.
* **Weigh.** What lies between the harmonics is voice and room. Each harmonic
  in each frame counts by how little of that there is around it, so a pause
  says far more than a vowel; a frame that disagrees with the rest is a voice
  crossing the harmonic, and counts less still (Student's t weights).
* **Track.** The phase is the one that lines up all harmonics, held smooth
  because a power grid is heavy. Low harmonics find it, high ones sharpen it.
  A track can settle one cycle wrong, so several starts compete.
* **Subtract** one mains cycle, repeated along the phase.

``evidence`` is each harmonic's energy over what noise alone would leave, so
that noise reads about 1. EARS speech without hum never had three harmonics
over ``EVIDENCE`` in 148 fits, clean, gated, noisy and band-limited.
"""

from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from . import comb_mlx, cpu_thread_budget, mlx_gpu

FRAME, HOP = 8, 4  # mains cycles: 160 ms, enough to part harmonics 50 Hz apart
BESIDE = (-4, -3, 3, 4)  # bins from a harmonic to where only voice and room are
TOP_HZ = 10000.0
SEARCH_HZ = 1.0
START_HZ = 500.0  # the first search looks at the harmonics under this
OUTLIER = 2.0  # degrees of freedom of the t weights
# Per 80 ms frame, radians: a grid changing by a few hundredths of a hertz a
# second bends the phase by about this much.
PHASE_BEND = 0.003
# Coarse search: seconds averaged coherently, and how many hertz the frequency
# may move from one second to the next. Any one of these fails on some voice.
STARTS = ((2.0, 0.05), (1.0, 0.1), (2.0, 0.1), (2.0, 0.02))
ROUNDS = 4

SHORTEST_S = 2.0  # less says nothing about what is steady
EVIDENCE = 50.0
FEWEST = 3  # in a row, see present()
SUBTRACT_ABOVE = 12.0
# Hertz either side of a followed track, in the order they are tried.
FOLLOW_HZ = (0.0, -0.05, 0.05, -0.1, 0.1)
STRENGTH_S = 2.0  # a harmonic's strength is averaged over about this long

PAD = 12  # samples beside a signal that its spline is solved on
BLOCK = 1 << 14  # samples read at a time, so that they stay in the cache


class _Sound(NamedTuple):
    """A signal that will be read at one phase after another."""

    rate: float
    cubics: np.ndarray  # its spline: a + bt + ctt + dttt from each sample to the next
    on_gpu: object = None  # the same, where the GPU does the reading

    def at(self, where):
        """The signal between its samples."""
        out = np.empty(len(where))
        for i in range(0, len(where), BLOCK):
            t = where[i : i + BLOCK]
            whole = t.astype(np.int64)
            a, b, c, d = self.cubics.take(whole, axis=0).T
            t = t - whole
            out[i : i + BLOCK] = ((d * t + c) * t + b) * t + a
        return out


def _sound(x, rate) -> _Sound:
    """The spline is ``scipy.ndimage.map_coordinates``'s cubic with ``mode="nearest"``,
    which solves it again for every reading and takes twice as long to read."""
    from scipy import ndimage

    spline = ndimage.spline_filter(np.pad(x, PAD, mode="edge"), mode="nearest")
    before, here, after, beyond = (spline[PAD - 1 + i :][: len(x)] for i in range(4))
    cubics = np.empty((len(x), 4))
    cubics[:, 0] = (before + 4 * here + after) / 6
    cubics[:, 1] = (after - before) / 2
    cubics[:, 2] = (before - 2 * here + after) / 2
    cubics[:, 3] = (beyond - before) / 6 + (here - after) / 2
    return _Sound(rate, cubics, comb_mlx.on_gpu(cubics) if mlx_gpu.wanted() else None)


def _power(z):
    """``abs(z) ** 2`` without the square root in between."""
    return z.real**2 + z.imag**2


class _Frames(NamedTuple):
    phase: np.ndarray  # the signal was read at
    centres: np.ndarray  # of the frames, in cycles
    lines: np.ndarray  # harmonics 1, 2, ... per frame
    between: np.ndarray  # the power beside each of them

    def first(self, count):
        """(centres in cycles, harmonics 1..count per frame, weight of each)."""
        from scipy import ndimage

        between = ndimage.uniform_filter(self.between[:, :count], (1, 3), mode="nearest")
        weight = 1 / (between + 1e-3 * np.median(between, axis=0) + 1e-16)
        return self.centres, self.lines[:, :count].copy(), weight


def _frames(sound: _Sound, phase, count, at=None) -> _Frames:
    """``phase`` is that of every sample, or of the samples ``at``."""
    from scipy import fft

    at = np.arange(len(phase)) if at is None else at
    per_cycle = max(64, 2 ** int(np.ceil(np.log2(sound.rate / 50.0))))
    first, last = int(np.ceil(phase[0])), int(np.floor(phase[-1]))
    length = FRAME * per_cycle
    taper = np.hanning(length + 1)[:-1]
    taper /= taper.sum() / 2
    k = np.arange(1, count + 1) * FRAME
    if sound.on_gpu is not None:
        lines, between = comb_mlx.frames(sound.on_gpu, phase, at, taper, per_cycle,
                                         HOP * per_cycle, k, BESIDE)
        return _Frames(phase, first + np.arange(len(lines)) * HOP + FRAME / 2, lines, between)
    warped = sound.at(np.interp(np.arange(first * per_cycle, last * per_cycle) / per_cycle,
                                phase, at))
    pieces = np.lib.stride_tricks.sliding_window_view(warped, length)[:: HOP * per_cycle]
    lines = np.empty((len(pieces), count), complex)
    between = np.zeros((len(pieces), count))
    for i in range(0, len(pieces), 256):
        spectrum = fft.rfft(pieces[i : i + 256] * taper, axis=1)
        lines[i : i + 256] = spectrum[:, k]
        for offset in BESIDE:
            between[i : i + 256] += _power(spectrum[:, k + offset]) / len(BESIDE)
    centres = first + np.arange(len(pieces)) * HOP + FRAME / 2
    return _Frames(phase, centres, lines, between)


def _strength(lines, weight):
    """Weighted mean of each harmonic, and the weights that ignore outliers."""
    robust = weight
    for _ in range(5):
        mean = (robust * lines).sum(0) / robust.sum(0)
        robust = weight / (1 + weight * _power(lines - mean) / OUTLIER)
    return mean, robust


def _sums(frames, offsets, frequency):
    """Running weighted sums of the harmonics, one set per frequency offset."""
    centres, lines, weight = frames
    k = np.arange(1, lines.shape[1] + 1)
    turned = np.exp(-2j * np.pi * offsets[:, None, None] * centres[:, None] / frequency * k)
    lead = np.zeros((1, len(k)))
    total = np.cumsum(np.concatenate(
        [np.zeros((len(offsets), 1, len(k))), weight * lines * turned], axis=1), axis=1)
    return total, np.cumsum(np.vstack([lead, weight]), axis=0)


def _path(sums, grid, nominal, seconds, drift):
    """(cycle, frequency) along the likeliest path through ``grid``."""
    shortest = min(len(weight) for _, weight in sums) - 1
    span = min(shortest, int(seconds * nominal / HOP))
    step = max(1, span // 2)
    begin = np.arange(0, shortest - span + 1, step)
    # The log keeps one loud vowel on one harmonic from outvoting the rest.
    score = np.concatenate([
        np.log1p(_power(total[:, begin + span] - total[:, begin])
                 / (weight[begin + span] - weight[begin])).sum(-1)
        for total, weight in sums])
    move = ((grid[:, None] - grid[None]) / (drift * step * HOP / nominal)) ** 2
    best, back = score[:, 0], []
    for column in score.T[1:]:
        reach = best[None] - move
        back.append(reach.argmax(1))
        best = reach.max(1) + column
    path = [int(best.argmax())]
    for pointer in back[::-1]:
        path.append(int(pointer[path[-1]]))
    found = grid[path[::-1]]
    middle = (begin + span / 2) * HOP + FRAME / 2
    if len(found) > 1:  # keep drifting to the ends instead of stopping short
        slope = np.diff(found) / np.diff(middle)
        middle = np.r_[0.0, middle, middle[-1] + span]
        found = np.r_[found[0] - slope[0] * middle[1], found, found[-1] + slope[-1] * span]
    return middle, found


def _starts(sound, nominal):
    """A phase track per entry of ``STARTS``, from harmonics under ``START_HZ``."""
    fine = np.arange(-0.1, 0.1, 0.01)
    count = int(START_HZ / nominal)
    t = np.arange(len(sound.cubics)) / sound.rate
    bases = nominal + np.arange(-SEARCH_HZ, SEARCH_HZ + 0.01, 0.2)
    sums = [_sums(_frames(sound, base * t, count).first(count), fine, base) for base in bases]
    grid = np.concatenate([base + fine for base in bases])
    for seconds, drift in STARTS:
        middle, found = _path(sums, grid, nominal, seconds, drift)
        yield np.cumsum(np.interp(t, middle / nominal, found)) / sound.rate


def _again(sound, frames, nominal, seconds, drift):
    """The phase of ``frames`` searched once more around itself, where most of the drift
    is gone and a part that settled wrong shows as a frequency of its own."""
    grid = np.arange(-0.3, 0.301, 0.01)
    around = frames.first(int(START_HZ / nominal))
    middle, found = _path([_sums(around, grid, nominal)], grid, nominal, seconds, drift)
    turns = np.interp(frames.phase, middle + frames.centres[0] - FRAME / 2, found)
    return frames.phase + np.cumsum(turns) / sound.rate


def _likelihood(lines, weight):
    """How much better the harmonics are explained by hum than by noise."""
    mean, robust = _strength(lines, weight)
    solid = _power(mean) * robust.sum(0) > 8
    return float((np.log1p(weight * _power(lines) / OUTLIER)
                  - np.log1p(weight * _power(lines - mean) / OUTLIER))[:, solid].sum())


def _lock(sound, phase, nominal, counts) -> _Frames:
    """``phase`` refined on ever more harmonics, and the signal read at the result."""
    from scipy.linalg import solveh_banded

    width = max(counts[-1], int(START_HZ / nominal))
    # Followed once a millisecond, and between those it runs evenly: a grid's frequency
    # does not change in one. Moving it for every sample was half of what was left of the
    # work once the GPU read the frames (2026-12-29).
    each = np.arange(len(phase))
    at = np.r_[each[: -1 : max(1, round(sound.rate / 1000))], each[-1]]
    given, phase = phase, phase[at]
    frames, moved = _frames(sound, phase, width, at), False
    for count in counts:
        # As fine as the frames are: the GPU's are in 32 bits, and so is the work on them.
        k = np.arange(1, count + 1, dtype=frames.between.dtype)
        for _ in range(3):
            centres, lines, weight = frames.first(count)
            n = len(lines)
            bend = np.zeros((3, n))  # squared second difference, upper banded
            for offset, value in ((0, 1), (1, -2), (2, 1)):
                bend[2, offset : n - 2 + offset] += value**2
            bend[1, 1 : n - 1] -= 2
            bend[1, 2:] -= 2
            bend[0, 2:] = 1
            turn, robust, mean = np.zeros(n), weight, None
            for _ in range(8):
                # exp(-1j * k * turn) for k = 1, 2, 3, ...
                back = np.repeat(np.exp(-1j * turn).astype(lines.dtype)[:, None], count, axis=1)
                aligned = lines * np.multiply.accumulate(back, axis=1)
                if mean is not None:
                    robust = weight / (1 + weight * _power(aligned - mean) / OUTLIER)
                total = robust.sum(0)
                mean = (robust * aligned).sum(0) / total
                steer = mean * (_power(mean) * total > 8)
                pull = 2 * (robust * k**2 * _power(steer)).sum(1)
                error = 2 * (robust * k * np.imag(np.conj(steer) * aligned)).sum(1)
                system = bend / PHASE_BEND**2
                system[2] += pull + 1e-3
                turn = solveh_banded(system, pull * turn + error)
            # Without hum no harmonic is solid and nothing turns: most recordings,
            # and the frames just read serve every count.
            if turn.any():
                moved = True
                phase = phase + np.interp(phase, centres, turn) / (2 * np.pi)
                frames = _frames(sound, phase, width, at)
            if np.abs(turn).max() * count < 0.05:
                break
    whole = np.interp(each, at, phase) if moved else given
    return frames._replace(phase=whole)


class _Pair(NamedTuple):
    """A recording, and the slower copy that its low harmonics are found on."""

    full: _Sound
    slow: _Sound
    down: int


def _pair(x, rate) -> _Pair:
    from scipy import signal

    down = max(1, rate // 8000)
    full = _sound(x, rate)
    return _Pair(full, _sound(signal.resample_poly(x, 1, down), rate / down) if down > 1 else full,
                 down)


def fit(pair: _Pair, nominal: float):
    """(phase in cycles per sample, evidence, frames) of the best track."""
    full, slow, down = pair
    rate = full.rate
    top = int(min(TOP_HZ, 0.45 * rate) / nominal)
    early = [n for n in (8, 16, 32, 64) if n <= min(top, 0.4 * rate / down / nominal)]
    at_slow = np.arange(len(slow.cubics)) * down
    at_full = np.arange(len(full.cubics))

    def settle(start):
        frames = _lock(slow, start, nominal, early)
        _, lines, weight = frames.first(early[-1])
        return _likelihood(lines, weight), frames

    best = max((settle(start) for start in _starts(slow, nominal)), key=lambda one: one[0])
    for _ in range(ROUNDS):
        tried = max((settle(_again(slow, best[1], nominal, *how)) for how in STARTS[:2]),
                    key=lambda one: one[0])
        if tried[0] <= best[0] * 1.01:
            break
        best = tried
    found = best[1].phase
    phase = np.interp(at_full, at_slow, found)
    if at_full[-1] > at_slow[-1]:  # interp would stop the clock at the end
        slope = found[-1] - found[-2]
        tail = at_full > at_slow[-1]
        phase[tail] = found[-1] + (at_full[tail] - at_slow[-1]) * slope / down
    frames = _lock(full, phase, nominal, [n for n in (128, top) if early[-1] < n <= top]
                   or [min(top, early[-1])])
    centres, lines, weight = frames.first(top)
    mean, robust = _strength(lines, weight)
    return frames.phase, _power(mean) * robust.sum(0), (centres, lines, robust)


def present(evidence: np.ndarray) -> bool:
    """Whether the harmonics that stand out are a mains family.

    Most of them must stand in rows of ``FEWEST``: k, k+1, k+2, or every other
    one where a supply makes only odd harmonics. A held note is just as steady,
    but its harmonics land on this series here and there. Seven steady tones
    from 110 to 220 Hz had up to 59 harmonics over ``EVIDENCE`` and no two in a
    row; a tremolo adds a few rows. Hum down to 40 dB under the speech on eight
    EARS excerpts had at least four of its five in one.
    """
    solid = evidence > EVIDENCE
    in_row = np.zeros_like(solid)
    for step in (1, 2):
        for first in range(len(solid) - (FEWEST - 1) * step):
            row = slice(first, first + (FEWEST - 1) * step + 1, step)
            if solid[row].all():
                in_row[row] = True
    return in_row.any() and in_row.sum() >= 0.5 * solid.sum()


@functools.lru_cache(maxsize=8)
def _highpass(rate: int):
    from scipy import signal

    return signal.butter(4, 20.0 / (rate / 2), btype="high", output="sos")


def at_most(x: np.ndarray, rate: int) -> float:
    """The loudest a steady hum in ``x`` can be, dB: what is steady is there in the quietest
    moment too. A moment is 100 ms, whole cycles of both mains frequencies, so the answer
    does not depend on where in a cycle it falls. A gate breaks the promise."""
    from scipy import signal

    x = np.asarray(x, dtype=np.float64)
    power = signal.sosfiltfilt(_highpass(rate), x - x.mean()) ** 2
    total = np.concatenate([[0.0], np.cumsum(power)])
    long = min(len(x), rate // 10)
    starts = np.arange(0, len(x) - long + 1, max(1, rate // 50))
    return float(10 * np.log10(max(0.0, (total[starts + long] - total[starts]).min()) / long + 1e-20))


class Hum(NamedTuple):
    wave: np.ndarray  # the hum alone, to be subtracted
    harmonics: list[int]
    nominal: float
    # Cycles per sample, so the same track can be followed on the next piece of
    # the same recording rather than searched for again. Zero when unknown.
    frequency: float = 0.0


def strongest(x: np.ndarray, rate: int, nominals=(50.0, 60.0)) -> Hum | None:
    """The hum at whichever mains frequency has more harmonics, if any."""
    from scipy import signal

    if len(x) < SHORTEST_S * rate or not np.any(x):
        return None
    pair = _pair(signal.sosfiltfilt(_highpass(rate), x - x.mean()), rate)
    with ThreadPoolExecutor(min(cpu_thread_budget(), len(nominals))) as pool:
        found = pool.map(lambda nominal: _estimate(pair, nominal), nominals)
        return max(filter(None, found), key=lambda hum: len(hum.harmonics), default=None)


def _estimate(pair: _Pair, nominal: float) -> Hum | None:
    """The hum at ``nominal`` hertz, or None if there is none to speak of."""
    phase, evidence, (centres, lines, weight) = fit(pair, nominal)
    if not present(evidence):
        return None
    found = _hum_from(centres, lines, weight, phase, nominal, evidence)
    frequency = 0.0
    if len(phase) > 1:
        frequency = float((phase[-1] - phase[0]) / (len(phase) - 1))
    return found._replace(frequency=frequency)


def follow(pair: _Pair, nominal: float, frequency: float) -> Hum | None:
    """The hum at a track already found on this recording: no search, no refinement.

    ``frequency`` is in cycles per sample, as :class:`Hum` carries it. The
    strengths are still measured on this piece - a gain ride or a dimmer changes
    them - but the track itself is the one the first piece settled on, which is
    the whole saving: the candidate frequencies and the lock refinement are what
    cost the time.
    """
    full, _, _ = pair
    top = int(min(TOP_HZ, 0.45 * full.rate) / nominal)
    each = np.arange(len(full.cubics))
    # The mains drifts by tenths of a hertz over a recording, so a track taken at
    # the start can be off by the time the end of a long file is reached. A few
    # steps either side is enough to find it again - and is nothing like the
    # eleven candidates and the lock refinement this exists to avoid.
    for offset in FOLLOW_HZ:
        phase = (frequency + offset / full.rate) * each
        frames = _frames(full, phase, max(top, int(START_HZ / nominal)))
        centres, lines, weight = frames.first(top)
        mean, robust = _strength(lines, weight)
        evidence = _power(mean) * robust.sum(0)
        if present(evidence):
            return _hum_from(centres, lines, robust, phase, nominal, evidence)
    return None


def _hum_from(centres, lines, weight, phase, nominal: float, evidence) -> Hum:
    """The wave to subtract, from the strengths measured on this piece."""
    k = np.flatnonzero(evidence > SUBTRACT_ABOVE)
    # Strength may change slowly: a gain ride, a dimmer. One cycle is drawn for
    # every few seconds and neighbours are crossfaded.
    width = STRENGTH_S * nominal
    count = max(1, round((centres[-1] - centres[0]) / width)) + 1
    knots = np.linspace(centres[0], centres[-1], count)
    size = 4096
    cycles = np.empty((count, size + 1))
    sigma = width / 2
    # Beyond 40 standard deviations exp(-0.5 * 40**2) already rounds to
    # zero in float64. The sorted frame centres let us skip those rows.
    first = centres.searchsorted(knots - 40 * sigma)
    stop = centres.searchsorted(knots + 40 * sigma, side="right")
    lines = lines[:, k]
    weight = weight[:, k]
    for i, (knot, lo, hi) in enumerate(zip(knots, first, stop)):
        near = np.exp(-0.5 * ((centres[lo:hi] - knot) / sigma) ** 2)[:, None] * weight[lo:hi]
        total = near.sum(0)
        mean = (near * lines[lo:hi]).sum(0) / total
        # Taken down by what noise alone would have left in the mean.
        mean = mean * np.maximum(0, 1 - 2 / np.maximum(np.abs(mean) ** 2 * total, 1e-9))
        spectrum = np.zeros(size // 2 + 1, complex)
        spectrum[k + 1] = mean * size / 2
        cycles[i, :size] = np.fft.irfft(spectrum)
        cycles[i, size] = cycles[i, 0]
    from scipy.ndimage import map_coordinates

    row = np.interp(phase, knots, np.arange(count))
    hum = map_coordinates(cycles, [row, (phase % 1.0) * size], order=1, mode="nearest")
    return Hum(hum, [int(h) + 1 for h in k], nominal)
