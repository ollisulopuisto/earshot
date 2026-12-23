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
from typing import NamedTuple

import numpy as np

FRAME, HOP = 8, 4  # mains cycles: 160 ms, enough to part harmonics 50 Hz apart
TOP_HZ = 10000.0
SEARCH_HZ = 1.0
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
STRENGTH_S = 2.0  # a harmonic's strength is averaged over about this long


def _frames(x, phase, rate, count):
    """(centres in cycles, harmonics 1..count per frame, weight of each)."""
    from scipy import fft, ndimage

    per_cycle = max(64, 2 ** int(np.ceil(np.log2(rate / 50.0))))
    first, last = int(np.ceil(phase[0])), int(np.floor(phase[-1]))
    where = np.interp(np.arange(first * per_cycle, last * per_cycle) / per_cycle,
                      phase, np.arange(len(x)))
    warped = ndimage.map_coordinates(x, [where], order=3, mode="nearest")
    length = FRAME * per_cycle
    taper = np.hanning(length + 1)[:-1]
    taper /= taper.sum() / 2
    pieces = np.lib.stride_tricks.sliding_window_view(warped, length)[:: HOP * per_cycle]
    k = np.arange(1, count + 1) * FRAME
    lines = np.empty((len(pieces), count), complex)
    between = np.zeros((len(pieces), count))
    for i in range(0, len(pieces), 256):
        spectrum = fft.rfft(pieces[i : i + 256] * taper, axis=1)
        lines[i : i + 256] = spectrum[:, k]
        for offset in (-4, -3, 3, 4):
            between[i : i + 256] += np.abs(spectrum[:, k + offset]) ** 2 / 4
    between = ndimage.uniform_filter(between, (1, 3), mode="nearest")
    weight = 1 / (between + 1e-3 * np.median(between, axis=0) + 1e-16)
    return first + np.arange(len(pieces)) * HOP + FRAME / 2, lines, weight


def _strength(lines, weight):
    """Weighted mean of each harmonic, and the weights that ignore outliers."""
    robust = weight
    for _ in range(5):
        mean = (robust * lines).sum(0) / robust.sum(0)
        robust = weight / (1 + weight * np.abs(lines - mean) ** 2 / OUTLIER)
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
        np.log1p(np.abs(total[:, begin + span] - total[:, begin]) ** 2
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


def _starts(x, rate, nominal):
    """A phase track per entry of ``STARTS``, from harmonics under 500 Hz."""
    fine = np.arange(-0.1, 0.1, 0.01)
    t = np.arange(len(x)) / rate
    bases = nominal + np.arange(-SEARCH_HZ, SEARCH_HZ + 0.01, 0.2)
    sums = [_sums(_frames(x, base * t, rate, int(500 / nominal)), fine, base) for base in bases]
    grid = np.concatenate([base + fine for base in bases])
    for seconds, drift in STARTS:
        middle, found = _path(sums, grid, nominal, seconds, drift)
        yield np.cumsum(np.interp(t, middle / nominal, found)) / rate


def _again(x, phase, rate, nominal, seconds, drift):
    """``phase`` searched once more around itself, where most of the drift is
    gone and a part that settled wrong shows as a frequency of its own."""
    grid = np.arange(-0.3, 0.301, 0.01)
    frames = _frames(x, phase, rate, int(500 / nominal))
    middle, found = _path([_sums(frames, grid, nominal)], grid, nominal, seconds, drift)
    return phase + np.cumsum(np.interp(phase, middle + frames[0][0] - FRAME / 2, found)) / rate


def _likelihood(x, phase, rate, count):
    """How much better the harmonics are explained by hum than by noise."""
    _, lines, weight = _frames(x, phase, rate, count)
    mean, robust = _strength(lines, weight)
    solid = np.abs(mean) ** 2 * robust.sum(0) > 8
    return float((np.log1p(weight * np.abs(lines) ** 2 / OUTLIER)
                  - np.log1p(weight * np.abs(lines - mean) ** 2 / OUTLIER))[:, solid].sum())


def _lock(x, phase, rate, nominal, counts):
    """``phase`` refined on ever more harmonics."""
    from scipy.linalg import solveh_banded

    for count in counts:
        k = np.arange(1, count + 1)
        for _ in range(3):
            centres, lines, weight = _frames(x, phase, rate, count)
            n = len(lines)
            bend = np.zeros((3, n))  # squared second difference, upper banded
            for offset, value in ((0, 1), (1, -2), (2, 1)):
                bend[2, offset : n - 2 + offset] += value**2
            bend[1, 1 : n - 1] -= 2
            bend[1, 2:] -= 2
            bend[0, 2:] = 1
            turn, robust, mean = np.zeros(n), weight, None
            for _ in range(8):
                aligned = lines * np.exp(-1j * k * turn[:, None])
                if mean is not None:
                    robust = weight / (1 + weight * np.abs(aligned - mean) ** 2 / OUTLIER)
                total = robust.sum(0)
                mean = (robust * aligned).sum(0) / total
                steer = mean * (np.abs(mean) ** 2 * total > 8)
                pull = 2 * (robust * k**2 * np.abs(steer) ** 2).sum(1)
                error = 2 * (robust * k * np.imag(np.conj(steer) * aligned)).sum(1)
                system = bend / PHASE_BEND**2
                system[2] += pull + 1e-3
                turn = solveh_banded(system, pull * turn + error)
            phase = phase + np.interp(phase, centres, turn) / (2 * np.pi)
            if np.abs(turn).max() * count < 0.05:
                break
    return phase


def fit(x: np.ndarray, rate: int, nominal: float):
    """(phase in cycles per sample, evidence, frames) of the best track."""
    from scipy import signal

    # Low harmonics are found on a slower copy; it is most of the work.
    down = max(1, rate // 8000)
    slow = signal.resample_poly(x, 1, down) if down > 1 else x
    top = int(min(TOP_HZ, 0.45 * rate) / nominal)
    early = [n for n in (8, 16, 32, 64) if n <= min(top, 0.4 * rate / down / nominal)]
    at_slow = np.arange(len(slow)) * down
    at_full = np.arange(len(x))
    slow_rate = rate / down

    def settle(start):
        phase = _lock(slow, start, slow_rate, nominal, early)
        return _likelihood(slow, phase, slow_rate, early[-1]), phase

    best = max((settle(start) for start in _starts(slow, slow_rate, nominal)),
               key=lambda pair: pair[0])
    for _ in range(ROUNDS):
        tried = max((settle(_again(slow, best[1], slow_rate, nominal, *how)) for how in STARTS[:2]),
                    key=lambda pair: pair[0])
        if tried[0] <= best[0] * 1.01:
            break
        best = tried
    phase = np.interp(at_full, at_slow, best[1])
    if at_full[-1] > at_slow[-1]:  # interp would stop the clock at the end
        slope = best[1][-1] - best[1][-2]
        tail = at_full > at_slow[-1]
        phase[tail] = best[1][-1] + (at_full[tail] - at_slow[-1]) * slope / down
    phase = _lock(x, phase, rate, nominal, [n for n in (128, top) if early[-1] < n <= top]
                  or [min(top, early[-1])])
    centres, lines, weight = _frames(x, phase, rate, top)
    mean, robust = _strength(lines, weight)
    return phase, np.abs(mean) ** 2 * robust.sum(0), (centres, lines, robust)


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


class Hum(NamedTuple):
    wave: np.ndarray  # the hum alone, to be subtracted
    harmonics: list[int]
    nominal: float


def strongest(x: np.ndarray, rate: int, nominals=(50.0, 60.0)) -> Hum | None:
    """The hum at whichever mains frequency has more harmonics, if any."""
    found = [hum for nominal in nominals if (hum := estimate(x, rate, nominal))]
    return max(found, key=lambda hum: len(hum.harmonics), default=None)


def estimate(x: np.ndarray, rate: int, nominal: float) -> Hum | None:
    """The hum at ``nominal`` hertz, or None if there is none to speak of."""
    from scipy import signal

    if len(x) < SHORTEST_S * rate or not np.any(x):
        return None
    centred = signal.sosfiltfilt(_highpass(rate), x - x.mean())
    fitted = fit(centred, rate, nominal)
    phase, evidence, (centres, lines, weight) = fitted
    if not present(evidence):
        return None
    k = np.flatnonzero(evidence > SUBTRACT_ABOVE)
    # Strength may change slowly: a gain ride, a dimmer. One cycle is drawn for
    # every few seconds and neighbours are crossfaded.
    width = STRENGTH_S * nominal
    count = max(1, round((centres[-1] - centres[0]) / width)) + 1
    knots = np.linspace(centres[0], centres[-1], count)
    size = 4096
    cycles = np.empty((count, size + 1))
    for i, knot in enumerate(knots):
        near = np.exp(-0.5 * ((centres - knot) / (width / 2)) ** 2)[:, None] * weight[:, k]
        total = near.sum(0)
        mean = (near * lines[:, k]).sum(0) / total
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
