"""Narrow peaks turned down, only while they stick out.

    earshot bench --engine deresonate
    earshot bench --engine deresonate:3     # at most 3 dB

The idea of oeksound's Soothe, suggested by the owner (2026-12-23), written from
the idea alone: no code or output of it was used. A search the same day found
commercial versions and no open one.

In every frame the spectrum is smoothed twice, narrowly and over ``BROAD_OCTAVES``.
Where the narrow curve stands more than ``THRESHOLD_DB`` above the broad one,
``SHARE`` of the excess is taken off, at most ``LIMIT_DB``. It needs no target and no level:
the voice is compared with itself.

A voice is made of peaks as well. Harmonics are kept out of it by never smoothing
narrower than ``NARROW_HZ``, which spans more than one harmonic of most voices.
Formants are not told apart from a resonance: a synthetic voice lost 2 to 3 dB at
its second and third. Only the threshold and the limit protect them, and that is
the thing to listen for.
"""

from __future__ import annotations

import time

import numpy as np

from . import EngineError, Loaded, register

FRAME_SECONDS = 2048 / 48000
NARROW_OCTAVES, NARROW_HZ = 1 / 6, 300.0
# Chosen of twelve settings on eight EARS excerpts (2026-12-23). These take 2.6 dB
# more off an added +12 dB peak than off the same place without it, and move the
# clean voice by 0.8 dB on average, 4 dB at worst. Broader or lower took more of both.
BROAD_OCTAVES = 1.0
THRESHOLD_DB = 3.0
SHARE = 0.8
LIMIT_DB = 8.0
FROM_HZ, TO_HZ = 500.0, 12000.0
RELEASE_SECONDS = 0.06
PIECE_FRAMES = 4096


def _smoother(freqs: np.ndarray, low: np.ndarray, high: np.ndarray):
    first = np.searchsorted(freqs, low, side="left")
    last = np.maximum(np.searchsorted(freqs, high, side="right"), first + 1)

    def smooth(power):
        total = np.concatenate([np.zeros((1, power.shape[1])), np.cumsum(power, axis=0)])
        return (total[last] - total[first]) / (last - first)[:, None]

    return smooth


class DeresonateEngine:
    def __init__(self, limit_db: float = LIMIT_DB):
        self.limit_db = limit_db
        self.name = "deresonate" if limit_db == LIMIT_DB else f"deresonate({limit_db:g} dB)"

    def _cut_db(self, power: np.ndarray, freqs: np.ndarray, frames_per_second: float) -> np.ndarray:
        half = 2 ** (NARROW_OCTAVES / 2)
        width = np.maximum(freqs * (half - 1 / half), NARROW_HZ)
        narrow = _smoother(freqs, freqs - width / 2, freqs + width / 2)(power)
        wide = 2 ** (BROAD_OCTAVES / 2)
        # Averaged as decibels, or the peak itself would lift the broad curve.
        level = 10 * np.log10(narrow + 1e-20)
        broad = _smoother(freqs, freqs / wide, np.minimum(freqs * wide, freqs[-1]))(level)
        cut = np.clip(SHARE * (level - broad - THRESHOLD_DB), 0, self.limit_db)
        octave = np.log2(np.maximum(freqs, 1.0))
        cut *= np.clip((octave - np.log2(FROM_HZ)) / 0.5, 0, 1)[:, None]
        cut *= np.clip((np.log2(TO_HZ) - octave) / 0.5, 0, 1)[:, None]
        from scipy import signal

        # Both ways in time, so a cut neither lags the peak nor flutters.
        keep = np.exp(-1 / (RELEASE_SECONDS * frames_per_second))
        if cut.shape[1] > 6:
            cut = signal.filtfilt([1 - keep], [1, -keep], cut, axis=1, padlen=3)
        return np.maximum(cut, 0)

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        from scipy import signal

        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        n = int(round(FRAME_SECONDS * rate / 4)) * 4
        if len(x) < n or not np.any(x):
            return x.copy()
        hop = n // 4
        window = signal.get_window("hann", n)
        # In pieces that overlap by a margin which is thrown away.
        step, margin = PIECE_FRAMES * hop, 32 * hop
        out = np.empty(len(x), dtype=np.float32)
        for start in range(0, len(x), step):
            a, b = max(0, start - margin), min(len(x), start + step + margin)
            piece = x[a:b].astype(np.float64)
            short = max(0, n - len(piece))
            freqs, _, z = signal.stft(np.pad(piece, (0, short)), rate, window=window, nperseg=n, noverlap=n - hop)
            power = np.abs(z) ** 2
            z *= 10 ** (-self._cut_db(power, freqs, rate / hop) / 20)
            _, y = signal.istft(z, rate, window=window, nperseg=n, noverlap=n - hop)
            stop = min(len(x), start + step)
            out[start:stop] = y[start - a : stop - a]
        return out


@register("deresonate")
def _load(argument: str) -> Loaded:
    """``deresonate``, or ``deresonate:N`` for at most N dB."""
    started = time.perf_counter()
    try:
        limit = float(argument) if argument else LIMIT_DB
    except ValueError as exc:
        raise EngineError(f"deresonate takes a limit in dB, not {argument!r}") from exc
    if limit <= 0:
        raise EngineError("deresonate's limit is above 0 dB")
    return Loaded(DeresonateEngine(limit), load_seconds=time.perf_counter() - started,
                  notes={"limit_db": limit})
