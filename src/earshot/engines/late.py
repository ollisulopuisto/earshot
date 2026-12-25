"""Turn down the tail of the room that WPE leaves behind.

    earshot restore talk.wav --engine chain:wpe+late

The late reverberation at each moment is taken to be the sound of 40 ms ago,
decayed as a room decays, and its share is turned down (Lebart's method). No
model, and nothing is invented: every frequency is only ever made quieter, by
at most 9 dB. Meant to follow ``wpe``, which subtracts the predictable part.

It is not in ``route``. The settings were chosen by PESQ in synthetic rooms
and cost a dry recording 0.08 of it on top of WPE's 0.50; whether the voice still sounds like
itself has not been heard. ``results/2026-12-23-stream-room-ears.json``.
"""

from __future__ import annotations

import numpy as np

from ..audio import fit_length
from . import EngineError, Loaded, register

FRAME_S = 0.032
DELAY_S = 0.040  # what comes sooner belongs to the speech sound itself
# Compared on p001-p003 in five rooms: a longer decay, a larger share or a
# lower floor gained up to 0.13 PESQ in a hall and lost as much in the near
# rooms, which are the ones a podcast has.
RT60_S = 0.3
SHARE = 0.3
FLOOR = 0.35


class LateEngine:
    name = "late"

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        from scipy import signal

        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        hop = max(1, int(FRAME_S * rate / 4))
        size, delay = 4 * hop, int(DELAY_S * rate / hop)
        if len(x) < size or not np.any(x):
            return x.astype(np.float32)
        shape = {"fs": rate, "nperseg": size, "noverlap": size - hop}
        spectrum = signal.stft(x, **shape)[2]
        power = np.abs(spectrum) ** 2
        smooth = signal.lfilter([0.2], [1, -0.8], power, axis=1)
        tail = np.zeros_like(power)
        tail[:, delay:] = np.exp(-13.8 * delay * hop / rate / RT60_S) * smooth[:, :-delay]
        gain = np.maximum(1 - np.sqrt(SHARE * tail / (power + 1e-12)), FLOOR)
        out = signal.istft(spectrum * gain, **shape)[1]
        return fit_length(out, len(x)).astype(np.float32)


@register("late")
def _load(argument: str) -> Loaded:
    if argument:
        raise EngineError(f"late takes no options, got {argument!r}")
    return Loaded(LateEngine())
