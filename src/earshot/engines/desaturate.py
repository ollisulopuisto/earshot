"""Soft overdrive, undone by finding the curve that bent the waveform.

    earshot bench --engine desaturate

A preamp or a tube pushed too far does not cut peaks off: it presses them down
along a smooth curve, and every sample is still there. If the curve is known it
can be turned around. Nobody tells us the curve, but bending a voice sprays
distortion above it, so the curve that leaves the least energy up there is the
right one. (Making the result as sparse as possible, for the same reason, is
from Malek, "Blind compensation of memoryless nonlinear distortions in sparse
signals", EUSIPCO 2013.)

Three numbers are fitted for the whole piece: the level at which each half of
the wave saturates, and how sharply it bends. Where the curve is nearly flat a
sample says only "at least this loud", and those are rebuilt as ``declip`` does.
No model is used, so there is no other voice for the speaker to drift towards.

A piece where no curve helps comes back bit for bit. That includes hard
clipping, which is ``declip``'s work, and damage that came after the overdrive
hides it: an MP3 costs half of the gain or more. The numbers are in
``results/2026-12-23-overdrive-ears.json``, from ``scripts/measure_overdrive.py``.
"""

from __future__ import annotations

import numpy as np

from . import EngineError, Loaded, register
from .declip import rebuild

FRAME_S = 0.064
# Frames looked at, spread over the piece, among those within 30 dB of the loudest.
FRAMES = 100
LOUD = 1e-3
# Distortion is weighed above this, against everything above the rumble. Of four
# measures tried on EARS this one alone chose "no curve" on every clean speaker.
ABOVE_HZ = 4000
RUMBLE_HZ = 80
# How much lower, in natural-log units, the best curve must bring it. Clean and
# hard-clipped EARS files stayed at 0.000, 6 dB of overdrive gave 0.040 or more
# and 0.021 after an MP3 (2026-12-23, p001-p004).
LEAST_GAIN = 0.015
# Of the peak. A half of the wave that saturates higher than this is not bent at
# all, and a curve for the other half alone is what loud steady noise looks like:
# so did both false finds in 229 minutes of podcast tracks.
NOT_BENT = 8.0
# Of the saturation level. Past this the curve is too flat to turn around: 0.97
# beat 0.9 and 0.8 on heavy overdrive and cost nothing on light.
TOO_FLAT = 0.97

# Where the search starts: saturation level relative to the peak, and sharpness.
LEVELS = (0.9, 0.97, 1.003, 1.03, 1.1, 1.25, 1.5, 2.5)
SHARPNESS = (1.5, 2.5, 4.0)
LOWEST = np.log([0.85, 0.85, 1.0])
HIGHEST = np.log([20.0, 20.0, 7.4])
EVALUATIONS = 80


def straighten(y: np.ndarray, curve: np.ndarray, limit: float = 0.9995) -> np.ndarray:
    """``y`` before it went through ``curve``, up to ``limit`` of saturation.

    ``curve`` holds the logarithms of the upper level, the lower level and the
    sharpness p of ``y = x / (1 + |x / level|^p)^(1/p)``. Around p = 2.5 it is
    close to tanh; a high p is close to hard clipping.
    """
    upper, lower, sharpness = np.exp(curve)
    level = np.where(y > 0, upper, lower)
    part = np.minimum(np.abs(y) / level, limit)
    return np.sign(y) * level * part / (1 - part**sharpness) ** (1 / sharpness)


def find_curve(y: np.ndarray, rate: int) -> np.ndarray | None:
    """The curve that bent ``y``, whose peak is 1; None if none did."""
    from scipy.fft import rfft
    from scipy.optimize import minimize

    size = 2 * round(FRAME_S * rate / 2)
    above, rumble = round(ABOVE_HZ * FRAME_S), round(RUMBLE_HZ * FRAME_S)
    if len(y) < size or above >= size // 2:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(y, size)[:: size // 2]
    energy = np.einsum("ij,ij->i", frames, frames)
    loud = np.flatnonzero(energy > LOUD * energy.max())
    frames = frames[loud[:: max(1, len(loud) // FRAMES)]]
    taper = np.hanning(size)

    def distortion(x):
        power = np.abs(rfft(x * taper, axis=1)) ** 2
        # The floor is far under any recording, and keeps silence out of the log.
        return float(np.mean(np.log(
            power[:, above:].sum(1) / (power[:, rumble:].sum(1) + 1e-20) + 1e-9)))

    def cost(curve):
        return distortion(straighten(frames, np.clip(curve, LOWEST, HIGHEST)))

    start = min((np.log([level, level, p]) for level in LEVELS for p in SHARPNESS), key=cost)
    simplex = start + np.vstack([np.zeros(3), np.diag([0.05, 0.05, 0.3])])
    best = minimize(cost, start, method="Nelder-Mead",
                    options={"initial_simplex": simplex, "maxfev": EVALUATIONS,
                             "xatol": 1e-3, "fatol": 1e-5})
    if distortion(frames) - best.fun < LEAST_GAIN:
        return None
    curve = np.clip(best.x, LOWEST, HIGHEST)
    return curve if np.exp(curve[:2]).max() < NOT_BENT else None


class DesaturateEngine:
    name = "desaturate"

    def __init__(self):
        self.repaired = 0

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        untouched = np.array(audio, dtype=np.float32).reshape(-1)
        self.repaired = 0
        peak = float(np.max(np.abs(untouched))) if len(untouched) else 0.0
        if peak <= 0:
            return untouched
        y = untouched.astype(np.float64) / peak
        curve = find_curve(y, rate)
        if curve is None:
            return untouched
        x = straighten(y, curve, TOO_FLAT)
        high = y > TOO_FLAT * np.exp(curve[0])
        low = -y > TOO_FLAT * np.exp(curve[1])
        if high.any() or low.any():
            x = rebuild(x, high, low, rate)
        self.repaired = len(x)
        return (peak * x).astype(np.float32)


@register("desaturate")
def _load(argument: str) -> Loaded:
    if argument:
        raise EngineError(f"desaturate takes no argument; got {argument!r}")
    return Loaded(DesaturateEngine())
