"""Put back sounds that a model left out altogether.

    earshot restore call.wav --engine 'chain:reuse:laughter+keepvoice:sidon:cpp'

A model that speaks the recording again, as Sidon does, can decide that a short sound
was not speech. On a real 56-minute call (2026-12-25) it left out twelve short "mm"
replies, some as loud as the speech around them, that RE-USE had just kept: at 2:35 the
reply was at -28.8 dBFS after RE-USE and at -90.6 after Sidon. Only when it was given a
whole minute, so no short clip had shown it.

Wrap a model that comes after one that removes the noise. What is still in its input is
then wanted, and where the model has next to nothing in its place, the input comes back.
On its own on a noisy recording this would bring noise back as well.

In a chain it also hears what the chain was given, and brings nothing back that was not
there: the model before it can make sounds up in silence, and leaving those out is right.
"""

from __future__ import annotations

import time

import numpy as np

from . import EngineError, Loaded, check_contract, register

FRAME_S = 0.02
# A sound counts when it is this near the loud parts, and above this at all.
UNDER_LOUD_DB, QUIET_DB = 20.0, -50.0
LEFT_OUT_DB = 15.0  # how much more it fell than speech did
SHORTEST_S = 0.08  # clicks may go
# A sound comes back whole: out to where it has faded this far, or the model has it too.
FADED_DB, SHARED_DB = 45.0, 3.0
# A model may change the level a little. More is not a level but things left out: in a
# minute with nothing but replies, they can all be gone.
LEVEL_DB = 6.0
LOUD_DB = 10.0  # measured on what is this near the top
FADE_S = 0.01
# The recording itself has to have the sound, within a frame, no further than this under
# what the model before made of it. RE-USE raised a real reply by 7 dB (2026-12-27).
RAISED_DB = 12.0


def _levels(x: np.ndarray, hop: int, n: int) -> np.ndarray:
    frames = x[: n * hop].astype(np.float64).reshape(n, hop)
    return 10 * np.log10((frames**2).mean(axis=1) + 1e-12)


def _runs(flags: np.ndarray) -> np.ndarray:
    """(start, stop) of every run of True."""
    return np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2)


def left_out(x: np.ndarray, y: np.ndarray, rate: int,
             original: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Sample ranges of ``x`` whose sound is missing from ``y`` and was in ``original``."""
    hop = max(1, round(FRAME_S * rate))
    n = len(x) // hop
    if n < SHORTEST_S / FRAME_S:
        return []
    before, after = _levels(x, hop, n), _levels(y, hop, n)
    # The 99th percentile: in a minute of listening the replies are a second or two.
    top = np.percentile(before, 99)
    sound = before > max(top - UNDER_LOUD_DB, QUIET_DB)
    if not sound.any():
        return []
    fell = before - after
    fell -= np.clip(np.median(fell[before > top - LOUD_DB]), -LEVEL_DB, LEVEL_DB)
    part_of_it = (before > top - FADED_DB) & (fell > SHARED_DB)
    gone = sound & (fell > LEFT_OUT_DB)
    if original is not None:
        level = np.pad(_levels(original, hop, n), 1, constant_values=-120.0)
        near = np.maximum(np.maximum(level[:-2], level[2:]), level[1:-1])
        part_of_it &= near > before - RAISED_DB
    return [(a * hop, len(x) if b == n else b * hop) for a, b in _runs(part_of_it)
            if gone[a:b].sum() * FRAME_S >= SHORTEST_S - 1e-9]


class KeepVoiceEngine:
    hears_original = True  # ask of a chain: see ChainEngine

    def __init__(self, inner: Loaded):
        self.inner = inner
        self.name = f"keepvoice({inner.engine.name})"

    def process(self, audio: np.ndarray, rate: int,
                original: np.ndarray | None = None) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        y = check_contract(x, self.inner.engine.process(x, rate), self.inner.engine.name)
        back = left_out(x, y, rate, original)
        if not back:
            return y
        weight = np.zeros(len(x), dtype=np.float32)
        fade = max(1, int(FADE_S * rate))
        ramp = np.linspace(0, 1, fade, endpoint=False, dtype=np.float32)
        for a, b in back:
            weight[a:b] = 1
            before, after = weight[max(0, a - fade):a], weight[b:b + fade]
            np.maximum(before, ramp[fade - len(before):], out=before)
            np.maximum(after, ramp[::-1][:len(after)], out=after)
        return np.where(weight == 0, y, np.where(weight == 1, x, y + weight * (x - y)))


@register("keepvoice")
def _load(argument: str) -> Loaded:
    from . import load as load_engine

    if not argument:
        raise EngineError("keepvoice wraps an engine, e.g. keepvoice:sidon:cpp")
    started = time.perf_counter()
    inner = load_engine(argument)
    return Loaded(KeepVoiceEngine(inner), load_seconds=time.perf_counter() - started,
                  notes={"inner": argument})
