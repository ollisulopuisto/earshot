"""Put back sounds that a model left out altogether.

    earshot restore call.wav --engine 'chain:reuse:laughter:24000+keepvoice:sidon:cpp'

A model that speaks the recording again, as Sidon does, can decide that a short sound
was not speech. On a real 56-minute call (2026-12-25) it left out twelve short "mm"
replies, some as loud as the speech around them, that RE-USE had just kept: at 2:35 the
reply was at -28.8 dBFS after RE-USE and at -90.6 after Sidon. Only when it was given a
whole minute, so no short clip had shown it.

Wrap a model that comes after one that removes the noise. What is still in its input is
then wanted, and where the model has next to nothing in its place, the input comes back.
On its own on a noisy recording this would bring noise back as well.

In a chain it also hears what the chain was given, and brings back only what was there: the
model before it can make sounds up in silence. It also has to have a hint of a pitch, which
a chuckle has and a knock has not: when in doubt it stays in. ``keepvoice:all:sidon:cpp``
puts the knocks back too, ``keepvoice:none:…`` nothing (``route:keep=all`` for a route).
A sound with near silence around it is the recording's own or silence, never something in
between: RE-USE changes a quiet voice, and in four of four such replies the owner picked the
recording's; the trace Sidon left of a noise was called the worst of all. In the middle of a
laugh RE-USE's version was picked (blind, 2026-12-27).
"""

from __future__ import annotations

import time
from typing import NamedTuple

import numpy as np

from . import EngineError, Loaded, check_contract, process_all, register
from .body import pitch_track

KEEP = ("voices", "all", "none")  # the first is the default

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
# With the recording this much quieter on both sides of a sound, its own sound comes back.
ALONE_DB, BESIDE_S = 20.0, 0.2
HINT_OF_PITCH = 0.3
BRIDGED_FRAMES = 3  # a sound may be cut in two by a dip this short
AROUND_S = 0.05  # the pitch tracker needs a little on both sides


def _levels(x: np.ndarray, hop: int, n: int) -> np.ndarray:
    frames = x[: n * hop].astype(np.float64).reshape(n, hop)
    return 10 * np.log10((frames**2).mean(axis=1) + 1e-12)


class _Measured(NamedTuple):
    """One chunk's levels, read once however many sounds come back from it.

    The stage runs on every chunk of a call. Until 2026-12-28 each sound squared the
    whole recording again for its beside windows, and the speech gain levelled the
    recording and the model's output a second time: eight passes over a 30 s chunk
    with three sounds, three now.
    """

    hop: int
    before: np.ndarray      # the model's input, frame by frame
    after: np.ndarray       # its output
    recording: np.ndarray | None  # what the chain was given, when it is known
    power: np.ndarray | None      # the recording squared, for the beside windows


def measure(x: np.ndarray, y: np.ndarray, rate: int,
            original: np.ndarray | None = None) -> _Measured:
    hop = max(1, round(FRAME_S * rate))
    n = len(x) // hop
    return _Measured(hop, _levels(x, hop, n), _levels(y, hop, n),
                     None if original is None else _levels(original, hop, n),
                     None if original is None else original.astype(np.float64) ** 2)


def _runs(flags: np.ndarray) -> np.ndarray:
    """(start, stop) of every run of True."""
    return np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2)


def _has_voice(x: np.ndarray, rate: int) -> bool:
    """Whether anything in ``x`` has so much as a hint of a pitch.

    Of ten sounds put back in a real call the owner called three noise, which had none
    (2026-12-27). A chuckle had 50 ms and the clear voices 140 or more; at the tracker's
    own threshold the chuckle had none either.
    """
    return bool((pitch_track(x, rate, HINT_OF_PITCH) > 0).any())


def _whole(found: list[tuple[int, int]], turned_down: np.ndarray) -> list[tuple[int, int]]:
    """Each sound with what of it was only turned down, and no sound twice."""
    grown: list[tuple[int, int]] = []
    runs = [r for r in _runs(turned_down) if r[1] > r[0]]
    for a, b in found:
        for c, d in reversed(runs):
            if d <= b and a - d <= BRIDGED_FRAMES and c < a:
                a = int(c)
        for c, d in runs:
            if c >= a and c - b <= BRIDGED_FRAMES and d > b:
                b = int(d)
        if grown and a <= grown[-1][1]:
            grown[-1] = (grown[-1][0], max(b, grown[-1][1]))
        else:
            grown.append((a, b))
    return grown


def left_out(x: np.ndarray, y: np.ndarray, rate: int,
             original: np.ndarray | None = None,
             measured: _Measured | None = None) -> list[tuple[int, int]]:
    """Sample ranges of ``x`` whose sound is missing from ``y`` and was in ``original``."""
    measured = measured or measure(x, y, rate, original)
    hop, before, after = measured.hop, measured.before, measured.after
    n = len(before)
    if n < SHORTEST_S / FRAME_S:
        return []
    # The 99th percentile: in a minute of listening the replies are a second or two.
    top = np.percentile(before, 99)
    sound = before > max(top - UNDER_LOUD_DB, QUIET_DB)
    if not sound.any():
        return []
    fell = before - after
    turned_down = (before > top - FADED_DB) & (fell > LEVEL_DB)
    fell -= np.clip(np.median(fell[before > top - LOUD_DB]), -LEVEL_DB, LEVEL_DB)
    part_of_it = (before > top - FADED_DB) & (fell > SHARED_DB)
    gone = sound & (fell > LEFT_OUT_DB)
    if original is not None:
        level = np.pad(measured.recording, 1, constant_values=-120.0)
        near = np.maximum(np.maximum(level[:-2], level[2:]), level[1:-1])
        part_of_it &= near > before - RAISED_DB
        turned_down &= near > before - RAISED_DB
    found = [(int(a), int(b)) for a, b in _runs(part_of_it)
             if gone[a:b].sum() * FRAME_S >= SHORTEST_S - 1e-9]
    return [(a * hop, len(x) if b == n else b * hop) for a, b in _whole(found, turned_down)]


def _alone(measured: _Measured, a: int, b: int, rate: int) -> bool:
    """Whether the recording is near silence just before and just after ``a:b``."""
    side, power, hop = round(BESIDE_S * rate), measured.power, measured.hop
    start = a // hop
    inside = measured.recording[start : start + (b - a) // hop]
    if not len(inside):
        return False
    loudest = inside.max()
    return all(10 * np.log10(p.mean() + 1e-12) < loudest - ALONE_DB
               for p in (power[max(0, a - side):a], power[b:b + side]) if len(p))


def _speech_gain(measured: _Measured) -> float:
    """How much louder the models made the speech they kept."""
    before, after = measured.recording, measured.after
    kept = (before > np.percentile(before, 99) - LOUD_DB) & (before - after < LEFT_OUT_DB)
    if not kept.any():
        return 1.0
    change = np.clip(np.median((after - before)[kept]), 0, LEVEL_DB)
    return float(10 ** (change / 20))


class KeepVoiceEngine:
    hears_original = True  # ask of a chain: see ChainEngine

    def __init__(self, inner: Loaded, keep: str = KEEP[0]):
        self.inner, self.keep = inner, keep
        self.name = f"keepvoice({inner.engine.name})"

    def process(self, audio: np.ndarray, rate: int,
                original: np.ndarray | None = None) -> np.ndarray:
        return self.process_all([audio], rate, [original])[0]

    def process_all(self, pieces: list[np.ndarray], rate: int,
                    originals: list[np.ndarray | None] | None = None) -> list[np.ndarray]:
        pieces = [np.asarray(x, dtype=np.float32).reshape(-1) for x in pieces]
        made = process_all(self.inner.engine, pieces, rate)
        return [self._kept(x, check_contract(x, y, self.inner.engine.name), rate, original)
                for x, y, original in zip(pieces, made, originals or [None] * len(pieces),
                                          strict=True)]

    def _kept(self, x: np.ndarray, y: np.ndarray, rate: int,
              original: np.ndarray | None) -> np.ndarray:
        if original is None:
            sounds = left_out(x, y, rate) if self.keep != "none" else []
        else:
            original = np.asarray(original, dtype=np.float32).reshape(-1)
            x, sounds = self._instead(x, y, original, rate)
        if not sounds:
            return y
        weight = np.zeros(len(x), dtype=np.float32)
        fade = max(1, int(FADE_S * rate))
        ramp = np.linspace(0, 1, fade, endpoint=False, dtype=np.float32)
        for a, b in sounds:
            weight[a:b] = 1
            before, after = weight[max(0, a - fade):a], weight[b:b + fade]
            np.maximum(before, ramp[fade - len(before):], out=before)
            np.maximum(after, ramp[::-1][:len(after)], out=after)
        return np.where(weight == 0, y, np.where(weight == 1, x, y + weight * (x - y)))

    def _instead(self, x: np.ndarray, y: np.ndarray, original: np.ndarray,
                 rate: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """What to put in place of ``y``, and where.

        A sound on its own is the recording's or silence, never the trace a model left of
        it; the owner called one the worst choice of all (2026-12-27).
        """
        x, sounds = x.copy(), []
        more, fade = round(AROUND_S * rate), round(FADE_S * rate)
        measured = measure(x, y, rate, original)
        if len(measured.before) < SHORTEST_S / FRAME_S:
            return x, sounds
        gain = _speech_gain(measured)
        for a, b in left_out(x, y, rate, original, measured):
            alone = _alone(measured, a, b, rate)
            wanted = self.keep == "all" or (
                self.keep == "voices" and _has_voice(original[max(0, a - more):b + more], rate))
            if alone:
                reach = slice(max(0, a - fade), b + fade)
                x[reach] = gain * original[reach] if wanted else 0
            if alone or wanted:
                sounds.append((a, b))
        return x, sounds


@register("keepvoice")
def _load(argument: str) -> Loaded:
    from . import load as load_engine

    keep, _, inner_spec = argument.partition(":")
    if keep in KEEP:
        argument = inner_spec
    else:
        keep = KEEP[0]
    if not argument:
        raise EngineError("keepvoice wraps an engine, e.g. keepvoice:sidon:cpp")
    started = time.perf_counter()
    inner = load_engine(argument)
    return Loaded(KeepVoiceEngine(inner, keep), load_seconds=time.perf_counter() - started,
                  notes={"inner": argument, "keep": keep})
