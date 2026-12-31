"""When the owner of a microphone speaks, told by a program that hears every microphone.

    earshot restore guest.wav --engine route --speech times.json
    {"speech": [[12.4, 19.0], [31.2, 33.8]]}        seconds from the start of the file

One track alone cannot tell a quiet owner from somebody else heard faintly; a mix can.
``route`` then chooses by the owner's speech only and sends the models nothing else: on
seven real tracks the owner spoke for 21 to 76 % of the time, by level alone, where RE-USE
got 45 to 100 % and Sidon whole minutes (2026-12-29).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

BESIDE_S = 0.5  # kept around each turn: a word may begin before it was noticed
PAUSE_S = 3.0  # turns closer than this are one, so that a model hears whole sentences
HOP_S = 0.05
REPLY_HOPS = 6  # 0.3 s: single hops of bleed are far above its own average
# What nobody told of and is nearly as loud as the owner's speech goes to the model too: a
# reply that was missed. Bleed was 14 to 16 dB under the owner (docs/handover.md).
MISSED_WITHIN_DB = 10.0
LOWEST_DB = -20.0  # the most the rest is turned down
JOIN_S = 0.05
LOUD_DB = 12.0  # of a piece's own loudest: its speech, for comparing two versions of it
TURN_DB = 6.0  # a turn is known to be the owner's, so it may be moved this far
# Under this a gate or an editor closed the microphone, or a call sent nothing: rounding to
# 16 bits leaves -96 dB. A model finds nothing there and may make something up.
SILENCE_DB = -90.0
PIECE_DB = 3.0  # and a piece between two of those so far, as it may be somebody's bleed


def read(path: str | Path) -> list[tuple[float, float]]:
    """The turns in the file, widened and joined, in seconds."""
    try:
        given = json.loads(Path(path).read_text(encoding="utf-8"))["speech"]
        turns = [(start, end) for start, end in given]
        right = all(isinstance(t, (int, float)) and math.isfinite(t) for one in turns for t in one)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"cannot read the speech times in {path}: {exc!r}") from exc
    if not right or any(not 0 <= start <= end for start, end in turns):
        raise ValueError(f"the speech times in {path} are not [start, end] in seconds")
    return joined([(start - BESIDE_S, end + BESIDE_S) for start, end in turns],
                  PAUSE_S - 2 * BESIDE_S)


def joined(turns, pause) -> list[tuple]:
    out: list[tuple] = []
    for start, end in sorted(turns):
        start = max(type(start)(0), start)
        if out and start - out[-1][1] < pause:
            out[-1] = (out[-1][0], max(end, out[-1][1]))
        else:
            out.append((start, end))
    return out


def levels(x: np.ndarray, rate: int) -> np.ndarray:
    """dB of each 50 ms, the last one shorter."""
    hop = max(1, int(HOP_S * rate))
    starts = np.arange(0, len(x), hop)
    power = np.add.reduceat(np.asarray(x, dtype=np.float64) ** 2, starts)
    return 10 * np.log10(power / np.minimum(hop, len(x) - starts) + 1e-20)


def within(turns, start: int, x: np.ndarray, rate: int, loud_db: float) -> list[tuple[int, int]]:
    """The sample ranges of ``x``, which begins at sample ``start`` of the track, for the
    model: the owner's turns, and what is louder than ``loud_db`` wherever it is."""
    found = [(int(a * rate) - start, int(b * rate) - start) for a, b in turns]
    hop, beside = max(1, int(HOP_S * rate)), int(BESIDE_S * rate)
    power = 10 ** (levels(x, rate) / 10)
    if np.isfinite(loud_db) and len(power) >= REPLY_HOPS:
        reply = np.convolve(power, np.ones(REPLY_HOPS) / REPLY_HOPS, mode="valid")
        found += [(int(i) * hop - beside, (int(i) + REPLY_HOPS) * hop + beside)
                  for i in np.flatnonzero(reply > 10 ** (loud_db / 10))]
    inside = [(max(0, a), min(len(x), b)) for a, b in found if b > 0 and a < len(x)]
    return joined(inside, int((PAUSE_S - 2 * BESIDE_S) * rate))


def sounding(x: np.ndarray, rate: int) -> list[tuple[int, int]]:
    """The sample ranges of ``x`` between digital silences of ``PAUSE_S`` or more. A shorter
    one is left in: it may be a lost packet, which the model can fill."""
    hop, beside = max(1, int(HOP_S * rate)), int(BESIDE_S * rate)
    heard = np.flatnonzero(levels(x, rate) > SILENCE_DB)
    if not len(heard):
        return []
    first = np.concatenate([[True], np.diff(heard) > PAUSE_S / HOP_S])
    last = np.concatenate([first[1:], [True]])
    out = [(max(0, int(a) * hop - beside), min(len(x), (int(b) + 1) * hop + beside))
           for a, b in zip(heard[first], heard[last], strict=True)]
    # Silence shorter than that at either end may go on in the chunk beside this one.
    if heard[0] <= PAUSE_S / HOP_S:
        out[0] = (0, out[0][1])
    if (len(x) - 1) // hop - heard[-1] <= PAUSE_S / HOP_S:
        out[-1] = (out[-1][0], len(x))
    return out


def both(first, second) -> list[tuple[int, int]]:
    """What is in a range of each."""
    shared = [(max(a, c), min(b, d)) for a, b in first for c, d in second]
    return [(a, b) for a, b in shared if a < b]


def quieter_db(before: list[np.ndarray], after: list[np.ndarray], rate: int) -> float | None:
    """How far the model took the background down: the quietest tenth of what it was given."""
    if not before:
        return None
    was = np.concatenate([levels(x, rate) for x in before])
    now = np.concatenate([levels(x, rate) for x in after])
    heard = was > SILENCE_DB  # nothing makes digital silence quieter
    if not heard.any():
        return None
    quiet = heard & (was <= np.percentile(was[heard], 10))
    return float(np.clip(np.median((now - was)[quiet]), LOWEST_DB, 0.0))


def as_loud(x: np.ndarray, y: np.ndarray, rate: int, most_db: float) -> np.ndarray:
    """``y`` with its speech at the level it had in ``x``, moved by ``most_db`` at most."""
    was, now = levels(x, rate), levels(y, rate)
    loud = was > np.percentile(was, 95) - LOUD_DB
    change = float(np.clip(np.median((was - now)[loud]), -most_db, most_db))
    return y * np.float32(10 ** (change / 20))


def placed(x: np.ndarray, spans, made, gain_db: float, rate: int) -> np.ndarray:
    """``x`` turned down by ``gain_db``, with ``made`` in the place of ``spans``."""
    out = x * np.float32(10 ** (gain_db / 20))
    for (a, b), y in zip(spans, made, strict=True):
        weight = np.ones(b - a, dtype=np.float32)
        ramp = np.linspace(0, 1, min(int(JOIN_S * rate), (b - a) // 2), dtype=np.float32)
        if a > 0:
            weight[: len(ramp)] = ramp
        if b < len(x):
            weight[len(weight) - len(ramp):] = ramp[::-1]
        out[a:b] += weight * (y - out[a:b])
    return out
