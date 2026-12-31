"""Put restored versions of one recording in order, and say which are too close to call.

The measure is the mean of DNSMOS's background and overall scores. It was chosen by asking
which measures preferred what the owner had preferred in blind tests: 164 pairs in 72 clips
(results/2026-12-28-measures-and-picks.json). It agreed in 73 % of all pairs and 91 % of
those at least 0.1 apart, so nearer than that is for the ears. PESQ, STOI and the spectral
distance to the recording agreed about as often as a coin, and are not used. The limit was
chosen on the same pairs it is quoted for, so expect a little less.

It hears nothing above 8 kHz, nor that a word changed or a reply vanished: `earshot verify`
does the last two.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf

from . import quality
from .verify import FRAME_S, HEARD_DB, _levels

CLOSE = 0.1
PLACES = 12  # of nine seconds each, spread over the speech


class Ranked(NamedTuple):
    path: str
    score: float
    close: bool  # to the best one, itself included


def rank(recording: str | Path, candidates: Sequence[str | Path]) -> list[Ranked]:
    """The best first. Every candidate is measured at the same places."""
    info = sf.info(str(recording))
    for path in candidates:
        other = sf.info(str(path))
        if (other.frames, other.samplerate) != (info.frames, info.samplerate):
            raise ValueError(f"{Path(path).name} is not as long as the recording")
    places = _speech(Path(recording), info.samplerate)
    if not places:
        raise ValueError(f"{Path(recording).name} is silent")
    size = int(quality.WINDOW_S * info.samplerate) + 1
    scores = {}
    for path in candidates:
        heard = []
        for start in places:
            x, _ = sf.read(str(path), start=start, frames=size, dtype="float32", always_2d=True)
            said = quality.dnsmos(x.mean(axis=1), info.samplerate)
            heard.append((said["bak"] + said["ovrl"]) / 2)
        scores[str(path)] = float(np.mean(heard))
    best = max(scores.values(), default=0.0)
    return [Ranked(path, score, best - score < CLOSE)
            for path, score in sorted(scores.items(), key=lambda item: -item[1])]


def _speech(path: Path, rate: int) -> list[int]:
    """Where to measure: first samples of windows with sound in at least a third of them,
    or of the fullest window if none has that much."""
    hop = max(1, round(FRAME_S * rate))
    active = _levels(path, hop, rate) > HEARD_DB
    if not active.any():
        return []
    size = round(quality.WINDOW_S / FRAME_S)
    starts = np.arange(0, max(1, len(active) - size + 1), size)
    share = np.array([active[a:a + size].mean() for a in starts])
    full = starts[share >= 1 / 3] if (share >= 1 / 3).any() else starts[[share.argmax()]]
    chosen = np.unique(np.linspace(0, len(full) - 1, PLACES).round().astype(int))
    return [int(full[i]) * hop for i in chosen]
