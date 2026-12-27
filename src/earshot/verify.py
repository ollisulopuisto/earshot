"""What a restored file lost and what it made up, against the recording it came from.

    earshot verify call.wav 'call [route].wav'

Ten-second clips are full of speech and showed neither fault: in December 2026 a whole
56-minute call turned out to have lost twelve short replies and gained nine seconds of
murmur nobody had said. So this reads whole files, and points at the seconds to listen to.

It answers no question about how the voice sounds. A sound counts as lost where the
recording is over -45 dBFS for 80 ms and the result more than 15 dB further down than it
is elsewhere; with a hint of a pitch it is a voice, without one a knock that may well be
meant to go. Sound counts as made up where the result is over -50 dBFS and the recording,
60 ms to each side, under -65. In a recording with a noisy floor there is no such silence,
so ``silent_s`` says how much of the file the count could look at.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf

from .engines.keepvoice import AROUND_S, _has_voice, _runs

FRAME_S = 0.02
HEARD_DB, FELL_DB, SHORTEST_S = -45.0, 15.0, 0.08
SILENT_DB, MADE_UP_DB, BESIDE_FRAMES = -65.0, -50.0, 3
LOUD_DB = 10.0  # the level is compared on what is this near the top
BLOCK_S = 60.0


class Found(NamedTuple):
    voices_lost: list[tuple[float, float]]  # (start, length) in seconds
    other_lost: list[tuple[float, float]]
    made_up_s: float
    silent_s: float  # where made-up sound would have shown
    level_db: float  # how much louder the loud parts are now


def _levels(path: Path, hop: int, rate: int) -> np.ndarray:
    """dBFS of every frame, a block at a time: an episode does not fit in memory twice."""
    out = []
    size = max(1, round(BLOCK_S * rate / hop)) * hop
    for block in sf.blocks(str(path), blocksize=size, dtype="float32", always_2d=True):
        mono = block[: len(block) // hop * hop].astype(np.float64).mean(axis=1)
        out.append((mono.reshape(-1, hop) ** 2).mean(axis=1))
    return 10 * np.log10(np.concatenate(out or [np.zeros(0)]) + 1e-12)


def compare(recording: str | Path, restored: str | Path) -> Found:
    before, after = sf.info(str(recording)), sf.info(str(restored))
    if (before.frames, before.samplerate) != (after.frames, after.samplerate):
        raise ValueError("the two files are not the same length and sample rate; "
                         "a restored file has a sample for every sample of the recording")
    rate = before.samplerate
    hop = max(1, round(FRAME_S * rate))
    x, y = _levels(Path(recording), hop, rate), _levels(Path(restored), hop, rate)
    if not len(x):
        return Found([], [], 0.0, 0.0, 0.0)
    loud = x > np.percentile(x, 99) - LOUD_DB
    level = float(np.median((y - x)[loud]))

    voices, other = [], []
    with sf.SoundFile(str(recording)) as file:
        for a, b in _runs((x > HEARD_DB) & (x + level - y > FELL_DB)):
            if (b - a) * FRAME_S < SHORTEST_S - 1e-9:
                continue
            more = round(AROUND_S * rate)
            file.seek(max(0, a * hop - more))
            sound = file.read((b - a) * hop + 2 * more, dtype="float32", always_2d=True)
            kind = voices if _has_voice(sound.mean(axis=1), rate) else other
            kind.append((round(float(a * FRAME_S), 2), round(float((b - a) * FRAME_S), 2)))

    wide = np.pad(x, BESIDE_FRAMES, mode="edge")
    around = np.lib.stride_tricks.sliding_window_view(wide, 2 * BESIDE_FRAMES + 1).max(axis=1)
    silent = around < SILENT_DB
    return Found(voices, other, round(float((silent & (y > MADE_UP_DB)).sum() * FRAME_S), 2),
                 round(float(silent.sum() * FRAME_S), 1), level)
