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

``--transcriber`` adds the words: a program that is given a WAV file and prints what it
heard, in both files. A recogniser changes its mind over nothing too, so a few words are
no proof, and what it names is where to listen. ``--same-voice`` compares the speaker.
"""

from __future__ import annotations

import difflib
import re
import shlex
import subprocess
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
# A speaker is known from about this much speech; so many places are enough for a median.
VOICE_WINDOW_S, VOICE_PLACES = 10.0, 8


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


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", text.lower())


def changed_words(before: str, after: str) -> list[tuple[str, str]]:
    """What was heard differently, as (was, is); an empty side is a word gone or new."""
    x, y = _words(before), _words(after)
    return [(" ".join(x[a:b]), " ".join(y[c:d]))
            for kind, a, b, c, d in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
            if kind != "equal"]


def words_changed(before: str, after: str) -> float:
    """The share of the recording's words that were heard differently, in per cent."""
    count = sum(max(len(_words(was)), len(_words(now))) for was, now in changed_words(before, after))
    return 100.0 * count / max(1, len(_words(before)))


def transcribe(command: str, path: str | Path) -> str:
    """What ``command`` printed when it was given ``path``."""
    try:
        done = subprocess.run([*shlex.split(command), str(path)], capture_output=True,
                              text=True, encoding="utf-8", check=False)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"the transcriber did not start: {exc}") from exc
    if done.returncode:
        why = (done.stderr.strip().splitlines() or ["it said nothing"])[-1]
        raise RuntimeError(f"the transcriber failed on {Path(path).name}: {why}")
    return done.stdout


def same_voice(recording: str | Path, restored: str | Path,
               window_s: float | None = None) -> float | None:
    """How alike the speaker is in both, 1 being the same; None without enough speech.

    The median over the windows with the most sound in them, spread over the file.
    """
    from . import speaker

    info = sf.info(str(recording))
    rate, hop = info.samplerate, max(1, round(FRAME_S * info.samplerate))
    size = round((window_s or VOICE_WINDOW_S) / FRAME_S)
    active = _levels(Path(recording), hop, rate) > HEARD_DB
    starts = np.arange(0, len(active) - size + 1, size)
    busy = [int(a) for a in starts if active[a:a + size].mean() > 0.5]
    if not busy:
        return None
    alike = []
    for i in sorted({round(v) for v in np.linspace(0, len(busy) - 1, VOICE_PLACES)}):
        heard = []
        for path in (recording, restored):
            sound, _ = sf.read(str(path), start=busy[i] * hop, frames=size * hop,
                               dtype="float32", always_2d=True)
            heard.append(speaker.embed(sound.mean(axis=1), rate))
        alike.append(float(np.dot(*heard)))
    return float(np.median(alike))
