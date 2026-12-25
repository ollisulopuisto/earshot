"""Reading and writing, with the bench's assumptions in one place.

Mono float32 throughout. Restoration is per microphone: a stereo file is
two problems, and averaging them would invent a third.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def read(path: str | Path, seconds: float = 0.0, start: float = 0.0):
    """Read a file as mono float32. Returns ``(audio, rate)``."""
    info = sf.info(str(path))
    offset = int(start * info.samplerate)
    frames = int(seconds * info.samplerate) if seconds else -1
    data, rate = sf.read(str(path), start=offset, frames=frames, dtype="float32")
    data = np.asarray(data)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32), rate


def write(path: str | Path, audio: np.ndarray, rate: int) -> None:
    """24-bit, unless that would clip: PCM stops at full scale, and a peak
    an engine rebuilt above it would be cut off again on the way to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32)
    over = audio.size > 0 and float(np.max(np.abs(audio))) > 1.0
    sf.write(str(path), audio, rate, subtype="FLOAT" if over else "PCM_24")


def length_of(path: str | Path) -> tuple[int, int]:
    """A file's samples and sample rate without reading its audio."""
    info = sf.info(str(path))
    return info.frames, info.samplerate


def resample(x: np.ndarray, source: int, target: int) -> np.ndarray:
    """``x`` at another sample rate, in the precision it came in."""
    from math import gcd

    from scipy import signal

    factor = gcd(int(source), int(target))
    return signal.resample_poly(x, target // factor, source // factor)


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """``x`` as exactly ``n`` samples.

    Resampling there and back, or an inverse STFT, lands a few samples off. It is
    the tail that is cut or padded, so that the start stays aligned.
    """
    if len(x) >= n:
        return np.ascontiguousarray(x[:n])
    return np.concatenate([x, np.zeros(n - len(x), dtype=x.dtype)])

