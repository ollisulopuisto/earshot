"""What `restore --progress` tells the program that runs it.

    PROGRESS 40 restoring host.wav
    @@earshot {"schema": 1, "event": "restored", "model": ..., "reason": ...}

The numbers never go down. The JSON is one line for each file, after everything else
that was said about it, with ``event`` restored, failed or stopped. Fields may be added;
none is renamed or taken away.
"""

from __future__ import annotations

import json
import threading

import numpy as np

from . import __version__

SCHEMA = 1
LISTENING = 5  # percent of a file's share given to choosing the model
# What a half-and-half mix with the input may lose to the two cancelling each other.
# Measured on four real clips, 2026-12-25: RE-USE, alone or after WPE, 0.0 to 0.4 dB;
# Sidon, which says the words anew, 1.9 to 3.8 dB.
BLENDS_ABOVE_DB = -1.0


class Blend:
    """Whether the result can be mixed with the input, for a listener who wants half."""

    def __init__(self, rate: int):
        self.rate, self.kept, self.whole = rate, 0.0, 0.0

    def add(self, before: np.ndarray, after: np.ndarray) -> None:
        from scipy.signal import stft

        if len(before) < 2048:
            return
        f, _, x = stft(before, self.rate, nperseg=2048)
        y = stft(after, self.rate, nperseg=2048)[2]
        voice = (f >= 80) & (f < 10000)
        x, y = x[voice], y[voice]
        both = np.abs(x) + np.abs(y)
        self.kept += float(np.sum(np.abs(x + y) * both))
        self.whole += float(np.sum(both**2))

    def loss_db(self) -> float:
        return 20 * float(np.log10(max(self.kept, 1e-20) / self.whole)) if self.whole else 0.0


class Reporter:
    """Says it all on standard output, or nothing when nobody asked."""

    def __init__(self, asked: bool, files: int = 1):
        self.asked, self.files = asked, max(1, files)
        self._share: dict[object, float] = {}
        self._said = -1
        self._lock = threading.Lock()

    def say(self, text: str) -> None:
        """For a person, asked or not; whole, whatever other files are doing."""
        with self._lock:
            print(text, flush=True)

    def progress(self, file, percent: float, text: str) -> None:
        """``percent`` of this one file; the number printed is for all of them."""
        if not self.asked:
            return
        with self._lock:
            self._share[file] = max(percent, self._share.get(file, 0.0))
            total = int(sum(self._share.values()) / self.files)
            if total > self._said:
                self._said = total
                print(f"PROGRESS {total} {text}", flush=True)

    def event(self, event: str, **fields) -> None:
        if self.asked:
            said = {"schema": SCHEMA, "event": event, "version": __version__, **fields}
            with self._lock:
                print("@@earshot " + json.dumps(said, ensure_ascii=False), flush=True)
