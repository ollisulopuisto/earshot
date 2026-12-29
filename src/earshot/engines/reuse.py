"""RE-USE (NVIDIA, 9.6M parameters): repairs a voice without speaking it again.

    earshot bench --engine reuse
    earshot bench --engine reuse:laughter
    earshot bench --engine reuse:laughter:24000    # works at 24 kHz: half the time and memory

The survey's strongest discriminative candidate (docs/research/2026-10-03-
speech-restoration-survey.md). It was put aside there because the first weights
allow non-commercial research only. These are the later NemotronLabs weights, under
OpenMDW 1.1.

``laughter`` is the same model trained to keep laughter. Plain ``reuse`` can take a
laugh for noise and remove it. The variant returns the bass of some recordings 0.4 to
0.8 ms late (2026-12-24, two real calls); ``turn_back`` undoes that.

Upstream needs CUDA for its Mamba layers, so it runs through audio.cpp.
"""

from __future__ import annotations

import time

import numpy as np

from ..audio import resample
from ..fetch import Asset, ensure
from . import EngineError, Loaded, audiocpp, register

_REVISION = "2619b5cc7dcbc0235915104a293d7b94b3b8a1fc"
_BASE = f"https://huggingface.co/audio-cpp/RE-USE-GGUF/resolve/{_REVISION}/"


MODELS = {
    name: Asset(f"audiocpp/{file}", _BASE + file, digest, "NVIDIA RE-USE, OpenMDW-1.1, 39 MB")
    for name, file, digest in (
        ("", "reuse-nemotronlabs-f32.gguf",
         "81f47a42fe9e67e123b9a2c16803193d4d28438432ef4a0a063692615f0913f3"),
        ("laughter", "reuse-laughter-f32.gguf",
         "7dce23081592a5a90bf64d913fd68a4a584c6234855a37b80d5ef25b3757d9fe"),
    )
}

# Memory grows with the length: 8 s at 48 kHz took 4.4 GB of the GPU's, 6 s 3.4, 4 s 2.4,
# 3 s 1.9 (M1 Max, 2026-12-28). Four seconds costs about 7 % more time than eight, three 19.
# Against pieces of 8 s the sound differed by 0.4 dB (median over the spectrum, two voices),
# as much as with 6 s, and DNSMOS by 0.02 or less.
CHUNK_S = 4
OVERLAP_S = 1
SHORTEST_S = 0.025  # the model refuses 20 ms and less
RATES = (8000, 48000)
# Nothing is said this far under the loud parts, nor this quietly at all. In eight real
# podcast tracks 26 to 59 % of the time was under -65 dBFS for over 1.5 s (2026-12-24).
SILENT_DB, UNDER_LOUD_DB = -65.0, 45.0
# Nor this near the noise that is always there. Where someone only listens, the loudest is a
# faint bleed, and 45 dB under it was the microphone's own noise: whole minutes were sent. In
# ten real tracks the loudest thing this leaves out is at -68 dBFS (2026-12-28).
# Never what is within 35 dB of the loud parts: a quiet recording has quiet speech.
OVER_NOISE_DB, NEAR_LOUD_DB = 6.0, 35.0
LOUDEST = 4  # frames of 50 ms
# Seconds of silence that end a stretch, and of margin around it. The first pair is for
# what is sent to the model: starting it again costs as much as half a second of sound.
# The second is for what is used of its answer, as it can make up sounds in silence.
SENT, USED = (2.0, 0.5), (0.4, 0.15)
FADE_S = 0.02
TURN_HZ = (800, 1600)  # the bass is turned back below, nothing above


def turn_back(x: np.ndarray, y: np.ndarray, rate: int) -> np.ndarray:
    """Undo a steady phase turn in the bass of ``y``, measured against ``x``.

    One fixed filter for the whole recording, so what the model did to the sound
    from one moment to the next is not touched.
    """
    from scipy import ndimage, signal

    size = 2 ** int(np.ceil(np.log2(0.04 * rate)))
    if len(x) < 4 * size:
        return y
    _, cross = signal.csd(x, y, rate, nperseg=size, detrend=False)
    cross = ndimage.uniform_filter1d(cross.real, 3) + 1j * ndimage.uniform_filter1d(cross.imag, 3)
    f = np.fft.rfftfreq(size, 1 / rate)
    turn = -np.angle(cross) * np.interp(f, TURN_HZ, (1, 0))
    kernel = np.roll(np.fft.irfft(np.exp(1j * turn), size), size // 2)
    full = signal.oaconvolve(np.asarray(y, dtype=np.float64), kernel)
    return full[size // 2: size // 2 + len(y)].astype(np.float32)


def spoken(x: np.ndarray, rate: int, pause: float, margin: float) -> list[tuple[int, int]]:
    """The stretches between silences of ``pause`` seconds, as sample ranges."""
    hop = max(1, rate // 20)
    n = -(-len(x) // hop)
    power = np.add.reduceat(np.asarray(x, dtype=np.float64) ** 2, np.arange(0, len(x), hop)) / hop
    level = 10 * np.log10(power + 1e-12)
    # The loudest fifth of a second, so not a click. A share of the time will not do:
    # someone who listens is silent for 95 % of a minute, and silence is then measured
    # against silence.
    top = np.sort(level)[-min(LOUDEST, n)]
    if top < SILENT_DB:
        return []
    noise = min(np.percentile(level, 10) + OVER_NOISE_DB, top - NEAR_LOUD_DB)
    loud = np.flatnonzero(level > min(SILENT_DB, max(top - UNDER_LOUD_DB, noise)))
    margin = round(margin * 20)
    breaks = np.flatnonzero(np.diff(loud) > pause * 20)
    starts, ends = loud[np.r_[0, breaks + 1]], loud[np.r_[breaks, len(loud) - 1]] + 1
    return [(max(0, a - margin) * hop, len(x) if b + margin >= n else (b + margin) * hop)
            for a, b in zip(starts, ends, strict=True)]


class ReuseEngine:
    def __init__(self, command: str, model, name: str, rate: int | None = None):
        self.command, self.model, self.name = command, model, name
        self.rate = rate  # the highest to work at; what is above half of it is lost

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        return self.process_all([audio], rate)[0]

    def process_all(self, pieces: list[np.ndarray], rate: int) -> list[np.ndarray]:
        pieces = [np.asarray(x, dtype=np.float32).reshape(-1) for x in pieces]
        if not self.rate or rate <= self.rate:
            return self._process(pieces, rate)
        low = [resample(x, rate, self.rate).astype(np.float32) for x in pieces]
        out = [resample(y, self.rate, rate).astype(np.float32)
               for y in self._process(low, self.rate)]
        return [np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]
                for x, y in zip(pieces, out, strict=True)]

    def _process(self, xs: list[np.ndarray], rate: int) -> list[np.ndarray]:
        heard = [len(x) > SHORTEST_S * rate and np.abs(x).max() >= 1e-9 for x in xs]
        if any(heard) and not RATES[0] <= rate <= RATES[1]:
            raise EngineError(f"{self.name} takes 8 to 48 kHz, not {rate} Hz")
        made = [x.copy() for x in xs]
        sent = [(i, a, b) for i, x in enumerate(xs) if heard[i]
                for a, b in spoken(x, rate, *SENT) if b - a > SHORTEST_S * rate]
        cut_up = {"audio_chunk_duration_sec": CHUNK_S, "audio_chunk_overlap_sec": OVERLAP_S}
        for long, options in ((False, {}), (True, cut_up)):
            places = [(i, a, b) for i, a, b in sent if (b - a > CHUNK_S * rate) == long]
            pieces = self._convert([xs[i][a:b] for i, a, b in places], rate, options)
            for (i, a, b), piece in zip(places, pieces, strict=True):
                made[i][a:b] = piece
        return [self._used(x, y, rate) if was else y
                for x, y, was in zip(xs, made, heard, strict=True)]

    def _used(self, x: np.ndarray, made: np.ndarray, rate: int) -> np.ndarray:
        """The recording with the model's answer where something is said."""
        out = x.copy()
        for a, b in spoken(x, rate, *USED):
            weight = np.ones(b - a, dtype=np.float32)
            fade = np.linspace(0, 1, min(int(FADE_S * rate), b - a), dtype=np.float32)
            if a > 0:
                weight[: len(fade)] = fade
            if b < len(x):
                weight[len(weight) - len(fade):] *= fade[::-1]
            out[a:b] += weight * (made[a:b] - x[a:b])
        return turn_back(x, out, rate) if self.name.startswith("reuse:laughter") else out

    def _convert(self, pieces: list[np.ndarray], rate: int, options: dict) -> list[np.ndarray]:
        if not pieces:
            return []
        made = audiocpp.convert_all(self.command, "reuse", self.model, pieces, rate, **options)
        for x, (out, out_rate) in zip(pieces, made, strict=True):
            if out.shape != x.shape or out_rate != rate:
                raise EngineError(f"{self.name} returned {len(out)} samples at {out_rate} Hz "
                                  f"for {len(x)} at {rate} Hz")
        return [out for out, _ in made]


@register("reuse")
def _load(argument: str) -> Loaded:
    which, _, rate = argument.partition(":")
    if which not in MODELS:
        raise EngineError(f"unknown RE-USE model {which!r}; there is only 'laughter'")
    if rate and not (rate.isdecimal() and RATES[0] <= int(rate) <= RATES[1]):
        raise EngineError(f"RE-USE works at 8000 to 48000 Hz, not {rate!r}")
    started = time.perf_counter()
    engine = ReuseEngine(audiocpp.program(), ensure(MODELS[which]),
                         f"reuse:{argument}" if argument else "reuse",
                         int(rate) if rate else None)
    return Loaded(engine, load_seconds=time.perf_counter() - started,
                  notes={"revision": _REVISION, "audio.cpp": audiocpp.VERSION})
