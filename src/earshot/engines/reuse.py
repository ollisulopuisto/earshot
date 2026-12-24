"""RE-USE (NVIDIA, 9.6M parameters): repairs a voice without speaking it again.

    earshot bench --engine reuse
    earshot bench --engine reuse:laughter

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

# Eight seconds at 48 kHz took 4.4 GB (M1 Max, 2026-12-24) and memory grows with
# the length, so longer recordings go through in overlapping pieces.
CHUNK_S = 8
OVERLAP_S = 1
SHORTEST_S = 0.025  # the model refuses 20 ms and less
RATES = (8000, 48000)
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


class ReuseEngine:
    def __init__(self, command: str, model, name: str):
        self.command, self.model, self.name = command, model, name

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(x) <= SHORTEST_S * rate or np.abs(x).max() < 1e-9:
            return x.copy()
        if not RATES[0] <= rate <= RATES[1]:
            raise EngineError(f"{self.name} takes 8 to 48 kHz, not {rate} Hz")
        options = {}
        if len(x) > CHUNK_S * rate:
            options = {"audio_chunk_duration_sec": CHUNK_S, "audio_chunk_overlap_sec": OVERLAP_S}
        out, out_rate = audiocpp.convert(self.command, "reuse", self.model, x, rate, **options)
        if out.shape != x.shape or out_rate != rate:
            raise EngineError(f"{self.name} returned {len(out)} samples at {out_rate} Hz "
                              f"for {len(x)} at {rate} Hz")
        return turn_back(x, out, rate) if self.name == "reuse:laughter" else out


@register("reuse")
def _load(argument: str) -> Loaded:
    if argument not in MODELS:
        raise EngineError(f"unknown RE-USE model {argument!r}; there is only 'laughter'")
    started = time.perf_counter()
    engine = ReuseEngine(audiocpp.program(), ensure(MODELS[argument]),
                         f"reuse:{argument}" if argument else "reuse")
    return Loaded(engine, load_seconds=time.perf_counter() - started,
                  notes={"revision": _REVISION, "audio.cpp": audiocpp.VERSION})
