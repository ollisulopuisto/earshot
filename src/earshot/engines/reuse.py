"""RE-USE (NVIDIA, 9.6M parameters): repairs a voice without speaking it again.

    earshot bench --engine reuse

The survey's strongest discriminative candidate (docs/research/2026-10-03-
speech-restoration-survey.md). It was put aside there because the first weights
allow non-commercial research only. These are the later NemotronLabs weights, under
OpenMDW 1.1.

Their ``laughter`` variant is left out: on real calls it returns the bass 0.4 to
0.8 ms late (2026-12-24), which breaks the contract. This one stays on the sample.

Upstream needs CUDA for its Mamba layers, so it runs through audio.cpp.
"""

from __future__ import annotations

import time

import numpy as np

from ..fetch import Asset, ensure
from . import EngineError, Loaded, audiocpp, register

_REVISION = "2619b5cc7dcbc0235915104a293d7b94b3b8a1fc"
_BASE = f"https://huggingface.co/audio-cpp/RE-USE-GGUF/resolve/{_REVISION}/"


MODEL = Asset("audiocpp/reuse-nemotronlabs-f32.gguf", _BASE + "reuse-nemotronlabs-f32.gguf",
              "81f47a42fe9e67e123b9a2c16803193d4d28438432ef4a0a063692615f0913f3",
              "NVIDIA RE-USE, OpenMDW-1.1, 39 MB")

# Eight seconds at 48 kHz took 4.4 GB (M1 Max, 2026-12-24) and memory grows with
# the length, so longer recordings go through in overlapping pieces.
CHUNK_S = 8
OVERLAP_S = 1
SHORTEST_S = 0.025  # the model refuses 20 ms and less
RATES = (8000, 48000)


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
        return out


@register("reuse")
def _load(argument: str) -> Loaded:
    if argument:
        raise EngineError(f"reuse takes no argument, not {argument!r}")
    started = time.perf_counter()
    engine = ReuseEngine(audiocpp.program(), ensure(MODEL), "reuse")
    return Loaded(engine, load_seconds=time.perf_counter() - started,
                  notes={"revision": _REVISION, "audio.cpp": audiocpp.VERSION})
