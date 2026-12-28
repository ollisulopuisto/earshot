"""Sidon — speech restoration by resynthesis from w2v-BERT 2.0 features.

    earshot bench --engine sidon
    earshot bench --engine sidon:cpp     # the same weights through audio.cpp

The research survey's first pick (docs/research/2026-10-03-speech-restoration-
survey.md): MIT code and weights, 48 kHz output, and a self-reported speaker
similarity of 0.961 against Miipher's 0.930 on LibriTTS. It works like
UniPASE in kind — damaged speech becomes self-supervised features and a
decoder speaks them again — so expect the same two risks the bench found for
UniPASE until measured: harm to clean audio, and identity drift.

Wired as upstream's own demo does it (the sidon_demo_beta Space): peak to
0.9, a 50 Hz high-pass, 16 kHz into the SeamlessM4T filterbank front end,
the TorchScript feature extractor and decoder in 96 s chunks with the last
feature frame carried across, 960 samples trimmed per chunk, and the 48 kHz
result cut to length. The demo's own peak normalisation is undone at the
end so the take keeps the input's level; the bench matches loudness anyway,
but a 0.9-peak output would look like a level change to every other probe.

``sidon:cpp`` needs no torch and uses the Mac's GPU, which these exports cannot. On
an M1 Max (2026-12-24) it took 33 s for two minutes instead of 106, and its
waveform correlated 0.957 to 0.997 with this one on eight EARS clips.
"""

from __future__ import annotations

import time

import numpy as np

from ..audio import fit_length, resample
from ..fetch import Asset, ensure, ensure_all
from . import (
    EngineError,
    Loaded,
    audiocpp,
    configure_torch_threads,
    register,
    torch_device,
)
from .reuse import FADE_S, spoken

PAUSE_S = 1.0  # a longer silence is sent as one of this length
_REVISION = "b3b02d8bbd55fdbc410e6e46e76ef95ace4fbf52"
_BASE = f"https://huggingface.co/sarulab-speech/sidon-v0.1/resolve/{_REVISION}/"
_W2V_REVISION = "da985ba0987f70aaeb84a80f2851cfac8c697a7b"
_DIGESTS = {
    "feature_extractor_cpu.pt": "fd9abc906a9048b3c047bd3d246a25f6485d09c2d6bb85e098f527f844efc019",
    "decoder_cpu.pt": "34dcc80fab75bd1336369ba5b2063f6da475887aa824db94b495c4059c5fdea4",
    "feature_extractor_cuda.pt": "c3739c332da4ce00cc9019a328bcb19ee8f863ac5eb0b52386672772aab836ce",
    "decoder_cuda.pt": "a789c71f54ca7db4b28becdc87c5e8b9260cb568cca462d502c54900db74a1cc",
}
_PREPROCESSOR = Asset(
    "sidon/w2v-bert-2.0/preprocessor_config.json",
    f"https://huggingface.co/facebook/w2v-bert-2.0/resolve/{_W2V_REVISION}/"
    "preprocessor_config.json",
    "8e6281aad64f97e40534135a59dcc5d33571efae376f2a25adf5551951897ab4",
    "w2v-BERT 2.0 filterbank settings, MIT",
)


def assets_for(device: str) -> tuple[Asset, ...]:
    """The TorchScript files are exported per device; fetch only one set."""
    kind = "cuda" if device.startswith("cuda") else "cpu"
    return tuple(
        Asset(f"sidon/{name}", _BASE + name, _DIGESTS[name], f"Sidon v0.1 {name}, MIT")
        for name in (f"feature_extractor_{kind}.pt", f"decoder_{kind}.pt")
    ) + (_PREPROCESSOR,)


# For the pinning test and for fetching everything by hand.
ASSETS: tuple[Asset, ...] = assets_for("cpu") + assets_for("cuda")[:2]
CPP_MODEL = Asset(
    "audiocpp/sidon-v0.1-f32.gguf",
    "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/"
    "11e3c47bb075d56ca5ecce2a71efd10a912188a9/Sidon-GGUF/sidon-v0.1-f32.gguf",
    "5af689683a8142764dd69c956a87455c34f8b685cce90ac4bcb722037bc8e360",
    "Sidon v0.1 for audio.cpp, MIT, 984 MB",
)

MODEL_RATE = 16000
OUTPUT_RATE = 48000
CHUNK_S = 96
# How late Sidon's speech comes out: 10 ms of padding on the left, less 2.5 ms, probably
# because a feature is measured over 25 ms and spoken into 20 ms from the same start.
# Removing all 10 ms left ten real voices 117 samples early (median, 2026-12-25).
DELAY = (160 - (400 - 320) // 2) * OUTPUT_RATE // MODEL_RATE  # 360 samples, 7.5 ms


class SidonEngine:
    name = "sidon"

    def __init__(self):
        try:
            import torch
            import torchaudio  # noqa: F401
            import transformers
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise EngineError(
                "the sidon engine needs the 'sidon' extra: pip install earshot[sidon]"
            ) from exc
        configure_torch_threads()
        self.device = torch_device()
        if self.device == "mps":
            self.device = "cpu"  # exported for cpu and cuda only
        paths = ensure_all(assets_for(self.device))
        try:
            self.feature_extractor = torch.jit.load(str(paths[0]), map_location=self.device)
            self.decoder = torch.jit.load(str(paths[1]), map_location=self.device)
            self.preprocessor = transformers.SeamlessM4TFeatureExtractor.from_pretrained(
                str(paths[2].parent)
            )
        except Exception as exc:
            raise EngineError(f"could not start Sidon: {exc}") from exc

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        import torch
        import torchaudio

        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(x) == 0:
            return x
        peak = float(np.abs(x).max())
        if peak < 1e-9:
            return np.zeros_like(x)
        scale = 0.9 / peak
        wav = torch.from_numpy(x * scale).view(1, -1)
        wav = torchaudio.functional.highpass_biquad(wav, rate, 50)
        wav = torchaudio.functional.resample(wav, rate, MODEL_RATE)
        wav = torch.nn.functional.pad(wav, (0, 24000))
        pieces, carried = [], None
        try:
            with torch.inference_mode():
                for chunk in wav.view(-1).split(MODEL_RATE * CHUNK_S):
                    inputs = self.preprocessor(
                        torch.nn.functional.pad(chunk, (160, 160)).numpy(),
                        sampling_rate=MODEL_RATE, return_tensors="pt",
                    )
                    feature = self.feature_extractor(
                        inputs["input_features"].to(self.device))["last_hidden_state"]
                    if carried is not None:
                        feature = torch.cat([carried, feature], dim=1)
                    pieces.append(self.decoder(feature.transpose(1, 2)).view(-1)[:-960].cpu())
                    carried = feature[:, -1:]
        except Exception as exc:
            raise EngineError(f"Sidon failed: {exc}") from exc
        # Upstream's demo keeps the padding and the delay it causes. The padding is
        # kept here too, and the delay removed.
        out = torch.cat(pieces).numpy().astype(np.float32)[DELAY:] / scale
        return _fit(out, rate, len(x))


def _said(x: np.ndarray, rate: int) -> list[tuple[int, int]]:
    """The parts of ``x`` with sound in them, each with half a pause on either side."""
    return spoken(x, rate, PAUSE_S, PAUSE_S / 2)


def _apart(y: np.ndarray, parts: list[tuple[int, int]], n: int, rate: int) -> np.ndarray:
    """Put what was sent as one back where each part was, with silence between."""
    out = np.zeros(n, dtype=np.float32)
    at = 0
    for a, b in parts:
        piece = y[at:at + b - a].copy()
        at += b - a
        fade = np.linspace(0, 1, min(round(FADE_S * rate), len(piece)), dtype=np.float32)
        if a > 0:
            piece[: len(fade)] *= fade
        if b < n:
            piece[len(piece) - len(fade):] *= fade[::-1]
        out[a:b] = piece
    return out


def _fit(out: np.ndarray, rate: int, n: int) -> np.ndarray:
    """From 48 kHz to ``n`` samples at ``rate``."""
    if rate != OUTPUT_RATE:
        out = resample(out, OUTPUT_RATE, rate)
    return fit_length(out, n)


class SidonCppEngine:
    name = "sidon:cpp"

    def __init__(self, command: str, model):
        self.command, self.model = command, model

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        peak = float(np.abs(x).max()) if len(x) else 0.0
        parts = _said(x, rate) if peak >= 1e-9 else []
        if not parts:
            return np.zeros_like(x)
        # Someone who listens is silent for most of a minute, which took as long as speech.
        # Pauses are shortened, not cut out, and it all goes in one piece: Sidon hears the
        # same words before and after, and the model is loaded once.
        sent = x if parts == [(0, len(x))] else np.concatenate([x[a:b] for a, b in parts])
        # Room for the delay and no more: half a second of silence here changed how
        # Sidon spoke the rest, down to a correlation of 0.72 with ``sidon``.
        padded = np.concatenate([sent, np.zeros(-(-rate // 100), dtype=np.float32)])
        out, out_rate = audiocpp.convert(self.command, "sidon", self.model, padded, rate)
        if out_rate != OUTPUT_RATE:
            raise EngineError(f"{self.name} returned {out_rate} Hz, not {OUTPUT_RATE}")
        out = _fit(out[DELAY:] * np.float32(peak / 0.9), rate, len(sent))
        return out if sent is x else _apart(out, parts, len(x), rate)


@register("sidon")
def _load(argument: str) -> Loaded:
    """``sidon`` or ``sidon:cpp``."""
    if argument not in ("", "cpp"):
        raise EngineError(f"sidon takes only 'cpp', not {argument!r}")
    started = time.perf_counter()
    if argument:
        engine = SidonCppEngine(audiocpp.program(), ensure(CPP_MODEL))
        return Loaded(engine, load_seconds=time.perf_counter() - started,
                      notes={"audio.cpp": audiocpp.VERSION})
    engine = SidonEngine()
    return Loaded(engine, load_seconds=time.perf_counter() - started,
                  notes={"revision": _REVISION, "device": engine.device})
