"""DPDFNet — a small denoiser that leaves clean speech almost as it was.

    earshot restore talk.wav --engine dpdfnet

DeepFilterNet2 with dual-path recurrent blocks (Ceva, 2025, arXiv 2512.16420,
Apache-2.0): the 48 kHz export with eight of them. One 10 ms frame in, one out,
and a state vector between them. The banding and the deep filter are inside the
graph, so nothing had to be ported but a windowed FFT, and onnxruntime is all
it needs.

``dpdfnet:12`` leaves the noise at most 12 dB down, by mixing the input back in.
``dpdfnet-small`` has two blocks instead of eight and takes about half the time.

Tried on top and left out, on six EARS excerpts with real noise 5 and 20 dB
under the voice (2026-12-23): running the audio backwards as well, or shifted
half a frame, and averaging (at most +0.07 PESQ for twice the time); starting
the model on two seconds of mirrored audio (+0.02); and putting back whatever
the voice would mask (-0.1 PESQ for +0.004 speaker similarity). The averages
with MossFormer2 gained 0.03 to 0.06.
"""

from __future__ import annotations

import time
import warnings

import numpy as np

from ..fetch import Asset, ensure
from . import EngineError, Loaded, cpu_thread_budget, mlx_gpu, register

MODEL_RATE = 48000
SIZE, HOP = 960, 480
# Pieces are cleaned side by side, one per core. Their length is fixed and not
# the core count's business, so every machine returns the same samples.
PIECE_S = 20.0
LEAD_S = 2.0  # heard before each piece, so that its state has settled
FADE_S = 0.05
LAG = 4  # frames the graph holds back, as upstream's own offline path assumes
_REVISION = "dd6818d00f50c836fed43a6243ebe49116de5964"
WEIGHTS = {
    name: Asset(
        f"dpdfnet/{file}",
        f"https://huggingface.co/Ceva-IP/DPDFNet/resolve/{_REVISION}/onnx/{file}",
        sha256, about)
    for name, file, sha256, about in (
        ("dpdfnet", "dpdfnet8_48khz_hr.onnx",
         "7b3afbb260a08fe9af3d16e3bda992971be1e7e951d1dee7c2d235f5c43f5631",
         "DPDFNet-8 48 kHz, 14.9 MB, Apache-2.0"),
        ("dpdfnet-small", "dpdfnet2_48khz_hr.onnx",
         "7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b",
         "DPDFNet-2 48 kHz, 10.6 MB, Apache-2.0"),
    )
}


def _window() -> np.ndarray:
    sine = np.sin(np.pi * (np.arange(SIZE) + 0.5) / SIZE)
    return np.sin(np.pi / 2 * sine**2)


def _numbers(text: str) -> list[float]:
    return [float(value) for value in text.split(",")]


class DPDFNetEngine:
    _on_gpu = None  # the network through MLX, where it can be

    def __init__(self, attenuation_db: float = 0.0, model: str = "dpdfnet"):
        try:
            import onnxruntime
        except ImportError as exc:
            raise EngineError(
                "the dpdfnet engine needs the 'dpdfnet' extra: pip install earshot[dpdfnet]"
            ) from exc
        options = onnxruntime.SessionOptions()
        # A frame is too little work to share; more threads only wait.
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        path = ensure(WEIGHTS[model])
        self._session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"])
        self._inputs = [node.name for node in self._session.get_inputs()]
        meta = self._session.get_modelmeta().custom_metadata_map
        start = _numbers(meta["erb_norm_init"]) + _numbers(meta["spec_norm_init"])
        self._start = np.zeros(int(meta["state_size"]), dtype=np.float32)
        self._start[: len(start)] = start
        if model == "dpdfnet" and mlx_gpu.wanted():
            from .dpdfnet_mlx import Network

            self._on_gpu = Network(path, self._start)
        self.attenuation_db = attenuation_db
        self.name = f"{model}@{attenuation_db:g}dB" if attenuation_db else model

    def _clean(self, x: np.ndarray, enough=None) -> np.ndarray:
        window = _window()
        frames = -(-len(x) // HOP) + 1
        padded = np.zeros((frames + LAG + 1) * HOP)
        padded[HOP : HOP + len(x)] = x
        out = np.zeros(len(padded))
        on_gpu = self._on_gpu
        if on_gpu and mlx_gpu.wanted():  # all of it at once, so nothing to stop early
            heard = np.lib.stride_tricks.sliding_window_view(padded, SIZE)[::HOP][: frames + LAG]
            try:
                bins = on_gpu(np.fft.rfft(heard * window))[LAG:]
            except RuntimeError as exc:
                # The system may end what keeps the GPU too long, or be out of memory for it.
                self._on_gpu = None
                warnings.warn(f"dpdfnet goes on without the GPU: {exc}", stacklevel=2)
            else:
                for index, piece in enumerate(np.fft.irfft(bins, SIZE) * window):
                    out[index * HOP : index * HOP + SIZE] += piece
                return out[HOP : HOP + len(x)]
        state = self._start
        spectrum_in, state_in = self._inputs
        for index in range(frames + LAG):
            bins = np.fft.rfft(padded[index * HOP : index * HOP + SIZE] * window)
            pair = np.stack([bins.real, bins.imag], axis=-1).astype(np.float32)[None, None]
            pair, state = self._session.run(None, {spectrum_in: pair, state_in: state})
            at = (index - LAG) * HOP
            if at >= 0:
                bins = pair[0, 0, :, 0] + 1j * pair[0, 0, :, 1]
                out[at : at + SIZE] += np.fft.irfft(bins, SIZE) * window
                if enough and at % MODEL_RATE == 0 and at and enough(out[HOP : at + HOP]):
                    break
        return out[HOP : HOP + len(x)]

    def _pieces(self, x: np.ndarray, enough=None) -> np.ndarray:
        from concurrent.futures import ThreadPoolExecutor

        piece, lead, fade = (int(s * MODEL_RATE) for s in (PIECE_S, LEAD_S, FADE_S))
        starts = list(range(0, max(1, len(x) - lead), piece))
        if len(starts) == 1:
            return self._clean(x, enough) if enough else self._clean(x)

        def clean(start):
            # The lead-in's last moment is kept, to fade over from the piece before.
            begin = max(0, start - lead)
            stop = len(x) if start == starts[-1] else start + piece
            return self._clean(x[begin:stop])[max(0, start - fade) - begin :]

        # onnxruntime lets go of the interpreter lock while it computes.
        with ThreadPoolExecutor(min(cpu_thread_budget(), len(starts))) as pool:
            done = list(pool.map(clean, starts))
        out = np.empty(len(x))
        out[: len(done[0])] = done[0]
        rise = np.linspace(0, 1, fade)
        for start, part in zip(starts[1:], done[1:]):
            seam = slice(start - fade, start)
            out[seam] = (1 - rise) * out[seam] + rise * part[:fade]
            out[start : start - fade + len(part)] = part[fade:]
        return out

    def process(self, audio: np.ndarray, rate: int, enough=None) -> np.ndarray:
        """``enough(the result so far)`` is asked after each second of a recording short
        enough to go in whole, at 48 kHz. At its yes the rest is left silent."""
        from math import gcd

        from scipy.signal import resample_poly

        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        if not np.any(x):
            return x.astype(np.float32)
        common = gcd(int(rate), MODEL_RATE)
        up, down = MODEL_RATE // common, rate // common
        out = self._pieces(x, enough) if up == down else self._pieces(resample_poly(x, up, down))
        if up != down:
            out = resample_poly(out, down, up)
            out = np.pad(out, (0, max(0, len(x) - len(out))))[: len(x)]
        if self.attenuation_db:
            kept = 10 ** (-self.attenuation_db / 20)
            out = kept * x + (1 - kept) * out
        return out.astype(np.float32)


def _load(argument: str, model: str) -> Loaded:
    try:
        attenuation = float(argument) if argument else 0.0
    except ValueError:
        attenuation = -1.0
    if not 0 <= attenuation < float("inf"):
        raise EngineError(f"{model} takes an attenuation limit in dB, got {argument!r}")
    started = time.perf_counter()
    engine = DPDFNetEngine(attenuation, model)
    return Loaded(engine, load_seconds=time.perf_counter() - started,
                  notes={"attenuation_db": attenuation, "rate": MODEL_RATE})


@register("dpdfnet")
def _load_large(argument: str) -> Loaded:
    return _load(argument, "dpdfnet")


@register("dpdfnet-small")
def _load_small(argument: str) -> Loaded:
    return _load(argument, "dpdfnet-small")
