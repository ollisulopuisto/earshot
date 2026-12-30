"""Whether an engine can run on this computer, and what it would fetch first.

Nothing is loaded or downloaded to find out, so a host can ask before it offers the
engine to anyone: `earshot check --engine route --json`.
"""

from __future__ import annotations

import hashlib
import importlib.util
from collections.abc import Callable
from typing import NamedTuple

from . import __version__, engines, fetch, quality
from .engines import (
    audiocpp,
    audiosr,
    dpdfnet,
    keepvoice,
    lavasr,
    mossformer2,
    novasr,
    reuse,
    route,
    sidon,
    unipase,
    universr,
)


class Needs(NamedTuple):
    assets: tuple[fetch.Asset, ...] = ()
    extras: tuple[tuple[str, str], ...] = ()  # (module, the extra that installs it)
    problems: tuple[str, ...] = ()
    engines: tuple[str, ...] = ()  # the specs it runs


def _torch(extra: str, *more: str) -> tuple[tuple[str, str], ...]:
    return tuple((module, extra) for module in ("torch", "torchaudio", *more))


def _cpp(model: fetch.Asset) -> Needs:
    if not audiocpp.offered():
        return Needs(problems=(
            "audio.cpp is fetched for Apple Macs only; set EARSHOT_AUDIOCPP to your own build",))
    own = audiocpp.own_program()
    return Needs((model,) if own else (audiocpp.PROGRAM, model))


def _sidon(argument: str) -> Needs:
    if argument == "cpp":
        return _cpp(sidon.CPP_MODEL)
    return Needs(sidon.assets_for(engines.torch_device()), _torch("sidon", "transformers"))


def _refused(scheme: str) -> Callable[[str], Needs]:
    """Formats that are known and cannot be hosted; loading them only says why."""
    def why(argument: str) -> Needs:
        try:
            engines.load(f"{scheme}:{argument}")
        except engines.EngineError as exc:
            return Needs(problems=(str(exc),))
        return Needs()
    return why


def _route(argument: str) -> Needs:
    rules = route.parse(argument)
    # The detectors: without them noise and echo go unnoticed, with no error to say so.
    return Needs((dpdfnet.WEIGHTS["dpdfnet"], *quality.ASSETS), (("onnxruntime", "dpdfnet"),),
                 engines=tuple(dict.fromkeys(rules.values())))


NEEDS: dict[str, Callable[[str], Needs]] = {
    "audiosr": lambda _: Needs(audiosr.ASSETS),
    "chain": lambda a: Needs(engines=tuple(p.strip() for p in a.split("+") if p.strip())),
    "deepfilternet": lambda _: Needs(extras=_torch("deepfilternet", "df")),
    "dpdfnet": lambda _: Needs((dpdfnet.WEIGHTS["dpdfnet"],), (("onnxruntime", "dpdfnet"),)),
    "dpdfnet-small": lambda _: Needs(
        (dpdfnet.WEIGHTS["dpdfnet-small"],), (("onnxruntime", "dpdfnet"),)),
    "gate": lambda a: Needs(engines=(a,)),
    "keepvoice": lambda a: Needs(
        engines=(a.split(":", 1)[1] if a.split(":")[0] in keepvoice.KEEP else a,)),
    "keepzero": lambda a: Needs(engines=(a,)),
    "lavasr": lambda _: Needs(lavasr.ASSETS, (("onnxruntime", "lavasr"), ("yaml", "lavasr"))),
    "mossformer2": lambda _: Needs(
        mossformer2.ASSETS, _torch("mossformer2", "rotary_embedding_torch", "torchinfo")),
    "novasr": lambda _: Needs(novasr.ASSETS, _torch("novasr", "NovaSR")),
    "reuse": lambda a: _cpp(reuse.MODELS[a.partition(":")[0]]),  # the rest is a rate
    "route": _route,
    "router": lambda a: Needs(engines=(a.rpartition("@")[0] or a,)),
    "sidon": _sidon,
    "tonematch": lambda a: Needs(engines=(a,)),
    "unipase": lambda _: Needs(unipase.ASSETS, _torch("unipase", "omegaconf", "einops")),
    "universr": lambda _: Needs(universr.ASSETS, _torch("universr", "universr")),
    "wpe": lambda _: Needs(extras=(("nara_wpe", "wpe"),)),
    **{scheme: _refused(scheme) for scheme in ("aax", "ara2", "protools")},
    **dict.fromkeys(("vst3", "au"), lambda _: Needs(extras=(("pedalboard", "vst3"),))),
}
NOTHING = frozenset({
    "body", "declick", "declip", "dehum", "deplosive", "deresonate",
    "desaturate", "fillgaps", "highpass", "late", "notch", "passthrough", "voicetone",
})
# Bytes, read from the pinned files; the ones not here are not known.
SIZES = {
    audiocpp.PROGRAM.name: 46786811,
    "audiocpp/reuse-nemotronlabs-f32.gguf": 38675712,
    "audiocpp/reuse-laughter-f32.gguf": 38675712,
    "audiocpp/sidon-v0.1-f32.gguf": 984276544,
    "dnsmos/sig_bak_ovr.onnx": 1157965,
    "dpdfnet/dpdfnet8_48khz_hr.onnx": 14857107,
    "dpdfnet/dpdfnet2_48khz_hr.onnx": 10493337,
    "lavasr/denoiser_core_legacy_fixed63.onnx": 1815317,
    "lavasr/enhancer_backbone.onnx": 190195,
    "lavasr/enhancer_backbone.onnx.data": 51773440,
    "lavasr/enhancer_spec_head.onnx": 7484,
    "lavasr/enhancer_spec_head.onnx.data": 4263936,
    "mossformer2-se-48k/last_best_checkpoint.pt": 221552019,
    "sidon/feature_extractor_cpu.pt": 795498929,
    "sidon/decoder_cpu.pt": 209824877,
    "sidon/w2v-bert-2.0/preprocessor_config.json": 275,
    "unipase/DeWavLM-Omni.pt": 1261992190,
    "unipase/Adapter.pt": 458130478,
    "unipase/Vocoder_DWO-L1.pt": 454996467,
    "unipase/PostNet.pt": 11144698,
}


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def needs(spec: str) -> Needs:
    """Everything ``spec`` needs, the engines it runs included."""
    scheme, _, argument = spec.partition(":")
    if scheme not in engines.schemes():
        return Needs(problems=(f"unknown engine {spec!r}",))
    try:
        own = NEEDS[scheme](argument) if scheme in NEEDS else Needs()
    except (KeyError, engines.EngineError) as exc:
        return Needs(problems=(f"{spec}: {exc}",))
    every = [own, *(needs(inner) for inner in own.engines)]
    return Needs(*(tuple(dict.fromkeys(item for one in every for item in getattr(one, field)))
                   for field in Needs._fields))


def weights(spec: str) -> str:
    """One digest for all the weights ``spec`` may use, for a host's cache key."""
    listed = sorted(f"{asset.name} {asset.sha256}" for asset in needs(spec).assets)
    return hashlib.sha256("\n".join(listed).encode()).hexdigest()


def check(spec: str) -> dict:
    needed = needs(spec)
    absent = dict.fromkeys(extra for module, extra in needed.extras if not _installed(module))
    problems = [f"not installed: pip install 'earshot[{extra}]'" for extra in absent]
    problems += needed.problems
    missing = fetch.missing(needed.assets)
    sizes = [SIZES.get(asset.name) for asset in missing]
    return {
        "schema": 1,
        "engine": spec,
        "version": __version__,
        "takes": ["speech"] if spec.partition(":")[0] == "route" else [],  # restore --speech
        "usable": not problems,
        "problems": problems,
        "models": list(needed.engines) or [spec],
        "weights": weights(spec),
        "missing": [{"name": asset.name, "bytes": size, "about": asset.about}
                    for asset, size in zip(missing, sizes, strict=True)],
        # None when a size is not known: a sum without it would promise too little.
        "download_bytes": None if None in sizes else sum(sizes),
    }
