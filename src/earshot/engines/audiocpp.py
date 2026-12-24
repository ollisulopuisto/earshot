"""Run a model through audio.cpp, a native program that uses the Mac's GPU.

https://github.com/0xShug0/audio.cpp, Apache-2.0. The project changes daily, so
one release is pinned by checksum. It ships a build for Apple Macs, which is
fetched on first use; anywhere else ``EARSHOT_AUDIOCPP`` names an
``audiocpp_cli`` of your own.

One process is started for each call. That costs about 0.3 s (M1 Max,
2026-12-24) and leaves no state behind between recordings.
"""

from __future__ import annotations

import os
import platform
import subprocess
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from ..fetch import Asset, digest, ensure
from . import EngineError

VERSION = "v0.9.9"
_RELEASE = f"audio-{VERSION}-bin-macos-arm64-metal"
PROGRAM = Asset(
    f"audiocpp/{_RELEASE}.tar.gz",
    f"https://github.com/0xShug0/audio.cpp/releases/download/{VERSION}/{_RELEASE}.tar.gz",
    "bf02f66333e74a22cf30423e9780e4a00f6de9c61ca3236073895c3ef4098e25",
    f"audio.cpp {VERSION} for Apple Macs, Apache-2.0, 47 MB",
)
PROGRAM_SHA256 = "2706206f3b862b46d18ca08d52427ce840ef799f615d9ce43a4caf3b00155f1a"
# It links no network functions, but it has no use for tokens either.
_HANDED_ON = ("PATH", "HOME", "TMPDIR", "LANG", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")


def offered() -> bool:
    """Whether this computer can run it: an Apple Mac, or a build of your own is named."""
    return bool(os.environ.get("EARSHOT_AUDIOCPP")) or (
        platform.system(), platform.machine()) == ("Darwin", "arm64")


def program() -> str:
    """The path of ``audiocpp_cli``, fetched if this is a Mac that can run it."""
    own = os.environ.get("EARSHOT_AUDIOCPP")
    if own:
        if not os.access(own, os.X_OK):
            raise EngineError(f"EARSHOT_AUDIOCPP is not a program that can be run: {own}")
        return own
    if not offered():
        raise EngineError(
            "audio.cpp is fetched for Apple Macs only; build or download audiocpp_cli "
            "(https://github.com/0xShug0/audio.cpp) and set EARSHOT_AUDIOCPP to its path")
    archive = ensure(PROGRAM)
    target = archive.parent / _RELEASE / "audiocpp_cli"
    if not target.exists() or digest(target) != PROGRAM_SHA256:
        # Unpacked aside and moved, so that an interrupted run leaves no half of it.
        with tempfile.TemporaryDirectory(dir=archive.parent) as aside:
            with tarfile.open(archive) as tar:
                tar.extractall(aside, filter="data")
            if digest(Path(aside) / "audiocpp_cli") != PROGRAM_SHA256:
                raise EngineError("the audiocpp_cli in the archive has the wrong checksum")
            target.parent.mkdir(exist_ok=True)
            (Path(aside) / "audiocpp_cli").replace(target)
    return str(target)


def convert(command: str, family: str, model: str, audio: np.ndarray, rate: int,
            **options) -> tuple[np.ndarray, int]:
    """Send ``audio`` through a speech-to-speech model; return the result and its rate."""
    import soundfile as sf

    with tempfile.TemporaryDirectory(prefix="earshot-") as folder:
        source, made = Path(folder) / "in.wav", Path(folder) / "out.wav"
        sf.write(source, audio, rate, subtype="FLOAT")
        call = [command, "--task", "s2s", "--family", family, "--model", str(model),
                "--backend", os.environ.get("EARSHOT_AUDIOCPP_BACKEND", "best"),
                "--threads", os.environ.get("EARSHOT_NUM_THREADS", "4"),
                "--audio", str(source), "--out-format", "float32", "--out", str(made)]
        for name, value in options.items():
            call += ["--request-option", f"{name}={value}"]
        done = subprocess.run(call, capture_output=True, text=True, check=False,
                              env={k: os.environ[k] for k in _HANDED_ON if k in os.environ})
        if done.returncode or not made.exists():
            said = (done.stderr or done.stdout or "").strip()[-600:]
            raise EngineError(f"audio.cpp failed on {family} ({done.returncode}): {said}")
        out, out_rate = sf.read(made, dtype="float32")
    return out, out_rate
