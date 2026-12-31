"""Run a model through audio.cpp, a native program that uses the Mac's GPU.

https://github.com/0xShug0/audio.cpp, Apache-2.0. The project changes daily, so
one release is pinned by checksum. It ships a build for Apple Macs, which is
fetched on first use; anywhere else ``EARSHOT_AUDIOCPP`` names an
``audiocpp_cli`` of your own.

One process is started for each call of ``convert`` or ``convert_all``. That costs about
0.3 s (M1 Max, 2026-12-24) and leaves no state behind between recordings. The project's
server keeps models loaded, but answers in 16 bits and ignores SIGTERM while it works.
"""

from __future__ import annotations

import os
import platform
import subprocess
import tarfile
import tempfile
import threading
from pathlib import Path

import numpy as np

from .. import memory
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
    return bool(own_program()) or (
        platform.system(), platform.machine()) == ("Darwin", "arm64")


def own_program() -> str:
    return os.environ.get("EARSHOT_AUDIOCPP", "")


def program() -> str:
    """The path of ``audiocpp_cli``, fetched if this is a Mac that can run it."""
    own = own_program()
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


_running: set[subprocess.Popen] = set()
_stopped = threading.Event()

# One call holds a model and its workspace (4.5 GB for a minute of Sidon, M1 Max,
# 2026-12-29), so the machine's memory decides how many run at once - see ``memory``.
_slots: threading.BoundedSemaphore | None = None
_slots_lock = threading.Lock()


def _slot() -> threading.BoundedSemaphore | None:
    """The semaphore that keeps a batch from starting more calls than fit, made once."""
    global _slots
    with _slots_lock:
        if _slots is None:
            allowed = memory.calls_at_once()
            _slots = threading.BoundedSemaphore(allowed) if allowed else None
    return _slots


def stop() -> None:
    """End every child program and start no more, for a caller that is being ended itself.

    An exception ends the one its own thread waits for; the other threads' would go on
    using the GPU for as long as a minute of sound takes."""
    _stopped.set()
    for child in list(_running):
        child.kill()


def _run(call: list[str]) -> tuple[int, str]:
    """The exit code, and what it said."""
    env = {k: os.environ[k] for k in _HANDED_ON if k in os.environ}
    with subprocess.Popen(call, text=True, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        _running.add(child)
        try:
            if _stopped.is_set():  # it was started while the others were being ended
                child.kill()
            out, err = child.communicate()
        except BaseException:
            child.kill()
            raise
        finally:
            _running.discard(child)
    if _stopped.is_set():
        raise EngineError("stopped")
    return child.returncode, (err or out or "").strip()


def convert(command: str, family: str, model: str, audio: np.ndarray, rate: int,
            **options) -> tuple[np.ndarray, int]:
    """Send ``audio`` through a speech-to-speech model; return the result and its rate."""
    return convert_all(command, family, model, [audio], rate, **options)[0]


def convert_all(command: str, family: str, model: str, pieces: list[np.ndarray], rate: int,
                **options) -> list[tuple[np.ndarray, int]]:
    """``convert`` for several pieces, each on its own, with the model loaded once."""
    import soundfile as sf

    with tempfile.TemporaryDirectory(prefix="earshot-") as folder:
        given, made = Path(folder) / "in", Path(folder) / "out"
        given.mkdir()
        made.mkdir()
        names = [f"{i:04d}.wav" for i in range(len(pieces))]
        for name, audio in zip(names, pieces, strict=True):
            sf.write(given / name, audio, rate, subtype="FLOAT")
        call = [command, "--task", "s2s", "--family", family, "--model", str(model),
                "--backend", os.environ.get("EARSHOT_AUDIOCPP_BACKEND", "best"),
                "--threads", os.environ.get("EARSHOT_NUM_THREADS", "4"), "--out-format", "float32"]
        if len(pieces) == 1:
            call += ["--audio", str(given / names[0]), "--out", str(made / names[0])]
        else:
            call += ["--batch-audio-dir", str(given), "--batch-audio-role", "audio",
                     "--out-dir", str(made)]
        for name, value in options.items():
            call += ["--request-option", f"{name}={value}"]
        slot = _slot()
        if slot is None:
            code, said = _run(call)
        else:
            with slot:
                code, said = _run(call)
        if code or not all((made / name).exists() for name in names):
            raise EngineError(f"audio.cpp failed on {family} ({code}): {said[-600:]}")
        return [sf.read(made / name, dtype="float32") for name in names]
