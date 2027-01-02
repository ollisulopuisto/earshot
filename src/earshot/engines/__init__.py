"""Engines: anything that takes damaged speech and hands back speech.

One interface, so the bench never knows what it is measuring. A VST3
plug-in, an ONNX model, a shell command wrapping someone's inference
script — all the same shape:

    engine = load("vst3:/Library/Audio/Plug-Ins/VST3/Thing.vst3")
    restored = engine.process(audio, 48000)

Three rules an engine must keep, because the bench compares sample against
sample and cannot check what it cannot align:

1. **The output has the same number of samples as the input.** An engine
   that trims its own latency reports as damage everything it shifted.
2. **The output is aligned to the input.** If the engine has latency, it
   compensates it. ``Engine.process`` is offline; there is no excuse.
3. **One channel in, one channel out.** Restoration is per microphone. A
   stereo file is two problems, not one.

An engine that cannot keep these declares it by raising ``EngineError``,
which the bench reports rather than swallowing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class EngineError(RuntimeError):
    """The engine could not run, or could not keep its side of the contract."""


class Engine(Protocol):
    """What the bench requires of anything it measures."""

    name: str

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray: ...


@dataclass
class Loaded:
    """An engine plus what it cost to get it.

    ``load_seconds`` is separate from processing time on purpose: a model
    that takes ten seconds to load and then runs at 200× realtime is a
    different proposition from one that loads instantly and crawls, and a
    single "how fast is it" number hides the difference.
    """

    engine: Engine
    load_seconds: float = 0.0
    notes: dict = field(default_factory=dict)


_REGISTRY: dict = {}


def register(scheme: str):
    """Register a loader for ``scheme:rest`` specifications."""

    def decorate(function):
        _REGISTRY[scheme] = function
        return function

    return decorate


def load(spec: str) -> Loaded:
    """Turn ``"scheme:argument"`` into a running engine.

    The scheme is the part before the first colon, so a path with colons in
    it still works. ``"passthrough"`` alone is valid: schemes may take no
    argument.
    """
    scheme, _, argument = spec.partition(":")
    if scheme not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY)) or "none registered"
        raise EngineError(f"unknown engine scheme {scheme!r}; known: {known}")
    return _REGISTRY[scheme](argument)


def schemes() -> list[str]:
    return sorted(_REGISTRY)


def process_in_chunks(
    engine,
    audio: np.ndarray,
    rate: int,
    chunk_seconds: float = 60.0,
    overlap_seconds: float = 2.0,
) -> np.ndarray:
    """Run an engine over a long recording without holding it all at once.

    Memory scales with the length of a single ``process`` call: measured with
    LavaSR in a fresh process, 0.30 GB for 5 s of audio and 1.41 GB for 160 s,
    which puts a 56 minute episode somewhere between 10 and 25 GB. That is
    more than the machine this was written on has free, so restoring a real
    recording — the thing the project exists to do — was being killed while
    the bench, which uses 10 second excerpts, ran perfectly.

    Chunks overlap and are crossfaded linearly rather than butted together.
    Linear is right here because both chunks are the same source and the
    engine should produce nearly the same thing in the overlap, so the two
    ramps sum to unity; an equal-power fade would lift the seam instead.
    The overlap has to be long enough for whatever context the engine keeps
    — the router smooths its band edge over 0.75 s — which is why the default
    is seconds and not milliseconds.

    Anything shorter than one chunk is passed straight through, so short
    signals take exactly the code path they always did.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    chunk = int(chunk_seconds * rate)
    overlap = int(overlap_seconds * rate)
    if chunk <= 0 or len(x) <= chunk:
        return check_contract(x, engine.process(x, rate), getattr(engine, "name", "?"))
    overlap = max(1, min(overlap, chunk // 2))

    # Complementary ramps, so the two halves of a crossfade sum to exactly
    # one and no normalising pass is needed. The obvious linspace(0, 1, n)
    # against its own reverse sums to (n-1)/n instead, which is close enough
    # to pass a -60 dB test and wrong enough to need a full-length weight
    # array to hide it — and that array cost 2.6 GB on a real episode.
    fade_in = np.linspace(0.0, 1.0, overlap + 2, dtype=np.float32)[1:-1]
    fade_out = (1.0 - fade_in).astype(np.float32)

    step = chunk - overlap
    out = np.zeros(len(x), dtype=np.float32)

    start = 0
    while start < len(x):
        stop = min(start + chunk, len(x))
        piece = x[start:stop]
        # Copied, not viewed. An engine that returns its input unchanged
        # hands back a view of the caller's array, and fading that in place
        # silently rewrites the recording being processed — which is how this
        # first went wrong, with 0.38 of error at every seam.
        done = np.array(
            check_contract(piece, engine.process(piece, rate),
                           getattr(engine, "name", "?")),
            dtype=np.float32, copy=True,
        )

        # Fade in everywhere except the start of the recording and out
        # everywhere except the end, so every sample is covered by weights
        # that sum to one without anything having to divide afterwards.
        if start > 0:
            done[:overlap] *= fade_in[: len(done)]
        if stop < len(x):
            tail = min(overlap, len(done))
            done[len(done) - tail:] *= fade_out[:tail]

        out[start:stop] += done
        if stop >= len(x):
            break
        start += step

    return out


def process_all(engine, pieces: list[np.ndarray], rate: int) -> list[np.ndarray]:
    """``engine.process`` for several recordings, each on its own. An engine with a
    ``process_all`` gets them together: one that starts a program for each call starts it once."""
    if len(pieces) > 1 and hasattr(engine, "process_all"):
        return engine.process_all(pieces, rate)
    return [engine.process(x, rate) for x in pieces]


# What a restored file can be written as, by extension.
_OUTPUT_FORMATS = {
    ".wav": ("WAV", "PCM_24"), ".wave": ("WAV", "PCM_24"), "": ("WAV", "PCM_24"),
    ".flac": ("FLAC", "PCM_24"), ".aiff": ("AIFF", "PCM_24"),
    ".aif": ("AIFF", "PCM_24"), ".w64": ("W64", "PCM_24"),
    ".caf": ("CAF", "PCM_24"), ".ogg": ("OGG", "VORBIS"),
}


class _Ahead:
    """Runs ``work`` on the next chunk while the caller is busy with this one.

    A daemon thread, so that a run that is stopped does not wait for it."""

    def __init__(self, work, *args):
        import threading

        self._result = self._error = None

        def run():
            try:
                self._result = work(*args)
            except BaseException as exc:  # noqa: BLE001 - raised again where it is waited for
                self._error = exc

        self._thread = threading.Thread(target=run, daemon=True, name="earshot-ahead")
        self._thread.start()

    def result(self):
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self._result


def process_file_in_chunks(
    engine,
    source,
    target,
    *,
    chunk_seconds: float = 60.0,
    overlap_seconds: float = 2.0,
    on_block=None,
    parallel: int = 1,
) -> tuple[int, int]:
    """Stream ``source`` through ``engine`` into ``target``, a chunk at a time.

    ``process_in_chunks`` chunks the *engine* but not the file: the whole
    recording and the whole result sit in memory beside the engine's own
    workspace - 1.3 GB together for a 56 minute episode, before the
    model's gigabytes even start. This is the same chunking reading and
    writing a chunk at a time, so peak memory is the workspace plus a few
    chunks rather than the episode held whole.

    The output is identical to ``process_in_chunks`` over the whole file:
    same chunk boundaries, same complementary ramps summing to one, same
    single-pass path for anything no longer than a chunk, and the overlap
    zone sums the same two faded values in the same order. The tests assert
    this, not this docstring.

    The audio lands in a sibling temporary file and is renamed onto
    ``target`` only after the last sample is processed: a failure or
    interrupt midway leaves no truncated file under the final name, and an
    existing target survives an unsuccessful run untouched.

    An engine may split ``process`` in two, ``prepare(x, rate)`` for the CPU and
    ``finish(x, prepared, rate)`` for the GPU. The next chunk is then prepared while
    this one is finished; ``finish`` runs in order, and the samples are the same. With
    an attribute ``ahead`` that many are prepared at once, side by side. With ``at_once``
    that many go through ``finish_all(chunks, prepared, rate)`` together. One whose
    ``speech`` is not None is also told at which sample of the file the chunk starts.

    ``on_block(start, input, output)``, when given, is called once per
    flushed region; the regions tile the recording contiguously from 0, so
    a caller can measure levels over the stream without holding it.
    Returns ``(frames, rate)``.

    ``parallel`` is how many chunks of the one file go through the engine at
    the same time. The chunks are independent: each is read from its own place
    and faded at both ends, and the crossfade adds the same two faded values in
    the same order however they were made, so the file is the same one made a
    chunk at a time - the tests hold that, sample for sample. What it costs is
    memory: a chunk in flight is a model's workspace, so the count is the
    memory bill and ``chunks_at_once`` is what decides it. An engine that
    splits ``prepare`` from ``finish`` already overlaps its own halves and is
    left at one chunk at a time, however many are asked for.
    """
    import os
    import sys
    import uuid
    from pathlib import Path

    import soundfile as sf

    # Settled before any processing. An unknown extension used to get WAV
    # data under the wrong name.
    target = Path(target)
    suffix = target.suffix.lower()
    if suffix not in _OUTPUT_FORMATS:
        raise EngineError(
            f"cannot write {suffix} files; use one of "
            f"{', '.join(s for s in _OUTPUT_FORMATS if s)}")
    fmt, subtype = _OUTPUT_FORMATS[suffix]

    name = getattr(engine, "name", "?")
    info = sf.info(str(source))
    rate = info.samplerate
    total = info.frames
    chunk = int(chunk_seconds * rate)
    overlap = int(overlap_seconds * rate)

    def mono(block: np.ndarray) -> np.ndarray:
        # Restoration is per microphone; a stereo file is averaged to one
        # channel here exactly as audio_io.read averages it.
        if block.ndim > 1:
            block = block.mean(axis=1)
        return np.asarray(block, dtype=np.float32)

    def process(fin, fout) -> None:
        if chunk <= 0 or total <= chunk:
            x = mono(fin.read(total, dtype="float32"))
            done = np.array(check_contract(x, engine.process(x, rate), name),
                            dtype=np.float32, copy=True)
            fout.write(done)
            if on_block is not None:
                on_block(0, x, done)
            return

        clamped = max(1, min(overlap, chunk // 2))
        # The same ramps as process_in_chunks, including the off-by-two that
        # makes them sum to exactly one.
        fade_in = np.linspace(0.0, 1.0, clamped + 2, dtype=np.float32)[1:-1]
        fade_out = (1.0 - fade_in).astype(np.float32)

        pending = None  # the previous chunk's faded tail, length clamped
        pos = 0
        prepare = getattr(engine, "prepare", None)

        def read(start: int) -> np.ndarray:
            fin.seek(start)
            return mono(fin.read(min(chunk, total - start), dtype="float32"))

        def restored(part: np.ndarray) -> np.ndarray:
            """Through the engine, its contract checked, and a copy of its own."""
            return np.array(check_contract(part, engine.process(part, rate), name),
                            dtype=np.float32, copy=True)

        def side_by_side(width: int) -> None:
            """The chunks of this one file through the engine together, written in order.

            Only the reading and the writing are in order: a chunk is read from its
            own place in the file, and the crossfade adds the previous chunk's faded
            tail to this one's faded head in the same order as ever, so the samples
            do not depend on which chunk was made first. What is held is ``width``
            chunks of input and output, not the file.
            """
            from concurrent.futures import ThreadPoolExecutor

            starts, start = [], 0
            while start < total:
                starts.append(start)
                start += chunk - clamped

            holding = None  # the previous chunk's faded tail, length clamped
            # Never more threads than there are chunks to give them.
            with ThreadPoolExecutor(max_workers=min(width, len(starts))) as pool:
                try:
                    waiting: deque = deque()  # (start, its input, its output to come)
                    next_to_read = 0
                    for start in starts:
                        while len(waiting) < width and next_to_read < len(starts):
                            here = starts[next_to_read]
                            part = read(here)  # the file is read here, not in the workers
                            waiting.append((here, part, pool.submit(restored, part)))
                            next_to_read += 1
                        here, part, made = waiting.popleft()
                        done = made.result()
                        stop = min(here + chunk, total)
                        if here > 0:
                            done[:clamped] *= fade_in[: len(done)]
                        if stop < total:
                            tail = min(clamped, len(done))
                            done[len(done) - tail :] *= fade_out[:tail]
                        end = len(done) if stop >= total else len(done) - clamped
                        parts = []
                        if here > 0:
                            parts.append(holding + done[:clamped])
                        parts.append(done[clamped if here > 0 else 0 : end])
                        flushed = parts[0] if len(parts) == 1 else np.concatenate(parts)
                        fout.write(flushed)
                        if on_block is not None:
                            on_block(here, part[: len(flushed)], flushed)
                        if stop >= total:
                            break
                        holding = done[len(done) - clamped :]
                except BaseException as exc:
                    pool.shutdown(wait=False, cancel_futures=True)
                    if not isinstance(exc, Exception):  # stopped, not failed
                        from . import audiocpp

                        audiocpp.stop()
                    raise

        # One chunk at a time for an engine that splits prepare from finish: it
        # already overlaps those two, and each chunk it holds is a model's
        # workspace. The rest go side by side, up to what was asked for.
        width = 1 if prepare is not None else max(1, int(parallel))
        if width > 1:
            side_by_side(width)
            return

        # The chunks after this one that are being prepared. Each one held is memory.
        ahead = max(1, getattr(engine, "ahead", 1))
        coming: deque = deque()
        at_once = getattr(engine, "at_once", 1) if prepare else 1
        finished: deque = deque()  # (chunk, result), when several are finished together
        unread = 0  # where the next chunk to read starts

        def fill(count: int) -> None:
            nonlocal unread
            while len(coming) < count and unread is not None:
                part = read(unread)
                where = (unread,) if getattr(engine, "speech", None) is not None else ()
                coming.append((part, _Ahead(prepare, part, rate, *where) if prepare else None))
                last = unread + chunk >= total
                unread = None if last else unread + chunk - clamped

        fill(ahead if prepare else 1)
        while pos < total:
            stop = min(pos + chunk, total)
            # Chunks overlap in the *input* too, so this is not a sequential
            # read: step back to pos, or every chunk after the first starts
            # where the previous one ended and the crossfade joins different
            # audio.
            if finished:
                x, made = finished.popleft()
            elif at_once > 1:
                fill(at_once)
                chunks, waiting = zip(*(coming.popleft() for _ in range(min(at_once, len(coming)))),
                                      strict=True)
                prepared = [one.result() for one in waiting]
                fill(ahead)
                finished.extend(zip(chunks, engine.finish_all(chunks, prepared, rate), strict=True))
                x, made = finished.popleft()
            else:
                x, ready = coming.popleft()
                if ready is None:
                    made = engine.process(x, rate)
                    fill(1)
                else:
                    prepared = ready.result()
                    fill(ahead)
                    made = engine.finish(x, prepared, rate)
            # Copied, for the same reason as process_in_chunks: an engine
            # may return a view of its input, and fading that in place
            # rewrites the recording.
            done = np.array(check_contract(x, made, name),
                            dtype=np.float32, copy=True)

            if pos > 0:
                done[:clamped] *= fade_in[: len(done)]
            if stop < total:
                tail = min(clamped, len(done))
                done[len(done) - tail :] *= fade_out[:tail]

            # Flush [pos, stop') - contiguous with everything flushed so
            # far: the crossfade zone first, then the body no later chunk
            # will touch.
            end = len(done) if stop >= total else len(done) - clamped
            parts = []
            if pos > 0:
                parts.append(pending + done[:clamped])
            parts.append(done[clamped if pos > 0 else 0 : end])
            flushed = parts[0] if len(parts) == 1 else np.concatenate(parts)
            fout.write(flushed)
            if on_block is not None:
                on_block(pos, x[: len(flushed)], flushed)
            if stop >= total:
                break
            pending = done[len(done) - clamped :]
            pos += chunk - clamped

    # Written beside the target and renamed on success, so a failure or
    # interrupt never leaves a truncated file under the final name and an
    # existing target survives an unsuccessful run. sf.SoundFile cannot
    # infer the format from a ".partial" suffix, so it comes from the
    # target's own extension.
    target.parent.mkdir(parents=True, exist_ok=True)
    partials: list[str] = []

    def open_partial(sub: str):
        # Not tempfile.mkstemp: that makes the file private to its owner, and
        # the rename carried 0600 onto every restored file.
        path = f"{target}.{uuid.uuid4().hex}.partial"
        partials.append(path)
        return sf.SoundFile(path, "w", samplerate=rate, channels=1,
                            subtype=sub, format=fmt)

    class Output:
        """24-bit until a sample exceeds full scale, then 32-bit float.

        PCM clips there, so a peak `declip` had just redrawn above the rail
        was cut off again on its way to disk. What is already written is
        copied across: 24-bit samples fit a float32 exactly.
        """

        def __init__(self):
            self.file = open_partial(subtype)
            self.may_clip = subtype == "PCM_24"

        def write(self, block: np.ndarray) -> None:
            if self.may_clip and len(block) and float(np.max(np.abs(block))) > 1.0:
                self.may_clip = False
                if sf.check_format(fmt, "FLOAT"):
                    self.file.close()
                    self.file = open_partial("FLOAT")
                    with sf.SoundFile(partials[0]) as written:
                        for part in written.blocks(1 << 20, dtype="float32"):
                            self.file.write(part)
                else:
                    print(f"warning: {target.name}: peaks above full scale are "
                          f"clipped, {fmt} has no float format; write .wav to "
                          "keep them", file=sys.stderr)
            self.file.write(block)

    try:
        with sf.SoundFile(str(source)) as fin:
            fout = Output()
            try:
                process(fin, fout)
            finally:
                fout.file.close()
        os.replace(partials[-1], target)
    finally:
        for path in partials:
            Path(path).unlink(missing_ok=True)
    return total, rate


def check_contract(before: np.ndarray, after: np.ndarray, name: str) -> np.ndarray:
    """Enforce rule 1 at the point of use.

    Checked here rather than trusted, because a length change is silent:
    every later number would still compute, and every one of them would be
    measuring an offset rather than a restoration.
    """
    after = np.asarray(after)
    if after.ndim != 1:
        raise EngineError(f"{name} returned {after.ndim} channels, expected 1")
    if len(after) != len(before):
        raise EngineError(
            f"{name} changed the sample count: {len(before)} in, {len(after)} out"
        )
    if not np.all(np.isfinite(after)):
        raise EngineError(f"{name} returned non-finite samples")
    return after


_side_by_side = 1


def chunks_side_by_side() -> int:
    """How many chunks are being processed at once right now, across every file.

    The batch gives the budget to files and to their chunks first (``cli.py``
    counts both before it starts). Anything inside one chunk that wants threads
    of its own divides what is left by this rather than taking the budget again.
    """
    return _side_by_side


def note_chunks_side_by_side(count: int) -> None:
    """Told by whoever started the work: how much of the budget is already in use."""
    global _side_by_side
    _side_by_side = max(1, int(count))


def chunks_at_once(engine) -> int:
    """How many chunks of one file this machine should process side by side.

    The rule the batch already uses for files, applied within one file: the CPU
    budget that leaves the desktop a core, less where the memory a chunk holds
    would not fit - ``memory.calls_at_once`` counts a model workspace per chunk,
    and it is the safe way round to be wrong about an engine that only filters.
    An engine that splits ``prepare`` from ``finish`` stays at one: it overlaps
    its own halves already, and its workspaces are the heavy ones.
    """
    if getattr(engine, "prepare", None) is not None:
        return 1

    from .. import memory

    if memory.is_small():
        return 1
    budget = cpu_thread_budget()
    calls = memory.calls_at_once()
    return max(1, min(budget, calls) if calls else budget)


def cpu_thread_budget(reserve: int = 1) -> int:
    """The number of CPU threads or workers to use.

    Maximizes CPU utilization while leaving ``reserve`` core(s) free (default 1)
    so that the system/desktop remains responsive during processing.

    Can be overridden via the ``EARSHOT_NUM_THREADS`` or ``EARSHOT_WORKERS``
    environment variable.
    """
    import os

    for env_var in ("EARSHOT_NUM_THREADS", "EARSHOT_WORKERS"):
        val = os.environ.get(env_var, "").strip()
        if val:
            try:
                num = int(val)
                if num > 0:
                    return num
            except ValueError:
                pass

    count = None
    if hasattr(os, "sched_getaffinity"):
        try:
            count = len(os.sched_getaffinity(0))
        except OSError:
            pass
    if not count and hasattr(os, "process_cpu_count"):
        count = os.process_cpu_count()
    if not count:
        count = os.cpu_count() or 1
    return max(1, count - max(0, reserve))


def onnx_options():
    """ONNX Runtime's options within the CPU budget. On its own it takes every core, and
    its threads spin while they wait: a run meant for one core took more than two."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = cpu_thread_budget()
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


def configure_torch_threads(threads: int | None = None) -> int:
    """Configure PyTorch's intra-op thread count to stay within the CPU budget."""
    t = threads or cpu_thread_budget()
    try:
        import torch
        torch.set_num_threads(t)
    except (ImportError, RuntimeError, AttributeError):
        pass
    return t


def torch_device(index: int = 0) -> str:
    """The device PyTorch engines run on: ``EARSHOT_DEVICE``, else CUDA if
    present, else the CPU.

    When multiple CUDA devices are available, ``index`` distributes workloads
    across ``cuda:0``, ``cuda:1``, etc.

    The Apple GPU is never chosen unasked. Measured with UniverSR on an
    M1 Max: 11 s per model pass on MPS against 15 s on the CPU, and the first
    MPS attempt sat waiting on the GPU for over ten minutes.
    """
    import os
    import re

    chosen = os.environ.get("EARSHOT_DEVICE", "").strip()
    if chosen:
        if not re.fullmatch(r"(cpu|mps|cuda(:\d+)?)", chosen):
            raise EngineError(
                f"EARSHOT_DEVICE must be cpu, mps, cuda or cuda:N, got {chosen!r}"
            )
        return chosen
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        device_count_fn = getattr(torch.cuda, "device_count", None)
        count = device_count_fn() if callable(device_count_fn) else 1
        return f"cuda:{index % count}" if count > 1 else "cuda"
    return "cpu"


from . import audiosr as _audiosr  # noqa: E402,F401
from . import body as _body  # noqa: E402,F401
from . import chain as _chain  # noqa: E402,F401
from . import declip as _declip  # noqa: E402,F401
from . import desaturate as _desaturate  # noqa: E402,F401
from . import deepfilternet as _deepfilternet  # noqa: E402,F401
from . import dehum as _dehum  # noqa: E402,F401
from . import gate as _gate  # noqa: E402,F401
from . import declick as _declick  # noqa: E402,F401
from . import deresonate as _deresonate  # noqa: E402,F401
from . import dpdfnet as _dpdfnet  # noqa: E402,F401
from . import fillgaps as _fillgaps  # noqa: E402,F401
from . import late as _late  # noqa: E402,F401
from . import keepvoice as _keepvoice  # noqa: E402,F401
from . import keepzero as _keepzero  # noqa: E402,F401
from . import lavasr as _lavasr  # noqa: E402,F401
from . import mossformer2 as _mossformer2  # noqa: E402,F401
from . import notch as _notch  # noqa: E402,F401
from . import novasr as _novasr  # noqa: E402,F401
from . import passthrough as _passthrough  # noqa: E402,F401  (registers itself)
from . import plosive as _plosive  # noqa: E402,F401
from . import router as _router  # noqa: E402,F401
from . import reuse as _reuse  # noqa: E402,F401
from . import route as _route  # noqa: E402,F401
from . import sidon as _sidon  # noqa: E402,F401
from . import tonematch as _tonematch  # noqa: E402,F401
from . import unipase as _unipase  # noqa: E402,F401
from . import universr as _universr  # noqa: E402,F401
from . import voicetone as _voicetone  # noqa: E402,F401
from . import vst3 as _vst3  # noqa: E402,F401
from . import wpe as _wpe  # noqa: E402,F401
