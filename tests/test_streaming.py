"""Streaming restore: the file is no longer held in memory, and the audio
must not notice.

``engines.process_file_in_chunks`` is ``process_in_chunks`` with streamed
I/O. The output has to be the same samples - an editor stacking the result
against the original hears every difference - and peak memory has to stop
scaling with the length of the file. These tests hold both halves.
"""

import pathlib
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import soundfile as sf

from earshot import engines, metrics

RATE = 48000


class Gain:
    name = "gain"

    def process(self, audio, rate):
        return np.asarray(audio, dtype=np.float32) * 0.5


class Lowpass:
    """An engine with memory; a stateless one would pass a broken scheme."""

    name = "lowpass"

    def process(self, audio, rate):
        from scipy import signal
        sos = signal.butter(4, 3000.0, "low", fs=rate, output="sos")
        return signal.sosfilt(sos, np.asarray(audio, dtype=np.float64)).astype(np.float32)


@pytest.mark.parametrize("engine", [Gain(), Lowpass()], ids=["gain", "lowpass"])
@pytest.mark.parametrize("seconds", [0.5, 2.0, 2.5, 4.25, 7.0, 9.13])
def test_streamed_output_matches_the_array_chunker(tmp_path, engine, seconds):
    """Same chunking, same fades, same single-pass path - same samples."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal(int(seconds * RATE)).astype(np.float32) * 0.1
    source = tmp_path / "in.wav"
    target = tmp_path / "out.wav"
    sf.write(source, x, RATE)

    frames, rate = engines.process_file_in_chunks(
        engine, source, target, chunk_seconds=2.0, overlap_seconds=0.25)
    assert (frames, rate) == (len(x), RATE)

    # What the stream actually processed: the file's samples, not the
    # float32 array they were written from (the file is 16-bit by default).
    x_on_disk, _ = sf.read(source, dtype="float32")
    expected = engines.process_in_chunks(engine, x_on_disk, RATE,
                                         chunk_seconds=2.0,
                                         overlap_seconds=0.25)
    got, got_rate = sf.read(target, dtype="float32")
    assert got_rate == RATE and len(got) == len(expected)
    # The file is PCM_24; the array is float32. Quantisation is the only
    # allowed difference.
    np.testing.assert_allclose(got, expected, atol=2**-22)


def test_on_block_tiles_the_whole_recording(tmp_path):
    """The callback's regions are contiguous and cover every sample, or a
    meter built on them silently drops or double-counts audio."""
    seconds = 5.37
    rng = np.random.default_rng(3)
    x = rng.standard_normal(int(seconds * RATE)).astype(np.float32) * 0.1
    source = tmp_path / "in.wav"
    sf.write(source, x, RATE)

    seen = []
    engines.process_file_in_chunks(
        Gain(), source, tmp_path / "out.wav",
        chunk_seconds=2.0, overlap_seconds=0.25,
        on_block=lambda start, a, b: seen.append((start, len(a), len(b))))

    assert seen[0][0] == 0
    for (start, na, nb), (next_start, _, _) in zip(seen, seen[1:]):
        assert na == nb and start + na == next_start
    assert seen[-1][0] + seen[-1][1] == len(x)


def test_dynamics_meter_equals_dynamics_over_the_whole():
    rng = np.random.default_rng(11)
    x = (rng.standard_normal(int(9.7 * RATE)) * 0.05).astype(np.float32)
    x[: RATE] *= 40.0  # give the loudest and quietest fifths something to sort
    wanted = metrics.dynamics(x, RATE)

    meter = metrics.DynamicsMeter(RATE)
    pos = 0
    for size in (12345, 1, 400_000, 77_777, 19_200, 999):
        meter.add(x[pos : pos + size])
        pos += size
    meter.add(x[pos:])
    got = meter.result()

    assert got.speech == pytest.approx(wanted.speech, abs=1e-6, rel=0)
    assert got.floor == pytest.approx(wanted.floor, abs=1e-6, rel=0)


def test_dynamics_meter_shorter_than_one_frame():
    """dynamics() scores a short signal as a single short frame; so does
    the meter."""
    x = np.full(1000, 0.25, dtype=np.float32)
    meter = metrics.DynamicsMeter(RATE)
    meter.add(x[:400])
    meter.add(x[400:])
    wanted = metrics.dynamics(x, RATE)
    got = meter.result()
    assert got.speech == pytest.approx(wanted.speech, abs=1e-9)
    assert got.floor == pytest.approx(wanted.floor, abs=1e-9)


def test_peak_memory_stops_following_the_file(tmp_path):
    """The point of the change. A four minute file is 74 MB as float32;
    the array path holds it twice plus the chunker's copy, the streamed
    path holds a chunk. Measured in fresh processes because ru_maxrss
    only grows."""
    seconds = 240.0
    source = tmp_path / "long.wav"
    with sf.SoundFile(str(source), "w", samplerate=RATE, channels=1,
                      subtype="PCM_16") as f:
        rng = np.random.default_rng(5)
        for _ in range(24):
            f.write((rng.standard_normal(10 * RATE) * 0.05).astype(np.float32))

    if not pathlib.Path("/proc/self/status").exists():
        pytest.skip("peak-memory accounting needs /proc (Linux)")

    script = """
import sys
import numpy as np
import soundfile as sf
from earshot import engines

class Gain:
    name = "gain"
    def process(self, audio, rate):
        return np.asarray(audio, dtype=np.float32) * 0.5

def vmpeak_kb():
    for line in open("/proc/self/status"):
        if line.startswith("VmPeak"):
            return int(line.split()[1])
    raise RuntimeError("no VmPeak")

mode, source, target = sys.argv[1], sys.argv[2], sys.argv[3]
if mode == "base":
    pass  # interpreter and imports only: the yardstick for the other two
elif mode == "array":
    x, rate = sf.read(source, dtype="float32")
    y = engines.process_in_chunks(Gain(), x, rate, chunk_seconds=20.0,
                                  overlap_seconds=1.0)
    sf.write(target, y, rate, subtype="PCM_24")
else:
    engines.process_file_in_chunks(Gain(), source, target,
                                   chunk_seconds=20.0, overlap_seconds=1.0)
print(vmpeak_kb())
"""
    # A minimal environment, so what the parent test runner happened to
    # import or set cannot leak into either measurement.
    import os
    env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", ""),
           "EARSHOT_NO_DOWNLOAD": "1"}
    peaks = {}
    for mode in ("base", "array", "stream"):
        out = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script), mode,
             str(source), str(tmp_path / f"{mode}.wav")],
            capture_output=True, text=True, check=True, env=env)
        peaks[mode] = int(out.stdout.strip())
    # VmPeak, not RSS: virtual mappings are per-process, while this
    # development sandbox's RSS accounting charges the child for its
    # parent's pages and makes RSS comparisons meaningless. The delta over
    # the imports-only baseline is what each approach actually allocates.
    file_kb = seconds * RATE * 4 / 1024  # the file as one float32 array
    # Sanity: the measurement can tell - the array path holds the file at
    # least twice over.
    assert peaks["array"] - peaks["base"] > 1.5 * file_kb, peaks
    # The point: streaming adds a few chunks on top of the interpreter,
    # not the episode. A whole-file regression would add at least two
    # full files and fail this by a wide margin.
    assert peaks["stream"] - peaks["base"] < 0.75 * file_kb, peaks


class FailsOnSecondCall:
    """The engine that dies halfway through a real file: the first chunk is
    fine, the damage is already written, and then this."""

    name = "fragile"

    def __init__(self, exc=RuntimeError("model exploded")):
        self.calls = 0
        self.exc = exc

    def process(self, audio, rate):
        self.calls += 1
        if self.calls == 2:
            raise self.exc
        return np.asarray(audio, dtype=np.float32)


def _four_second_source(tmp_path):
    x = np.random.default_rng(9).standard_normal(4 * RATE).astype(np.float32) * 0.1
    source = tmp_path / "in.wav"
    sf.write(source, x, RATE)
    return source


def test_a_late_failure_leaves_no_truncated_target(tmp_path):
    """Two chunks in of four, the engine dies: nothing under the final
    name, and no partial file left behind either."""
    source = _four_second_source(tmp_path)
    target = tmp_path / "out.wav"
    with pytest.raises(RuntimeError, match="model exploded"):
        engines.process_file_in_chunks(
            FailsOnSecondCall(), source, target,
            chunk_seconds=1.0, overlap_seconds=0.1)
    assert not target.exists()
    assert not list(tmp_path.glob("*.partial"))


def test_a_late_failure_preserves_the_existing_target(tmp_path):
    """The array path only wrote after the engine succeeded, so a rerun
    over yesterday's result could not destroy it. Streaming keeps that."""
    source = _four_second_source(tmp_path)
    target = tmp_path / "out.wav"
    sf.write(target, np.full(RATE, 0.5, dtype=np.float32), RATE)
    before = target.read_bytes()
    with pytest.raises(RuntimeError, match="model exploded"):
        engines.process_file_in_chunks(
            FailsOnSecondCall(), source, target,
            chunk_seconds=1.0, overlap_seconds=0.1)
    assert target.read_bytes() == before


def test_an_interrupt_cleans_up_and_preserves_the_target(tmp_path):
    """Ctrl-C is not an Exception; the guard is finally, not except."""
    source = _four_second_source(tmp_path)
    target = tmp_path / "out.wav"
    sf.write(target, np.full(RATE, 0.5, dtype=np.float32), RATE)
    before = target.read_bytes()
    with pytest.raises(KeyboardInterrupt):
        engines.process_file_in_chunks(
            FailsOnSecondCall(exc=KeyboardInterrupt()), source, target,
            chunk_seconds=1.0, overlap_seconds=0.1)
    assert target.read_bytes() == before
    assert not list(tmp_path.glob("*.partial"))


def test_the_target_parent_directory_is_created(tmp_path):
    """audio_io.write made the parents; the streaming path must too."""
    source = _four_second_source(tmp_path)
    target = tmp_path / "new" / "nested" / "out.wav"
    engines.process_file_in_chunks(Gain(), source, target,
                                   chunk_seconds=2.0, overlap_seconds=0.25)
    assert sf.info(str(target)).frames == 4 * RATE


class _OldDynamicsMeter(metrics.DynamicsMeter):
    """The pre-change ``add``: join carry and block, then frame the join.

    Kept here so the optimized meter can be checked against the exact
    sequence of frame values the old one produced, dtypes included.
    """

    def add(self, x: np.ndarray) -> None:
        x = np.concatenate([self._carry, np.asarray(x).reshape(-1)])
        whole = len(x) // self._frame * self._frame
        for i in range(0, whole, self._frame):
            self._levels.append(metrics.rms_db(x[i : i + self._frame]))
        self._carry = x[whole:]


def test_dynamics_meter_random_blockings_match_whole():
    """Any way of chopping the signal into blocks scores the same frames."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x = (rng.standard_normal(int(11.3 * RATE)) * 0.05).astype(np.float32)
        x[: RATE // 2] *= 30.0
        wanted = metrics.dynamics(x, RATE)

        meter = metrics.DynamicsMeter(RATE)
        pos = 0
        while pos < len(x):
            size = int(rng.choice([1, 7, 12345, 19_200, 77_777, 400_000]))
            meter.add(x[pos : pos + size])
            pos += size
        got = meter.result()

        assert got.speech == pytest.approx(wanted.speech, abs=1e-6, rel=0)
        assert got.floor == pytest.approx(wanted.floor, abs=1e-6, rel=0)


def test_dynamics_meter_mixed_dtypes_match_old_frame_values():
    """dtype promotion on the boundary frame must follow the old rule:
    a float64 block arriving behind a float32 carry promotes that frame."""
    rng = np.random.default_rng(5)
    blocks = []
    for i in range(14):
        dtype = np.float32 if i % 3 else np.float64
        blocks.append(rng.standard_normal(int(rng.integers(1, 60_000))).astype(dtype))

    new, old = metrics.DynamicsMeter(RATE), _OldDynamicsMeter(RATE)
    for block in blocks:
        new.add(block)
        old.add(block)

    assert new._levels == old._levels
    assert np.array_equal(new._carry, old._carry)
    assert new.result() == old.result()


def test_dynamics_meter_does_not_retain_the_block():
    """The point of the change: after add(), nothing may alias the caller's
    block, and later writes to it must not move the meter."""
    rng = np.random.default_rng(7)
    block = rng.standard_normal(RATE).astype(np.float32)  # 2.5 frames
    meter = metrics.DynamicsMeter(RATE)
    meter.add(block)
    assert not np.shares_memory(meter._carry, block)

    block[:] = 100.0  # a streaming caller is allowed to reuse its buffer
    meter.add(np.zeros(1000, dtype=np.float32))
    # Rebuild the expected meter from the values as they were at add time.
    fresh = np.random.default_rng(7).standard_normal(RATE).astype(np.float32)
    wanted = _OldDynamicsMeter(RATE)
    wanted.add(fresh)
    wanted.add(np.zeros(1000, dtype=np.float32))
    # Keep the ownership check exact; only compare the float32 readings
    # within the rounding tolerance shared by NumPy 1.x and 2.x.
    got, reference = meter.result(), wanted.result()
    assert got.speech == pytest.approx(reference.speech, abs=1e-6, rel=0)
    assert got.floor == pytest.approx(reference.floor, abs=1e-6, rel=0)


def _tone(seconds=3.0, peak=0.5):
    t = np.arange(int(seconds * RATE)) / RATE
    return (peak * np.sin(2 * np.pi * 200 * t)).astype(np.float32)


class Late:
    """Exceeds full scale only from the second chunk on."""

    name = "late"

    def __init__(self):
        self.calls = 0

    def process(self, audio, rate):
        self.calls += 1
        return np.asarray(audio, dtype=np.float32) * (1.0 if self.calls == 1 else 3.0)


def test_peaks_above_full_scale_survive_the_file(tmp_path):
    """24-bit PCM clips at 1.0, so everything declip redrew above the rail
    was cut off again on write and the restored file was as clipped as the
    original."""
    source, target = tmp_path / "in.wav", tmp_path / "out.wav"
    clipped = np.clip(_tone(peak=1.4), -1, 1)
    sf.write(source, clipped, RATE, subtype="FLOAT")
    engine = engines.load("declip").engine
    engines.process_file_in_chunks(engine, source, target)
    got, _ = sf.read(target, dtype="float32")
    assert np.array_equal(got, engine.process(clipped, RATE))
    assert np.abs(got).max() > 1.2


def test_overshoot_midway_keeps_what_was_already_written(tmp_path):
    source, target = tmp_path / "in.wav", tmp_path / "out.wav"
    sf.write(source, _tone(), RATE, subtype="PCM_24")
    x, _ = sf.read(source, dtype="float32")
    engines.process_file_in_chunks(Late(), source, target,
                                   chunk_seconds=1.0, overlap_seconds=0.1)
    want = engines.process_in_chunks(Late(), x, RATE, 1.0, 0.1)
    got, _ = sf.read(target, dtype="float32")
    assert np.abs(want).max() > 1.4
    assert np.allclose(got, want, atol=2.0**-23)
    assert sf.info(target).subtype == "FLOAT"
    assert not list(tmp_path.glob("*.partial"))


def test_ordinary_output_stays_24_bit_and_keeps_normal_permissions(tmp_path):
    source, target = tmp_path / "in.wav", tmp_path / "out.wav"
    sf.write(source, _tone(), RATE)
    engines.process_file_in_chunks(Gain(), source, target)
    assert sf.info(target).subtype == "PCM_24"
    # The input was created the ordinary way; the output must be as readable.
    assert target.stat().st_mode == source.stat().st_mode


@pytest.mark.parametrize("suffix,fmt", [
    (".wav", "WAV"), (".flac", "FLAC"), (".aif", "AIFF"),
    (".w64", "W64"), (".caf", "CAF"), (".ogg", "OGG")])
def test_the_extension_says_what_is_in_the_file(tmp_path, suffix, fmt):
    source, target = tmp_path / "in.wav", tmp_path / f"out{suffix}"
    sf.write(source, _tone(), RATE)
    engines.process_file_in_chunks(Gain(), source, target)
    assert sf.info(target).format == fmt


def test_an_unknown_extension_is_refused_not_mislabelled(tmp_path):
    source, target = tmp_path / "in.wav", tmp_path / "out.mp3"
    sf.write(source, _tone(), RATE)
    with pytest.raises(engines.EngineError, match="mp3"):
        engines.process_file_in_chunks(Gain(), source, target)
    assert not target.exists()


class TwoHands(Lowpass):
    """An engine whose first half needs only the CPU, and can run a chunk ahead."""

    def __init__(self, wait=False, fail_at=None):
        import threading

        self.log, self.wait, self.fail_at = [], wait, fail_at
        self.next = threading.Event()

    def prepare(self, audio, rate):
        n = sum(kind == "prepared" for kind, _ in self.log)
        if n == self.fail_at:
            raise engines.EngineError("cannot prepare")
        self.log.append(("prepared", n))
        if n:
            self.next.set()
        return np.asarray(audio, dtype=np.float32) * 0.5

    def finish(self, audio, prepared, rate):
        n = sum(kind == "finished" for kind, _ in self.log)
        if self.wait and n == 0:
            assert self.next.wait(10), "the second chunk was not prepared meanwhile"
        out = super().process(prepared, rate)
        self.log.append(("finished", n))
        return out

    def process(self, audio, rate):
        return self.finish(audio, self.prepare(audio, rate), rate)


def _noise(tmp_path, seconds=7.0):
    x = np.random.default_rng(5).standard_normal(int(seconds * RATE)).astype(np.float32) * 0.1
    sf.write(tmp_path / "in.wav", x, RATE)
    return tmp_path / "in.wav"


def test_the_next_chunk_is_prepared_while_one_is_finished(tmp_path):
    """Hum removal took more CPU per minute of a call than all else, with the GPU idle."""
    engine, source = TwoHands(wait=True), _noise(tmp_path)
    engines.process_file_in_chunks(engine, source, tmp_path / "ahead.wav",
                                   chunk_seconds=2.0, overlap_seconds=0.25)

    class Plain(TwoHands):
        prepare = None

        def process(self, audio, rate):
            return Lowpass.process(self, np.asarray(audio, np.float32) * 0.5, rate)

    engines.process_file_in_chunks(Plain(), source, tmp_path / "plain.wav",
                                   chunk_seconds=2.0, overlap_seconds=0.25)
    assert (tmp_path / "ahead.wav").read_bytes() == (tmp_path / "plain.wav").read_bytes()
    # In order, and never more than one chunk ahead: each one held is memory.
    for kind in ("prepared", "finished"):
        assert [n for k, n in engine.log if k == kind] == [0, 1, 2, 3]
    for i, (kind, n) in enumerate(engine.log):
        if kind == "prepared":
            assert n <= sum(k == "finished" for k, _ in engine.log[:i]) + 1


@pytest.mark.parametrize("ahead", [2, 3, 9])
def test_an_engine_may_ask_for_more_chunks_ahead(tmp_path, ahead):
    """Where only the CPU has work, a file is as quick as the minutes done side by side."""
    import threading

    class Many(TwoHands):
        def __init__(self):
            super().__init__()
            self.ahead, self.together = ahead, threading.Barrier(2)

        def prepare(self, audio, rate):
            self.log.append(("prepared", 0))
            if len(self.log) in (1, 2):
                self.together.wait(10)  # breaks unless two are at it at once
            return np.asarray(audio, dtype=np.float32) * 0.5

    one, source = TwoHands(), _noise(tmp_path)
    for engine, name in ((Many(), "many.wav"), (one, "one.wav")):
        engines.process_file_in_chunks(engine, source, tmp_path / name,
                                       chunk_seconds=2.0, overlap_seconds=0.25)
    assert (tmp_path / "many.wav").read_bytes() == (tmp_path / "one.wav").read_bytes()


def test_a_chunk_that_cannot_be_prepared_fails_the_file(tmp_path):
    with pytest.raises(engines.EngineError, match="cannot prepare"):
        engines.process_file_in_chunks(TwoHands(fail_at=2), _noise(tmp_path), tmp_path / "o.wav",
                                       chunk_seconds=2.0, overlap_seconds=0.25)
    assert [p.name for p in tmp_path.iterdir()] == ["in.wav"]


@pytest.mark.parametrize("at_once", [1, 2, 3, 9])
def test_several_chunks_may_be_finished_in_one_go(tmp_path, at_once):
    """Each start of audio.cpp loads its model again."""
    class Several(TwoHands):
        def __init__(self):
            super().__init__()
            self.at_once, self.ahead, self.went = at_once, at_once, []

        def finish_all(self, chunks, prepared, rate):
            self.went.append(len(chunks))
            return [self.finish(x, p, rate) for x, p in zip(chunks, prepared, strict=True)]

    several, one, source = Several(), TwoHands(), _noise(tmp_path)
    for engine, name in ((several, "several.wav"), (one, "one.wav")):
        engines.process_file_in_chunks(engine, source, tmp_path / name,
                                       chunk_seconds=2.0, overlap_seconds=0.25)
    assert (tmp_path / "several.wav").read_bytes() == (tmp_path / "one.wav").read_bytes()
    assert several.went == {1: [], 2: [2, 2], 3: [3, 1], 9: [4]}[at_once]
