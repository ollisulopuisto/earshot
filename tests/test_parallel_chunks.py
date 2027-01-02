"""Chunks of one file, processed side by side.

A restore of an hour-long call is one engine call at a time: the chunks are
independent - they overlap and are crossfaded - but they were fed through the
engine one after another, so seven cores sat idle. These tests hold the two
things that make doing them together safe: the samples must not change, and
the memory must not follow the length of the file.
"""

import threading
import time

import numpy as np
import pytest
import soundfile as sf

from earshot import cli, engines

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


class Counting:
    """How many chunks this engine is inside at once, and at most."""

    name = "counting"

    def __init__(self, sleep=0.02, fail_at=None):
        self.sleep = sleep
        self.fail_at = fail_at
        self.calls = 0
        self.inside = 0
        self.most = 0
        self.lock = threading.Lock()

    def process(self, audio, rate):
        with self.lock:
            self.calls += 1
            mine = self.calls - 1
            self.inside += 1
            self.most = max(self.most, self.inside)
        try:
            time.sleep(self.sleep)
            if self.fail_at is not None and mine == self.fail_at:
                raise engines.EngineError("cannot process this chunk")
            return np.asarray(audio, dtype=np.float32) * 0.5
        finally:
            with self.lock:
                self.inside -= 1


class TwoHands:
    """An engine that splits its work in two, as the models with a GPU do."""

    name = "twohands"

    def __init__(self):
        self.log = []

    def prepare(self, audio, rate):
        self.log.append("prepared")
        return np.asarray(audio, dtype=np.float32) * 0.5

    def finish(self, audio, prepared, rate):
        self.log.append("finished")
        return Lowpass().process(prepared, rate)

    def process(self, audio, rate):
        return self.finish(audio, self.prepare(audio, rate), rate)


def _noise(tmp_path, seconds=7.0):
    x = np.random.default_rng(5).standard_normal(int(seconds * RATE)).astype(np.float32) * 0.1
    sf.write(tmp_path / "in.wav", x, RATE)
    return tmp_path / "in.wav"


@pytest.mark.parametrize("engine", [Gain(), Lowpass()], ids=["gain", "lowpass"])
@pytest.mark.parametrize("seconds", [2.5, 5.37, 9.13])
def test_chunks_run_side_by_side_and_write_the_same_file(tmp_path, engine, seconds):
    """An editor stacking the result against the original hears every difference."""
    x = np.random.default_rng(11).standard_normal(int(seconds * RATE)).astype(np.float32) * 0.1
    source = tmp_path / "in.wav"
    sf.write(source, x, RATE)

    engines.process_file_in_chunks(engine, source, tmp_path / "one.wav",
                                   chunk_seconds=2.0, overlap_seconds=0.25, parallel=1)
    engines.process_file_in_chunks(engine, source, tmp_path / "three.wav",
                                   chunk_seconds=2.0, overlap_seconds=0.25, parallel=3)
    assert (tmp_path / "one.wav").read_bytes() == (tmp_path / "three.wav").read_bytes()

    # And the same samples the array chunker makes, which is the reference the
    # streaming path is held to.
    on_disk, _ = sf.read(source, dtype="float32")
    expected = engines.process_in_chunks(engine, on_disk, RATE,
                                         chunk_seconds=2.0, overlap_seconds=0.25)
    got, _ = sf.read(tmp_path / "three.wav", dtype="float32")
    np.testing.assert_allclose(got, expected, atol=2**-22)


def test_no_more_chunks_run_at_once_than_were_asked_for(tmp_path):
    """Each chunk in flight is a model workspace: the count is the memory bill."""
    source = _noise(tmp_path)
    alone, together = Counting(), Counting()
    engines.process_file_in_chunks(alone, source, tmp_path / "alone.wav",
                                   chunk_seconds=1.0, overlap_seconds=0.2, parallel=1)
    engines.process_file_in_chunks(together, source, tmp_path / "together.wav",
                                   chunk_seconds=1.0, overlap_seconds=0.2, parallel=3)
    assert alone.most == 1
    assert 2 <= together.most <= 3
    assert (tmp_path / "alone.wav").read_bytes() == (tmp_path / "together.wav").read_bytes()


def test_an_engine_that_pipelines_keeps_one_chunk_at_a_time(tmp_path):
    """A model engine already overlaps its own halves, and its workspace is the
    heavy one: asking for chunks side by side must not multiply it."""
    source = _noise(tmp_path)
    serial, asked = TwoHands(), TwoHands()
    engines.process_file_in_chunks(serial, source, tmp_path / "serial.wav",
                                   chunk_seconds=2.0, overlap_seconds=0.25, parallel=1)
    engines.process_file_in_chunks(asked, source, tmp_path / "asked.wav",
                                   chunk_seconds=2.0, overlap_seconds=0.25, parallel=4)
    assert (tmp_path / "serial.wav").read_bytes() == (tmp_path / "asked.wav").read_bytes()
    assert asked.log.count("prepared") == serial.log.count("prepared")
    # Never more than one chunk prepared before the one before it is finished.
    for i, kind in enumerate(asked.log):
        if kind == "prepared":
            assert asked.log[:i].count("prepared") <= asked.log[:i].count("finished") + 1


def test_the_blocks_still_tile_the_recording_in_order(tmp_path):
    """A meter built on the callback would drop or double-count audio otherwise."""
    source = _noise(tmp_path, seconds=5.37)
    seen = []
    engines.process_file_in_chunks(
        Gain(), source, tmp_path / "out.wav", chunk_seconds=1.0, overlap_seconds=0.2,
        parallel=3, on_block=lambda start, before, after: seen.append((start, len(after))))
    starts = [start for start, _ in seen]
    assert starts == sorted(starts)
    assert starts[0] == 0
    assert sum(length for _, length in seen) == int(5.37 * RATE)


def test_a_chunk_that_fails_beside_others_leaves_no_target(tmp_path):
    with pytest.raises(engines.EngineError, match="cannot process this chunk"):
        engines.process_file_in_chunks(Counting(sleep=0.001, fail_at=2), _noise(tmp_path),
                                       tmp_path / "out.wav", chunk_seconds=1.0,
                                       overlap_seconds=0.2, parallel=3)
    assert [p.name for p in tmp_path.iterdir()] == ["in.wav"]


def test_a_pipelined_engine_is_left_at_one_chunk_by_the_default():
    """The default is what runs when nobody asks: it must not multiply a model."""
    assert engines.chunks_at_once(TwoHands()) == 1
    assert engines.chunks_at_once(Gain()) >= 1


def test_files_and_their_chunks_share_one_limit(tmp_path, monkeypatch):
    """Six files at once with four chunks each were 24 in flight on a machine for 9."""
    monkeypatch.setattr(engines, "cpu_thread_budget", lambda reserve=1: 4)
    monkeypatch.setattr(engines, "chunks_at_once", lambda engine: 4)
    engine = Counting()
    monkeypatch.setattr(engines, "load", lambda spec: engines.Loaded(engine, load_seconds=0.0))
    folder = tmp_path / "in"
    folder.mkdir()
    for name in "abcd":
        sf.write(folder / f"{name}.wav", np.full(5 * RATE, 0.1, dtype=np.float32), RATE)
    options = ["--engine", "passthrough", "--chunk", "1", "--overlap", "0.2"]
    assert cli.main(["restore", str(folder), "-o", str(tmp_path / "out"), *options]) == 0
    assert 2 <= engine.most <= 4
    engine.most = 0
    assert cli.main(["restore", str(folder / "a.wav"), "-o", str(tmp_path / "a.wav"),
                     *options]) == 0
    assert engine.most > 1, "one file alone may use them all"


def test_stopping_does_not_start_the_chunks_that_wait(tmp_path, monkeypatch):
    """A stopped hour would otherwise go on for as many chunks as were read ahead."""
    stopped = []
    monkeypatch.setattr("earshot.engines.audiocpp.stop", lambda: stopped.append(True))
    engine = Counting(sleep=0.1)

    def stop(*_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        engines.process_file_in_chunks(engine, _noise(tmp_path, 20.0), tmp_path / "out.wav",
                                       chunk_seconds=1.0, overlap_seconds=0.2, parallel=3,
                                       on_block=stop)
    assert engine.calls <= 4
    assert stopped, "a model's own program is stopped, not waited for"
