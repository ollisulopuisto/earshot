"""The coarse start search reads its candidate mains frequencies side by side.

`_starts` reads the piece once per candidate frequency - eleven of them - before
the lock refines anything, and that is the largest single piece of `dehum`'s
work on a recording whose hum has to be found. The candidates are independent
reads of the same sound, so they can be read at once; what must not change is
which track the search then chooses.
"""

import threading

import numpy as np
import pytest
from scipy import signal

from earshot import degrade, probes
from earshot.engines import comb

RATE = 48000


def _hummed(seconds=4.0):
    clean = probes.default_material(RATE, seconds)
    return np.asarray(degrade.by_name("hum").apply(np.asarray(clean, dtype=np.float32), RATE))


def _pair(audio):
    return comb._pair(signal.sosfiltfilt(comb._highpass(RATE), audio - audio.mean()), RATE)


def test_the_candidates_are_read_at_the_same_time(monkeypatch):
    """One read after another is what made this the largest piece of the work."""
    monkeypatch.setattr(comb, "cpu_thread_budget", lambda *a, **k: 4)
    monkeypatch.setattr(comb, "chunks_side_by_side", lambda: 1)
    seen = set()
    real = comb._frames

    def watching(sound, phase, count, at=None):
        seen.add(threading.current_thread().ident)
        return real(sound, phase, count, at)

    monkeypatch.setattr(comb, "_frames", watching)
    list(comb._starts(_pair(_hummed()).slow, 50.0))
    assert len(seen) > 1, "the candidate frequencies were read one after another"


def test_the_track_is_the_same_however_many_run_at_once(monkeypatch):
    """The search must choose the same mains track: a different one is a different file."""
    pair = _pair(_hummed())

    monkeypatch.setattr(comb, "cpu_thread_budget", lambda *a, **k: 1)
    monkeypatch.setattr(comb, "chunks_side_by_side", lambda: 1)
    alone = comb.fit(pair, 50.0)

    monkeypatch.setattr(comb, "cpu_thread_budget", lambda *a, **k: 4)
    together = comb.fit(pair, 50.0)

    np.testing.assert_array_equal(alone[0], together[0])
    np.testing.assert_array_equal(alone[1], together[1])


@pytest.mark.parametrize("chunks", [1, 4])
def test_the_warps_leave_room_for_the_chunks_running_beside_them(monkeypatch, chunks):
    """A file's chunks already use the budget; a warp pool on top of them must not."""
    monkeypatch.setattr(comb, "cpu_thread_budget", lambda *a, **k: 8)
    monkeypatch.setattr(comb, "chunks_side_by_side", lambda: chunks)
    assert comb.warp_workers(11) == {1: 8, 4: 2}[chunks]


def test_a_warp_that_fails_fails_the_fit(monkeypatch):
    monkeypatch.setattr(comb, "cpu_thread_budget", lambda *a, **k: 4)
    monkeypatch.setattr(comb, "chunks_side_by_side", lambda: 1)
    real = comb._frames
    calls = {"n": 0}

    def failing(sound, phase, count, at=None):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("cannot read")
        return real(sound, phase, count, at)

    monkeypatch.setattr(comb, "_frames", failing)
    with pytest.raises(RuntimeError, match="cannot read"):
        list(comb._starts(_pair(_hummed()).slow, 50.0))

def test_the_gpu_reads_no_more_than_two_at_a_time(monkeypatch):
    """Where the frames come from the GPU, two at once is what the two nominal
    fits already did; more than that is untested on the hardware that has it."""
    monkeypatch.setattr(comb, "cpu_thread_budget", lambda *a, **k: 8)
    monkeypatch.setattr(comb, "chunks_side_by_side", lambda: 1)
    monkeypatch.setattr(comb.mlx_gpu, "wanted", lambda: True)
    assert comb.warp_workers(11) == 2
