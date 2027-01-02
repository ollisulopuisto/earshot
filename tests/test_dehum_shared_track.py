"""One mains track for a whole file, instead of one per chunk.

`dehum` runs on one chunk at a time and finds the mains from scratch on each:
eleven candidate frequencies, then a lock refinement, then the strengths. A
recording's mains does not change mid-file, so with `dehum:share` the track
found on the first chunk that hears hum is used for the rest of the file. These
tests hold what that must mean: the first chunk is unchanged, the later chunks
stop searching, and the audio stays close to what a fresh search would have
taken out.
"""

import numpy as np
import pytest

from earshot import degrade, engines, probes

RATE = 48000
SECONDS = 2.5  # two chunks of a second and a half, overlapping by a quarter


def _hummed(seconds=SECONDS):
    clean = probes.default_material(RATE, seconds)
    return np.asarray(degrade.by_name("hum").apply(np.asarray(clean, dtype=np.float32), RATE),
                      dtype=np.float32)


def _run(spec, audio):
    engine = engines.load(spec).engine
    out = np.empty_like(audio)
    chunk = int(1.5 * RATE)
    step = chunk - int(0.25 * RATE)
    for start in range(0, len(audio), step):
        piece = audio[start:start + chunk]
        if len(piece) < RATE:
            break
        out[start:start + len(piece)] = engine.process(piece, RATE)
    return out


def test_the_first_chunk_is_the_same_with_and_without_sharing():
    audio = _hummed()
    fresh, shared = _run("dehum", audio), _run("dehum:share", audio)
    first = int(1.5 * RATE)
    np.testing.assert_array_equal(fresh[:first], shared[:first])


def test_the_later_chunks_do_not_search_again(monkeypatch):
    from earshot.engines import comb

    calls = {"n": 0}
    real = comb._starts

    def counting(sound, nominal):
        calls["n"] += 1
        yield from real(sound, nominal)

    monkeypatch.setattr(comb, "_starts", counting)
    _run("dehum", _hummed())
    alone = calls["n"]
    calls["n"] = 0
    _run("dehum:share", _hummed())
    together = calls["n"]
    assert together < alone, f"the shared track searched {together} times, the plain one {alone}"


def test_the_shared_track_takes_out_what_a_fresh_one_would():
    """The point of the flag: the same hum, found once. Measured, not assumed."""
    audio = _hummed()
    fresh, shared = _run("dehum", audio), _run("dehum:share", audio)
    after = int(1.5 * RATE)  # where the second chunk starts
    difference = shared[after:] - fresh[after:]
    rms = float(np.sqrt(np.mean(difference**2)))
    signal = float(np.sqrt(np.mean(audio[after:] ** 2)))
    assert rms < 0.05 * signal, f"the shared track differs by {20 * np.log10(rms / signal):.1f} dB"


def test_without_the_flag_the_engine_is_unchanged():
    assert engines.load("dehum").engine.share is False
    assert engines.load("dehum:share").engine.share is True
    assert engines.load("dehum:50:share").engine.share is True
    assert engines.load("dehum:50:share").engine.nominal == 50.0
