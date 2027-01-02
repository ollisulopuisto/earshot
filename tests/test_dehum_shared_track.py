"""One mains track for a whole file, instead of one per chunk.

`dehum` searches for the mains again on every chunk: eleven candidate
frequencies, a lock refinement, then the strengths. A recording's mains does not
change mid-file, so `dehum:share` finds the track once - on the file's first
piece, before any chunk is processed - and every chunk follows it, measuring its
own strengths. These tests hold what that has to mean: the track is found once,
the output does not depend on how many chunks run side by side, the result stays
close to what a fresh search would have taken out, and nothing changes unless
the flag is given.
"""

import numpy as np
import pytest
import soundfile as sf

from earshot import degrade, engines, probes

RATE = 48000
CHUNK, OVERLAP = 4.0, 0.5  # longer than comb.SHORTEST_S, or dehum has nothing to fit


def _hummed(path, seconds=18.0):
    clean = probes.default_material(RATE, seconds)
    hummed = np.asarray(degrade.by_name("hum").apply(np.asarray(clean, dtype=np.float32), RATE),
                        dtype=np.float32)
    sf.write(path, hummed, RATE, subtype="PCM_24")
    return path


def _restore(engine, source, target, parallel=1):
    engines.process_file_in_chunks(engine, source, target, chunk_seconds=CHUNK,
                                   overlap_seconds=OVERLAP, parallel=parallel)
    return sf.read(target, dtype="float32")[0]


def test_the_track_is_found_once_for_the_whole_file(tmp_path, monkeypatch):
    from earshot.engines import comb

    calls = {"n": 0}
    real = comb._starts

    def counting(sound, nominal):
        calls["n"] += 1
        yield from real(sound, nominal)

    monkeypatch.setattr(comb, "_starts", counting)
    source = _hummed(tmp_path / "in.wav")
    engine = engines.load("dehum:share").engine.settle(source)
    found = calls["n"]
    assert found >= 1, "settling the file searched for no track at all"
    _restore(engine, source, tmp_path / "out.wav")
    assert calls["n"] == found, "a chunk searched again for a track the file already had"


def test_the_output_does_not_depend_on_how_many_chunks_run_at_once(tmp_path):
    """Chunks side by side are the default; a track that depended on which one
    got there first would make the file depend on --parallel."""
    source = _hummed(tmp_path / "in.wav")
    one = engines.load("dehum:share").engine.settle(source)
    _restore(one, source, tmp_path / "one.wav", parallel=1)
    many = engines.load("dehum:share").engine.settle(source)
    _restore(many, source, tmp_path / "many.wav", parallel=3)
    assert (tmp_path / "one.wav").read_bytes() == (tmp_path / "many.wav").read_bytes()


def test_the_shared_track_takes_out_what_a_fresh_one_would(tmp_path):
    """The point of the flag: the same hum, found once. Measured, not assumed."""
    source = _hummed(tmp_path / "in.wav")
    plain = engines.load("dehum").engine
    _restore(plain, source, tmp_path / "plain.wav")
    shared_engine = engines.load("dehum:share").engine.settle(source)
    _restore(shared_engine, source, tmp_path / "shared.wav")
    fresh = sf.read(tmp_path / "plain.wav", dtype="float32")[0]
    shared = sf.read(tmp_path / "shared.wav", dtype="float32")[0]
    after = int((CHUNK - OVERLAP) * RATE)  # from where a later chunk decides
    difference = shared[after:] - fresh[after:]
    rms = float(np.sqrt(np.mean(difference**2)))
    signal = float(np.sqrt(np.mean(fresh[after:] ** 2)))
    assert rms < 0.05 * signal, f"the shared track differs by {20 * np.log10(rms / signal):.1f} dB"


def test_a_bandwidth_dehum_cannot_share():
    """It is the older engine and fits every piece on its own; saying otherwise
    in the notes would be a lie."""
    with pytest.raises(engines.EngineError, match="does not take :share"):
        engines.load("dehum:50@2:share")


def test_without_the_flag_the_engine_is_unchanged():
    assert engines.load("dehum").engine.share is False
    assert engines.load("dehum:share").engine.share is True
    assert engines.load("dehum:50:share").engine.nominal == 50.0
    assert engines.load("dehum:50:share").engine.share is True


def test_the_plain_engine_does_not_settle_at_all(tmp_path, monkeypatch):
    """The opt-in must not make the default path pay for a track it never uses."""
    from earshot.engines import comb

    source = _hummed(tmp_path / "in.wav")

    def refuse(*a, **k):
        raise AssertionError("the plain engine went looking for a track")

    monkeypatch.setattr(comb, "strongest", refuse)
    plain = engines.load("dehum").engine
    assert plain.settle(source) is plain


def test_each_file_gets_its_own_track(tmp_path):
    """A folder is restored through one engine object by several workers; a track
    kept on that object would be whichever file settled last."""
    first = _hummed(tmp_path / "one.wav", seconds=6.0)
    second = _hummed(tmp_path / "two.wav", seconds=6.0)
    engine = engines.load("dehum:share").engine
    a = engine.settle(first)
    b = engine.settle(second)
    assert a is not b and a is not engine
    assert a.track is not None and b.track is not None
    assert engine.track is None, "settling one file changed the engine the others share"


def test_speech_turns_are_refused_for_an_engine_that_does_not_listen(tmp_path, capsys):
    from earshot import cli

    source = _hummed(tmp_path / "in.wav", seconds=3.0)
    turns = tmp_path / "turns.json"
    turns.write_text('{"speech": [[0.0, 1.0]]}', encoding="utf-8")
    code = cli.main(["restore", str(source), "-o", str(tmp_path / "out.wav"),
                     "--engine", "dehum", "--speech", str(turns)])
    assert code == 2
    assert "--speech is for one recording and --engine route" in capsys.readouterr().err
