"""``restore --speech``: a host that has every microphone says when this one's owner speaks."""

import json

import numpy as np
import pytest
import soundfile as sf

from earshot import cli, engines, speech
from earshot.engines import route as route_engine

RATE = 16000


def _write(path, spans):
    path.write_text(json.dumps({"speech": spans}))
    return path


def test_the_times_are_read_sorted_and_joined_over_short_pauses(tmp_path):
    given = _write(tmp_path / "s.json", [[20, 22.5], [0.2, 1], [3, 4]])
    assert speech.read(given) == [(0.0, 4.5), (19.5, 23.0)]
    assert speech.read(_write(tmp_path / "e.json", [])) == []


@pytest.mark.parametrize("bad", ['{"speech": [[2, 1]]}', '{"speech": [[0, NaN]]}', "[[0, 1]]",
                                 '{"speech": [[0, "1"]]}', '{"speech": [[-1, 1]]}', "nonsense"])
def test_times_that_make_no_sense_are_refused(tmp_path, bad):
    (tmp_path / "s.json").write_text(bad)
    with pytest.raises(ValueError, match="speech"):
        speech.read(tmp_path / "s.json")


def _track(seconds=150):
    """Noise all along; the owner at 10-20 and 100-110 s, bleed 15 dB under at 40-60, and a
    reply that nobody told of at 80 s."""
    rng = np.random.default_rng(0)
    x = 0.002 * rng.standard_normal(seconds * RATE)
    for a, b, size in ((10, 20, 0.1), (100, 110, 0.1), (40, 60, 0.018), (80, 80.4, 0.08)):
        a, b = int(a * RATE), int(b * RATE)
        x[a:b] += size * rng.standard_normal(b - a)
    return x.astype(np.float32)


def _settled(monkeypatch, sent):
    """A route whose model takes 6 dB off the background, and notes how much it was given."""
    routed = engines.load("route").engine

    def run_all(self, spec, pieces, rate):
        sent.extend(len(x) / rate for x in pieces)
        return [x * np.repeat(np.where(speech.levels(x, rate) < -45, 0.5, 1.0),
                              rate // 20)[: len(x)].astype(np.float32) for x in pieces]

    monkeypatch.setattr(route_engine.RouteEngine, "run_all", run_all)
    monkeypatch.setattr(route_engine.RouteEngine, "repairs", lambda *a: ([], []))
    return lambda spans, loud: route_engine.SettledRoute(
        routed, "model", "", 1.0, speech=spans, loud_db=loud)


def test_the_model_gets_the_owners_turns_and_what_is_as_loud(tmp_path, monkeypatch):
    x, sent = _track(), []
    sf.write(tmp_path / "x.wav", x, RATE, subtype="FLOAT")
    settled = _settled(monkeypatch, sent)([(9.5, 20.5), (99.5, 110.5)], -30.0)
    engines.process_file_in_chunks(settled, tmp_path / "x.wav", tmp_path / "y.wav",
                                   chunk_seconds=60.0, overlap_seconds=0.5)
    y, _ = sf.read(tmp_path / "y.wav", dtype="float32")
    assert len(y) == len(x)
    assert 22 < sum(sent) < 26, "the two turns and the reply, not 150 s"
    for a, b in ((10, 20), (100, 110), (80, 80.4)):
        part = slice(int(a * RATE), int(b * RATE))
        np.testing.assert_allclose(y[part], x[part], atol=1e-6)
    # The rest is the recording, down by what the model took off the background.
    for a, b in ((0, 9), (22, 58), (85, 98), (112, 150)):
        part = slice(a * RATE, b * RATE)
        gain = float(y[part] @ x[part] / (x[part] @ x[part]))
        assert 0.4 < gain < 0.6, (a, gain)
        assert np.abs(y[part] - gain * x[part]).max() < 0.02 * np.abs(x[part]).max() + 1e-4


def test_the_background_is_even_from_the_start(monkeypatch):
    sent = []
    settled = _settled(monkeypatch, sent)([(70.0, 80.0)], np.inf)
    x = _track()[: 30 * RATE]
    y = settled.finish(x, settled.prepare(x, RATE, 0), RATE)
    np.testing.assert_allclose(y, 0.5 * x, atol=1e-3)
    assert sent == [route_engine.LEARN_S]


def test_bleed_is_not_taken_for_a_missed_reply():
    x = _track()
    loud = 20 * np.log10(0.1) - speech.MISSED_WITHIN_DB
    spans = speech.within([], 0, x, RATE, loud)
    assert [(round(a / RATE), round(b / RATE)) for a, b in spans] == [(9, 21), (79, 81), (99, 111)]


def test_each_turn_is_as_loud_as_it_was(monkeypatch):
    """Sidon speaks each piece at a loudness of its own: in pieces of 15 s one voice came
    back between 2.8 dB under and 1.8 dB over the recording (2026-12-29)."""
    settled = _settled(monkeypatch, [])([(9.5, 20.5), (99.5, 110.5)], np.inf)
    gains = iter((0.7, 1.4))
    monkeypatch.setattr(route_engine.RouteEngine, "run_all",
                        lambda self, spec, pieces, rate: [next(gains) * x for x in pieces])
    x = _track()[: 115 * RATE]
    y = settled.process(x, RATE)
    for a, b in ((10, 20), (100, 110)):
        np.testing.assert_allclose(y[a * RATE : b * RATE], x[a * RATE : b * RATE], rtol=0.01)
    assert speech.as_loud(x, 0.1 * x, RATE, 6.0) == pytest.approx(0.1 * 10**0.3 * x)
    assert not speech.as_loud(x, 0 * x, RATE, 6.0).any()


def _gated(seconds=150):
    """Closed by an editor but for 10-20, 23-25 and 100-110 s: no sound at all, or the
    dither of a 16-bit file."""
    x = _track(seconds)
    is_open = np.zeros(len(x), dtype=bool)
    for a, b in ((10, 20), (22.5, 25), (100, 110)):
        is_open[int(a * RATE) : int(b * RATE)] = True
    return np.where(is_open, x, 0.0).astype(np.float32)


@pytest.mark.parametrize("dither", [0.0, 2.0**-16])
def test_the_model_never_gets_long_digital_silence(tmp_path, monkeypatch, dither):
    sent = []
    x = _gated()
    x += np.float32(dither) * np.random.default_rng(1).standard_normal(len(x)).astype(np.float32)
    sf.write(tmp_path / "x.wav", x, RATE, subtype="FLOAT")
    settled = _settled(monkeypatch, sent)(None, np.inf)
    engines.process_file_in_chunks(settled, tmp_path / "x.wav", tmp_path / "y.wav",
                                   chunk_seconds=60.0, overlap_seconds=0.5)
    y, _ = sf.read(tmp_path / "y.wav", dtype="float32")
    assert [round(s) for s in sent] == [16, 11], "10-25 s with its short pause, and 100-110"
    for a, b in ((0, 9), (26, 99), (111, 150)):
        np.testing.assert_allclose(y[a * RATE : b * RATE], x[a * RATE : b * RATE],
                                   rtol=0, atol=2.0**-23)  # the file has 24 bits
    np.testing.assert_allclose(y[10 * RATE : 20 * RATE], x[10 * RATE : 20 * RATE], atol=1e-6)


def test_a_recording_that_was_never_closed_goes_to_the_model_as_before(monkeypatch):
    """A short digital silence is a lost packet or a pause, and may need the model."""
    sent, x = [], _track()[: 30 * RATE]
    x[12 * RATE : 14 * RATE] = 0
    settled = _settled(monkeypatch, sent)(None, np.inf)
    settled.process(x, RATE)
    assert sent == [30.0]


def test_silence_inside_a_told_turn_is_not_sent_either(monkeypatch):
    sent = []
    settled = _settled(monkeypatch, sent)([(5.0, 40.0)], np.inf)
    settled.process(_gated()[: 50 * RATE], RATE)
    assert [round(s) for s in sent] == [16]


def test_the_background_is_not_learned_from_digital_silence(monkeypatch):
    """No model makes nothing quieter, so silence said that the hiss may stay."""
    x = _track()[: 30 * RATE]
    x[: 6 * RATE] = 0
    settled = _settled(monkeypatch, [])([(70.0, 80.0)], np.inf)
    y = settled.process(x, RATE)
    np.testing.assert_allclose(y, 0.5 * x, atol=1e-3)
    quiet, hiss = np.zeros(RATE), 0.001 * np.random.default_rng(2).standard_normal(RATE)
    both = np.concatenate([quiet, hiss])
    assert speech.quieter_db([both], [0.5 * both], RATE) == pytest.approx(-6.02, abs=0.1)
    assert speech.quieter_db([quiet], [quiet], RATE) is None


def test_the_pieces_of_a_closed_track_keep_their_level(tmp_path, monkeypatch):
    x = _gated()
    sf.write(tmp_path / "x.wav", x, RATE, subtype="FLOAT")
    routed = engines.load("route").engine
    monkeypatch.setattr(routed, "choose", lambda x, rate: route_engine.Choice(x, [], None, "", []))
    assert routed.settle(tmp_path / "x.wav").closed
    sf.write(tmp_path / "z.wav", _track(), RATE, subtype="FLOAT")
    assert not routed.settle(tmp_path / "z.wav").closed
    settled = _settled(monkeypatch, [])(None, np.inf)
    settled.closed = True
    gains = iter((0.8, 1.3))
    monkeypatch.setattr(route_engine.RouteEngine, "run_all",
                        lambda self, spec, pieces, rate: [next(gains) * p for p in pieces])
    y = settled.process(x[: 115 * RATE], RATE)
    for a, b in ((10, 20), (100, 110)):
        np.testing.assert_allclose(y[a * RATE : b * RATE], x[a * RATE : b * RATE], rtol=0.01)


def test_without_a_model_the_times_change_nothing(monkeypatch):
    settled = _settled(monkeypatch, [])([(1.0, 2.0)], -30.0)
    settled.model = None
    x = _track(5 * 30)[: 5 * RATE]
    assert np.array_equal(settled.process(x, RATE), x)


def test_only_the_owners_speech_is_listened_to(tmp_path, monkeypatch):
    """The loudest part of a track may be somebody else, or a cough into the microphone."""
    x, heard = _track(), []
    x[120 * RATE : 140 * RATE] *= 200
    sf.write(tmp_path / "x.wav", x, RATE, subtype="FLOAT")
    routed = engines.load("route").engine
    monkeypatch.setattr(routed, "choose", lambda x, rate: heard.append(x.copy())
                        or route_engine.Choice(x, [], None, "", []))
    settled = routed.settle(tmp_path / "x.wav", [(9.5, 20.5), (99.5, 110.5)])
    assert heard and all(np.sqrt(np.mean(h**2)) > 0.05 for h in heard)
    assert all(np.abs(h).max() < 1 for h in heard)
    assert settled.speech == [(9.5, 20.5), (99.5, 110.5)]


def test_restore_takes_the_times_and_refuses_them_where_they_mean_nothing(tmp_path, capsys):
    sf.write(tmp_path / "x.wav", _track()[: 20 * RATE], RATE)
    given = str(_write(tmp_path / "s.json", [[10, 20]]))
    out = str(tmp_path / "y.wav")
    call = ["restore", str(tmp_path / "x.wav"), "--out", out, "--speech", given]
    assert cli.main([*call, "--engine", "route:band=passthrough:3"]) == 0
    assert cli.main([*call, "--engine", "passthrough"]) == 2
    assert "route" in capsys.readouterr().err
    (tmp_path / "s.json").write_text("nonsense")
    assert cli.main([*call, "--engine", "route"]) == 2
