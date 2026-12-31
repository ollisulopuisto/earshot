"""One microphone's file gets one model, whatever a single minute of it looks like."""

from itertools import pairwise

import numpy as np
import pytest
import soundfile as sf
from test_gate import _voice

from earshot import cli, degrade, engines
from earshot.engines import gate
from earshot.engines import route as route_engine

RATE = 48000
SPEC = "route:band=passthrough:3"  # adds 3 dB, so where it ran can be read off the level


@pytest.fixture(autouse=True)
def _no_isolator(monkeypatch):
    monkeypatch.setattr(gate, "_ISOLATOR", False)


def _call(x):
    y = degrade.band_limit(x, RATE, 300.0, 3400.0)
    return y * np.std(x) / max(np.std(y), 1e-12)  # as loud as before: 130 Hz went with the rest


def _restore(tmp_path, *parts, name="mic.wav"):
    """Run the command in 8 s chunks; the gain it applied in each part, in dB."""
    x = np.concatenate(parts).astype(np.float32)
    source, target = tmp_path / name, tmp_path / ("out-" + name)
    sf.write(source, x, RATE, subtype="FLOAT")
    assert cli.main(["restore", str(source), "-o", str(target), "--engine", SPEC,
                     "--chunk", "8", "--overlap", "0.5"]) == 0
    y, _ = sf.read(target, dtype="float32")
    assert len(y) == len(x)
    edges = np.cumsum([0, *map(len, parts)])
    with np.errstate(divide="ignore", invalid="ignore"):
        return [float(20 * np.log10(np.sqrt(np.mean(y[a:b] ** 2)) / np.sqrt(np.mean(x[a:b] ** 2))))
                for a, b in pairwise(edges)]


def test_a_clear_minute_does_not_switch_the_model_off(tmp_path, capsys):
    clean = _voice(10.0)
    gains = _restore(tmp_path, _call(clean), _call(clean), clean, _call(clean))
    np.testing.assert_allclose(gains, 3.0, atol=0.05)
    assert "passthrough:3" in capsys.readouterr().out  # and says what it chose


def test_a_bad_minute_does_not_switch_it_on(tmp_path):
    clean = _voice(10.0)
    gains = _restore(tmp_path, clean, clean, _call(clean), clean)
    np.testing.assert_allclose(gains, 0.0, atol=0.01)


def test_someone_else_heard_faintly_has_no_vote(tmp_path):
    """While the owner of the microphone is quiet, it hears the others."""
    clean = _voice(10.0)
    faint = 0.17 * _call(clean)  # -15 dB, as measured between two microphones in one room
    gains = _restore(tmp_path, clean, faint, faint, faint, clean)
    np.testing.assert_allclose(gains, 0.0, atol=0.01)


@pytest.mark.parametrize("level", [0.0, 3e-4])
def test_an_unused_microphone_comes_back_as_it_was(tmp_path, level):
    noise = _call(level * np.random.default_rng(1).standard_normal(20 * RATE).astype(np.float32))
    source, target = tmp_path / "idle.wav", tmp_path / "out.wav"
    sf.write(source, noise, RATE, subtype="PCM_24")
    assert cli.main(["restore", str(source), "-o", str(target), "--engine", SPEC,
                     "--chunk", "8"]) == 0
    np.testing.assert_array_equal(sf.read(target)[0], sf.read(source)[0])


def test_files_done_together_keep_their_own_choice(tmp_path):
    clean = _voice(24.0)
    route = engines.load(SPEC).engine
    for name, x in (("a.wav", _call(clean)), ("b.wav", clean)):
        sf.write(tmp_path / name, x, RATE, subtype="FLOAT")
    a = route.settle(tmp_path / "a.wav")
    b = route.settle(tmp_path / "b.wav")
    assert (a.model, b.model) == ("passthrough:3", None)


def _judged(monkeypatch, *kinds):
    """The detectors say this about the samples of the track, whichever is asked first."""
    told = iter(kinds)
    monkeypatch.setattr(gate, "measured", lambda x, rate: [(k, k) for k in next(told)])


def test_gated_silence_never_outvotes_a_voice_that_needs_help(tmp_path, monkeypatch):
    """A real 56-minute track: noise in every minute, digital silence in half the samples."""
    sf.write(tmp_path / "x.wav", _voice(40.0), RATE)
    route = route_engine.RouteEngine({"zero": "keepzero:passthrough", "bak": "passthrough:3"})
    _judged(monkeypatch, ["zero"], ["bak"], ["zero"], [])
    assert route.settle(tmp_path / "x.wav").model == "passthrough:3"
    _judged(monkeypatch, ["zero"], [], ["zero"], [])
    assert route.settle(tmp_path / "x.wav").model == "keepzero:passthrough"


def test_hum_is_looked_for_in_every_chunk_whatever_the_samples_said(monkeypatch):
    """Nine minutes of ten on a real track hummed, and its ten-second samples hid it.
    ``dehum`` leaves sound without hum as it was, so asking it costs nothing."""
    ran = []
    route = route_engine.RouteEngine({"hum": "dehum", "bak": "passthrough:3"})
    monkeypatch.setattr(route, "run_all", lambda spec, xs, rate: ran.append(spec) or xs)
    route_engine.SettledRoute(route, "passthrough:3", "noise", 1.0).process(_voice(1.0), RATE)
    assert ran == ["dehum", "passthrough:3"]


@pytest.mark.parametrize(("quick", "asked"), [("band", 0), ("sig", 0), (None, 1), ("zero", 1)])
def test_the_slow_detector_is_asked_only_when_it_can_change_the_choice(monkeypatch, quick, asked):
    calls = []
    monkeypatch.setattr(gate, "measured", lambda x, rate: [(quick, quick)] if quick else [])
    monkeypatch.setattr(gate, "isolated", lambda x, rate: calls.append(1) or [("bak", "noise")])
    rules = dict.fromkeys(("band", "sig", "zero"), "passthrough") | {"bak": "passthrough:3"}
    choice = route_engine.RouteEngine(rules).choose(_voice(1.0), RATE)
    assert len(calls) == asked
    assert (choice.model, choice.why) == (("passthrough:3", "noise") if asked else ("passthrough", quick))
    assert not route_engine.RouteEngine({"band": "passthrough"}).choose(_voice(1.0), RATE).model or quick == "band"
    assert len(calls) == asked  # and never when nothing would be done about it


@pytest.mark.parametrize("keep", ["all", "none"])
def test_how_much_is_put_back_is_an_option(keep, monkeypatch):
    monkeypatch.setattr(route_engine, "default_route", lambda: dict(route_engine.PICKED_ROUTE))
    rules = route_engine.parse(f"keep={keep}")
    assert rules == {**route_engine.PICKED_ROUTE,
                     "band": f"chain:reuse:laughter:24000+keepvoice:{keep}:sidon:cpp"}
    assert route_engine.parse("keep=voices") == route_engine.PICKED_ROUTE


def test_an_option_that_would_do_nothing_is_refused(monkeypatch):
    monkeypatch.setattr(route_engine, "default_route", lambda: dict(route_engine.DEFAULT_ROUTE))
    with pytest.raises(engines.EngineError, match="puts sounds back"):
        route_engine.parse("keep=voices")
    monkeypatch.setattr(route_engine, "default_route", lambda: dict(route_engine.PICKED_ROUTE))
    with pytest.raises(engines.EngineError, match="voices, all or none"):
        route_engine.parse("keep=some")


def _settle(monkeypatch, tmp_path, said, workers=1):
    """What is chosen when sample ``i`` needs ``said[i]``, and how many were listened to."""
    monkeypatch.setenv("EARSHOT_NUM_THREADS", str(workers))
    path = tmp_path / "mic.wav"
    sf.write(path, np.zeros(RATE), RATE)
    heard = []

    def choose(x, rate):
        heard.append(1)
        model = said[len(heard) - 1]
        return route_engine.Choice(x, [], model, str(model), [])

    route = route_engine.RouteEngine({"band": "a", "bak": "b", "zero": "quiet"})
    monkeypatch.setattr(route, "choose", choose)
    monkeypatch.setattr(route_engine, "_samples", lambda level, speech: [(0, 10.0)] * len(said))
    monkeypatch.setattr(gate, "warm_up", lambda: None)
    return route.settle(path).model, len(heard)


@pytest.mark.parametrize(("said", "model", "heard"), [
    ([None] * 10, None, 6),
    (["a"] * 10, "a", 6),
    (["a", "a", "a", None, None, None, "b", "a", "a", "a"], "a", 8),
    (["quiet"] * 9 + ["b"], "b", 10),  # anything outvotes silence, so all have to be heard
    ([None, "a"] * 5, "a", 10),
])
def test_it_stops_listening_when_the_rest_cannot_change_the_choice(
        monkeypatch, tmp_path, said, model, heard):
    assert _settle(monkeypatch, tmp_path, said) == (model, heard)


def test_stopping_early_never_changes_the_choice(monkeypatch, tmp_path):
    rng = np.random.default_rng(3)
    for _ in range(60):
        said = list(rng.choice(np.array([None, "a", "b", "quiet"], object), 8))
        votes = {m: said.count(m) for m in said if m}
        want = None
        if sum(votes.values()) >= 4:
            want = max(votes, key=lambda m: (m != "quiet", votes[m]))
        assert _settle(monkeypatch, tmp_path, said)[0] in {
            m for m in votes if want != "quiet" and m != "quiet" and votes[m] == votes[want]
        } | {want}


def test_the_mains_frequency_is_learnt_while_listening(monkeypatch, tmp_path):
    """Both 50 and 60 Hz were searched for in every minute of a file that has one of them."""
    monkeypatch.setenv("EARSHOT_NUM_THREADS", "1")
    path = tmp_path / "mic.wav"
    sf.write(path, np.zeros(RATE), RATE)
    monkeypatch.setattr(route_engine, "_samples", lambda level, speech: [(0, 10.0)] * 4)
    monkeypatch.setattr(gate, "warm_up", lambda: None)
    for hums, spec in (([50, None, 50, None], "dehum:50"), ([None] * 4, "dehum"),
                       ([50, 60, 50, 50], "dehum")):
        said = iter(hums)

        def choose(x, rate, said=said):
            hum = next(said)
            why = [f"mains hum: {hum} Hz (9 harmonics)"] if hum else []
            return route_engine.Choice(x, [], "passthrough:3", "", why)

        ran = []
        route = route_engine.RouteEngine({"hum": "dehum", "bak": "passthrough:3"})
        monkeypatch.setattr(route, "choose", choose)
        monkeypatch.setattr(route_engine.RouteEngine, "_decided", lambda *a: False)
        settled = route.settle(path)
        monkeypatch.setattr(route, "run_all",
                            lambda s, xs, rate, ran=ran: ran.append(s) or [x * 0.5 for x in xs])
        settled.process(_voice(1.0), RATE)
        assert ran == [spec, "passthrough:3"]
        assert list(settled.repaired) == ["dehum"], "said by its plain name"


def test_two_minutes_are_prepared_ahead():
    route = route_engine.RouteEngine({"hum": "dehum"})
    assert route_engine.SettledRoute(route, None, "", 1.0).ahead == 2
    # A model gets two minutes in one start, so two are ready for it.
    with_model = route_engine.SettledRoute(route, "passthrough:3", "", 1.0)
    assert (with_model.ahead, with_model.at_once) == (2, 2)


def test_minutes_done_together_come_out_as_one_by_one():
    clean = _voice(3.0)
    route = route_engine.RouteEngine({"band": "passthrough:3"})
    settled = route_engine.SettledRoute(route, "passthrough:3", "", 1.0)
    assert route_engine.SettledRoute(route, None, "", 1.0).at_once == 1
    minutes = [clean, np.zeros(RATE, np.float32), 0.5 * clean]
    ready = [settled.prepare(x, RATE) for x in minutes]
    made = settled.finish_all(minutes, ready, RATE)
    assert settled.parts == 3
    for x, one, y in zip(minutes, ready, made, strict=True):
        np.testing.assert_array_equal(y, settled.finish(x, one, RATE))


def _hummed(level_db, gated=False, seconds=20.0):
    """A voice with full pauses, a 50 Hz buzz this far under it, and maybe a gate after both."""
    x = _voice(seconds).astype(np.float64)
    x /= np.sqrt(np.mean(x**2))
    t = np.arange(len(x)) / RATE
    talking = (t % 4 < 3).astype(float)
    buzz = sum(np.sin(2 * np.pi * 50 * k * t + k) / k for k in range(1, 13))
    buzz *= 10 ** (level_db / 20) / np.sqrt(np.mean(buzz**2))
    y = x * talking + buzz * (talking if gated else 1.0)
    return (0.1 * y + 1e-7 * np.random.default_rng(0).standard_normal(len(y))).astype(np.float32)


@pytest.mark.parametrize(("level_db", "gated", "looked"), [
    (-90.0, False, False),  # no one can hear it
    (-45.0, False, True),
    (-45.0, True, True),  # silent pauses prove nothing about a gated recording
])
def test_hum_is_not_searched_for_where_the_pauses_leave_no_room_for_it(
        tmp_path, monkeypatch, level_db, gated, looked):
    sf.write(tmp_path / "x.wav", _hummed(level_db, gated), RATE, subtype="FLOAT")
    route = route_engine.RouteEngine({"hum": "dehum"})
    settled = route.settle(tmp_path / "x.wav")
    ran = []
    monkeypatch.setattr(route, "run_all", lambda spec, xs, rate: ran.append(spec) or xs)
    settled.process(_hummed(level_db, gated), RATE)
    assert bool(ran) == looked


def test_hum_that_starts_in_the_middle_of_a_minute_is_searched_for(tmp_path, monkeypatch):
    quiet, buzzing = _hummed(-200.0), _hummed(-45.0)
    sf.write(tmp_path / "x.wav", quiet, RATE, subtype="FLOAT")
    route = route_engine.RouteEngine({"hum": "dehum"})
    settled = route.settle(tmp_path / "x.wav")
    ran = []
    monkeypatch.setattr(route, "run_all", lambda spec, xs, rate: ran.append(spec) or xs)
    settled.process(np.concatenate([quiet, quiet, buzzing, buzzing]), RATE)
    assert ran
