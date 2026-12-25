"""Lost packets are filled, silence is not, and nothing else moves."""

import numpy as np
import pytest

from earshot import degrade, engines, probes
from earshot.engines import gate
from earshot.engines import route as route_engine
from earshot.engines.fillgaps import FillGapsEngine, gaps, hidden_gaps, replays
from earshot.testing import assert_engine_contract

RATE = 16000


def _voice(rate=RATE, seconds=1.5):
    t = np.arange(int(rate * seconds)) / rate
    phase = 2 * np.pi * (140 * t + 5 * t**2)
    x = sum(np.sin(k * phase + k * k) / k for k in range(1, 12))
    noise = 0.01 * np.random.default_rng(0).normal(size=len(t))
    return (0.2 * x + noise).astype(np.float32)


def _lose(x, rate, ms, at=(0.4, 0.8, 1.1)):
    y, lost = x.copy(), np.zeros(len(x), bool)
    for second in at:
        start = int(second * rate)
        lost[start : start + int(ms * rate / 1000)] = True
    y[lost] = 0.0
    return y, lost


def test_it_keeps_the_contract():
    assert_engine_contract(FillGapsEngine())


@pytest.mark.parametrize(("rate", "ms"), [(16000, 20), (16000, 60), (44100, 20), (48000, 40)])
def test_a_lost_packet_is_filled_with_the_voice(rate, ms):
    x = _voice(rate)
    y, lost = _lose(x, rate, ms)
    engine = FillGapsEngine()
    out = engine.process(y, rate)
    assert engine.filled == 3
    left = np.sum((out[lost] - x[lost]) ** 2) / np.sum(x[lost] ** 2)
    assert 10 * np.log10(left) < -6
    assert np.array_equal(out[~lost], y[~lost])


def test_a_faded_loss_is_filled_to_the_edge_of_the_fade():
    x = _voice(48000)
    y, lost = _lose(x, 48000, 20)
    ramp = np.linspace(1, 0, 96, endpoint=False)
    for start in np.flatnonzero(np.diff(lost.astype(int)) == 1) + 1:
        y[start - 96 : start] *= ramp
        y[start + 960 : start + 960 + 96] *= ramp[::-1]
    moved = y != x
    out = FillGapsEngine().process(y, 48000)
    assert np.sum((out - x)[moved] ** 2) < 0.25 * np.sum((y - x)[moved] ** 2)


def test_the_packet_loss_recipe_really_loses_packets():
    x = _voice(48000, 6.0)
    y = degrade.by_name("packet-loss").apply(x, 48000)
    assert 0.02 < np.mean(y == 0.0) < 0.12
    assert np.array_equal(y[y != 0], x[y != 0])
    assert len(gaps(y, 48000)) >= 3


def test_silence_is_left_silent():
    x = _voice()
    pause, _ = _lose(x, RATE, 300, at=(0.5,))  # too long to be a packet
    assert np.array_equal(FillGapsEngine().process(pause, RATE), pause)
    quiet = x.copy()  # a short run of zeros, but nobody was speaking after it
    quiet[8000:8480] = 0.0
    quiet[8480:12000] *= 0.001
    assert gaps(quiet, RATE) == []
    assert np.array_equal(FillGapsEngine().process(quiet, RATE), quiet)


def test_an_undamaged_file_comes_back_bit_for_bit():
    clean = probes.default_material(48000, 3.0)
    assert np.array_equal(FillGapsEngine().process(clean, 48000), clean)


def test_a_gap_beside_other_gaps_and_the_edges_survives():
    x = _voice()
    y = x.copy()
    y[:160] = 0.0
    y[-160:] = 0.0
    for start in range(8000, 9600, 480):  # every third 10 ms packet of a burst
        y[start : start + 160] = 0.0
    out = FillGapsEngine().process(y, RATE)
    assert np.all(np.isfinite(out)) and np.abs(out).max() <= np.abs(x).max() * 1.01
    assert not out[:160].any() and not out[-160:].any()
    assert np.sum((out - x)[8000:9600] ** 2) < np.sum((y - x)[8000:9600] ** 2)


def test_the_route_fills_losses_and_keeps_gated_pauses(monkeypatch):
    x = _voice(seconds=3.0)
    y, lost = _lose(x, RATE, 20, at=(0.4, 0.8, 1.1, 1.6))
    kinds = [kind for kind, _ in gate.findings(y, RATE)]
    assert "gap" in kinds and "zero" not in kinds
    # Packets go missing from pauses too; those do not make it gated audio.
    hushed = x.copy()
    hushed[2 * RATE : 2 * RATE + 8000] *= 0.001
    scattered, _ = _lose(hushed, RATE, 40, at=(0.4, 0.8, 1.1, 1.6, 2.2))
    kinds = [kind for kind, _ in gate.findings(scattered, RATE)]
    assert "gap" in kinds and "zero" not in kinds
    paused, _ = _lose(x, RATE, 400, at=(1.0,))
    kinds = [kind for kind, _ in gate.findings(paused, RATE)]
    assert "zero" in kinds and "gap" not in kinds

    monkeypatch.setattr(gate, "measured", lambda x, rate: [])
    monkeypatch.setattr(gate, "isolated", lambda x, rate: [])
    route = route_engine.RouteEngine({"clip": "declip", "gap": "fillgaps"})
    out = route.process(y, RATE)
    assert route.last_choice == "fillgaps" and np.array_equal(out[~lost], y[~lost])
    top = 0.8 * np.abs(x).max()
    route.process(np.clip(y, -top, top), RATE)
    assert route.last_choice == "chain:declip+fillgaps"
    assert np.array_equal(route.process(x, RATE), x) and route.last_choice is None


@pytest.mark.parametrize("times", [1, 3])
def test_a_replayed_buffer_is_found_and_replaced(times):
    x = _voice(48000)
    y, size, at = x.copy(), 480, 30000
    y[at : at + times * size] = np.tile(y[at - size : at], times)
    (start, stop), = replays(y, 48000)
    assert start == at and stop == at + times * size
    out = FillGapsEngine().process(y, 48000)
    part = slice(at, at + times * size)
    assert np.sum((out - x)[part] ** 2) < 0.25 * np.sum((y - x)[part] ** 2)
    out[part] = y[part]
    assert np.array_equal(out, y)


def test_the_shortest_replay_is_found_wherever_it_is():
    """Whether there is any replay is asked of a few windows only; none may slip between."""
    x, shortest = _voice(48000, 0.2), 120
    for at in range(4800, 4800 + shortest):
        y = x.copy()
        y[at : at + shortest] = y[at - shortest : at]
        assert replays(y, 48000) == [(at, at + shortest)]


def test_sound_that_only_resembles_itself_is_not_a_replay():
    t = np.arange(48000) / 48000
    for x in (_voice(48000), 0.1 * np.sin(2 * np.pi * 173.3 * t).astype(np.float32),
              np.full(48000, 0.1, np.float32), np.zeros(48000, np.float32),
              np.random.default_rng(0).choice([-3e-5, 0.0, 3e-5], 48000).astype(np.float32)):
        assert replays(x, 48000) == []


def test_the_route_hears_a_stuttering_buffer(monkeypatch):
    x = _voice(48000, 6.0)
    y = degrade.by_name("stutter").apply(x, 48000)
    assert len(replays(y, 48000)) >= 3
    assert len(y) == len(x)
    # The default repairs. What the models behind them make of a synthetic voice is not
    # asked here, and waiting for them took half a minute.
    monkeypatch.setattr(gate, "isolated", lambda x, rate: [])
    rules = {kind: spec if route_engine.REPAIRS.get(kind) == spec else "passthrough"
             for kind, spec in route_engine.default_route().items()}
    engine = route_engine.RouteEngine(rules)
    engine.process(y, 48000)
    assert "fillgaps" in (engine.last_choice or "")


def _smeared(x, rate, ms):
    """Gaps as a lossy codec leaves them: no exact zeros, soft edges."""
    from scipy import signal

    y, lost = _lose(x, rate, ms)
    soft = signal.sosfiltfilt(signal.butter(4, 0.8, output="sos"), y)
    noise = np.random.default_rng(3).normal(0, 1e-4, len(x))
    return (soft + noise).astype(np.float32), lost


@pytest.mark.parametrize("ms", [20, 60])
def test_a_gap_hidden_by_a_codec_is_filled_when_asked(ms):
    x = _voice(48000)
    y, lost = _smeared(x, 48000, ms)
    assert np.array_equal(FillGapsEngine().process(y, 48000), y)
    engine = FillGapsEngine(hidden=True)
    out = engine.process(y, 48000)
    assert engine.filled == 3
    assert np.sum((out[lost] - x[lost]) ** 2) < 0.25 * np.sum(x[lost] ** 2)
    near = np.convolve(lost, np.ones(2 * 480 + 1), "same") > 0
    assert np.array_equal(out[~near], y[~near])


def test_a_stop_consonant_is_not_a_hidden_gap():
    # Closure falls over 12 ms to a murmur 22 dB down, then bursts.
    x = _voice(48000)
    y = x.copy()
    fall = int(0.012 * 48000)
    for second in (0.4, 0.8):
        start = int(second * 48000)
        y[start : start + fall] *= np.geomspace(1, 0.08, fall)
        y[start + fall : start + 3840] *= 0.08
    assert hidden_gaps(y, 48000) == []
    assert np.array_equal(FillGapsEngine(hidden=True).process(y, 48000), y)


def test_hidden_mode_keeps_the_contract_and_loads():
    assert_engine_contract(FillGapsEngine(hidden=True))
    assert engines.load("fillgaps:hidden").engine.hidden
    with pytest.raises(engines.EngineError):
        engines.load("fillgaps:nonsense")


@pytest.mark.parametrize("ms", [120, 240])
def test_a_long_loss_is_filled_only_when_asked(ms):
    x = _voice(48000)
    y, lost = _lose(x, 48000, ms, at=(0.6,))
    assert np.array_equal(FillGapsEngine().process(y, 48000), y)
    engine = FillGapsEngine(long=True)
    out = engine.process(y, 48000)
    assert engine.filled == 1
    assert np.array_equal(out[~lost], y[~lost])
    # The voice carries on into the hole from both sides; the middle is a guess.
    for edge in (np.flatnonzero(lost)[:960], np.flatnonzero(lost)[-960:]):
        assert np.sum((out[edge] - x[edge]) ** 2) < 0.25 * np.sum(x[edge] ** 2)


def test_long_mode_leaves_pauses_silent():
    x = _voice(48000)
    too_long, _ = _lose(x, 48000, 300, at=(0.6,))
    assert np.array_equal(FillGapsEngine(long=True).process(too_long, 48000), too_long)
    # A gate closes on a voice that has already faded.
    gated, _ = _lose(x, 48000, 200, at=(0.6,))
    gated[28800 - 4800 : 28800] *= np.geomspace(1, 1e-3, 4800, dtype=np.float32)
    assert np.array_equal(FillGapsEngine(long=True).process(gated, 48000), gated)


def test_long_mode_fills_short_losses_as_before_and_loads():
    y, _ = _lose(_voice(48000), 48000, 40)
    assert np.array_equal(FillGapsEngine(long=True).process(y, 48000),
                          FillGapsEngine().process(y, 48000))
    engine = engines.load("fillgaps:long").engine
    assert engine.name == "fillgaps(long)"
    assert_engine_contract(engine)
