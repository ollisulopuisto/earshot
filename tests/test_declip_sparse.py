"""The two-stage declipper: what it may touch, and that it earns its place."""

import numpy as np
import pytest

from earshot import degrade, engines, probes
from earshot.engines import gate
from earshot.engines import route as route_engine
from earshot.engines.declip import DeclipEngine, SparseDeclipEngine, clipped
from earshot.testing import assert_engine_contract

RATE = 16000  # the method scales with the rate; a low one keeps these quick


def _voice(rate=RATE, seconds=1.0):
    """A gliding harmonic tone under a syllable-rate envelope."""
    t = np.arange(int(rate * seconds)) / rate
    phase = 2 * np.pi * (140 * t + 15 * t**2)
    tone = sum(np.sin(k * phase + k * k) / k for k in range(1, 12))
    x = tone * (0.55 + 0.45 * np.sin(2 * np.pi * 3 * t))
    return (0.5 * x / np.abs(x).max()).astype(np.float32)


def _error(out, x, hit):
    return 10 * np.log10(np.sum((out[hit] - x[hit]) ** 2, dtype=np.float64))


def test_it_keeps_the_contract():
    assert_engine_contract(SparseDeclipEngine())


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_it_beats_the_cubic_and_touches_only_clipped_samples(rate):
    """At 3 dB: 48.5 dB less error against the cubic's 18.4 at 48 kHz. Past
    6 dB the cubic holds its own on this tone, one smooth spike a period, and
    not on speech; that comparison is scripts/measure_declip.py's."""
    x = _voice(rate)
    y = degrade.clip(x, rate, headroom_db=-3.0)
    hit = np.abs(y) >= 0.999 * np.abs(y).max()
    out = SparseDeclipEngine().process(y, rate)
    assert np.array_equal(out[~hit], y[~hit])
    assert np.all(np.abs(out[hit]) >= np.abs(y[hit]) - 1e-7)
    assert np.array_equal(np.sign(out[hit]), np.sign(y[hit]))
    assert _error(out, x, hit) < _error(DeclipEngine().process(y, rate), x, hit) - 10


def test_an_unclipped_file_comes_back_bit_for_bit():
    clean = probes.default_material(48000, 3.0)
    assert np.array_equal(SparseDeclipEngine().process(clean, 48000), clean)


def test_the_two_rails_may_differ():
    x = _voice()
    top = np.abs(x).max()
    y = np.clip(x, -0.5 * top, 0.35 * top)
    high, low = clipped(y, RATE)
    assert high.any() and low.any()
    out = SparseDeclipEngine().process(y, RATE)
    for hit in (high, low):
        assert _error(out, x, hit) < _error(y, x, hit) - 6


def test_a_stuck_converter_is_not_rebuilt():
    x = _voice()
    x[4000:4000 + RATE // 20] = 1.0  # 50 ms at the rail
    assert np.array_equal(SparseDeclipEngine().process(x, RATE), x)


def test_blocks_leave_no_seam(monkeypatch):
    from earshot.engines import declip

    x = _voice(seconds=2.0)
    y = degrade.clip(x, RATE, headroom_db=-8.0)
    hit = np.abs(y) >= 0.999 * np.abs(y).max()
    whole = SparseDeclipEngine().process(y, RATE)
    monkeypatch.setattr(declip, "BLOCK_S", 0.5)
    parts = SparseDeclipEngine().process(y, RATE)
    # Not identical, since thresholds follow each block's level, but as good.
    assert abs(_error(parts, x, hit) - _error(whole, x, hit)) < 2


def test_unknown_options_are_refused():
    assert engines.load("declip:cubic").engine.name == "declip"
    with pytest.raises(engines.EngineError):
        engines.load("declip:magic")


def test_route_repairs_clipping_too_light_for_its_threshold(monkeypatch):
    monkeypatch.setattr(gate, "measured", lambda x, rate: [])
    monkeypatch.setattr(gate, "isolated", lambda x, rate: [])
    x = _voice(48000)
    top = 0.95 * np.abs(x).max()
    y = np.clip(x, -top, top)
    route = route_engine.RouteEngine({"clip": "declip"})
    out = route.process(y, 48000)
    assert route.last_choice == "declip" and "clipped samples" in route.last_reasons[0]
    changed = out != y
    assert changed.any() and np.all(np.abs(y[changed]) >= 0.999 * top)
    # Clean audio, and a model in declip's place, are left out of it.
    assert np.array_equal(route.process(x, 48000), x) and route.last_choice is None
    model = route_engine.RouteEngine({"clip": "unipase"})
    assert np.array_equal(model.process(y, 48000), y)


def test_a_rounded_peak_is_not_a_plateau():
    """The top of a slow wave stays within the rail's tolerance for many
    samples, but it is not flat."""
    t = np.arange(RATE) / RATE
    for hz in (60, 100, 173, 250):
        assert not np.any(clipped(np.sin(2 * np.pi * hz * t), RATE)), hz
