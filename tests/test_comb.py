"""The joint hum fit: what it removes, and that it abstains without hum."""

import numpy as np
import pytest

from earshot import degrade, engines, probes
from earshot.engines import comb, gate
from earshot.engines.dehum import DehumEngine, LockedDehumEngine
from earshot.testing import assert_engine_contract

RATE = 16000


def _voice(rate=RATE, seconds=6.0):
    """Gliding harmonics in half-second syllables, with pauses, over a little noise."""
    t = np.arange(int(rate * seconds)) / rate
    phase = 2 * np.pi * np.cumsum(
        130 + 20 * np.sin(2 * np.pi * 0.71 * t) + 15 * np.sin(2 * np.pi * 0.43 * t + 1)) / rate
    tone = sum(np.sin(k * phase + k * k) / k for k in range(1, 12))
    syllables = np.clip(3 * np.sin(2 * np.pi * 0.9 * t), 0, 1)
    noise = 3e-4 * np.random.default_rng(0).normal(size=len(t))
    return (0.1 * tone * syllables + noise).astype(np.float32)


def _buzz(x, rate, **changes):
    settings = {"level_db": -36.0, "harmonics": 60, "slope_db": -3.0, "odd_only": True}
    return degrade.mains(x, rate, **{**settings, **changes})


def _left(out, damaged, x):
    clean = x.astype(np.float64)
    return 10 * np.log10(np.sum((out - clean) ** 2) / np.sum((damaged - clean) ** 2))


def test_it_keeps_the_contract():
    assert_engine_contract(LockedDehumEngine())


@pytest.mark.parametrize(("mains", "rate"), [(50.0, 16000), (60.0, 16000), (50.0, 44100)])
def test_buzz_is_removed_at_either_mains_frequency(mains, rate):
    x = _voice(rate)
    y = _buzz(x, rate, mains_hz=mains)
    engine = LockedDehumEngine()
    assert _left(engine.process(y, rate), y, x) < -15
    assert engine.found["nominal"] == mains
    assert _left(DehumEngine(mains).process(y, rate), y, x) > -8  # what it replaces


def test_a_fast_drift_is_followed():
    x = _voice()
    for seed in (1, 2, 3):
        y = _buzz(x, RATE, drift_hz=0.3, seed=seed)
        assert _left(LockedDehumEngine(50.0).process(y, RATE), y, x) < -12, seed


def test_speech_without_hum_comes_back_bit_for_bit():
    for x, rate in ((_voice(), RATE), (probes.default_material(48000, 4.0), 48000)):
        assert comb.strongest(np.asarray(x, float), rate) is None
        assert np.array_equal(LockedDehumEngine().process(x, rate), x)


def test_a_held_note_is_not_hum():
    t = np.arange(4 * RATE) / RATE
    for pitch in (110, 130, 175, 220):
        note = 0.1 * sum(np.sin(2 * np.pi * k * pitch * t) / k**2 for k in range(1, 30))
        note += 1e-4 * np.random.default_rng(0).normal(size=len(t))
        assert comb.strongest(note, RATE) is None, pitch


def test_a_lone_tone_falls_back_on_the_first_version():
    x = _voice()
    y = degrade.mains(x, RATE, level_db=-20.0, harmonics=1)
    engine = LockedDehumEngine()
    assert _left(engine.process(y, RATE), y, x) < -10
    assert engine.found["harmonics"] == [1]


def test_short_silent_and_broken_input_is_survived():
    for x in (np.zeros(RATE * 3, np.float32), np.zeros(0, np.float32),
              _voice(seconds=1.0), np.full(RATE * 3, 0.1, np.float32)):
        out = LockedDehumEngine().process(x, RATE)
        assert len(out) == len(x) and np.all(np.isfinite(out))
    gated = _buzz(_voice(), RATE)
    gated[RATE : 3 * RATE] = 0.0  # a platform's gate silences the hum too
    out = LockedDehumEngine().process(gated, RATE)
    assert np.all(np.isfinite(out))


def test_the_gate_hears_a_buzz_no_single_harmonic_gives_away():
    x = _voice()
    assert "hum" not in [kind for kind, _ in gate.findings(x, RATE)]
    y = _buzz(x, RATE, level_db=-46.0)
    assert "hum" in [kind for kind, _ in gate.findings(y, RATE)]


def test_the_first_version_is_still_there():
    assert engines.load("dehum:50@1").engine.name == "dehum(50)"
    assert engines.load("dehum:50").engine.name == "dehum(50, locked)"
