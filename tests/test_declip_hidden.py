"""Clipping that a codec has blurred: found by where the peaks pile up."""

import numpy as np
import pytest
from scipy import signal

from earshot import engines
from earshot.engines.declip import SparseDeclipEngine, clipped, hidden_clipped
from earshot.testing import assert_engine_contract

RATE = 48000


def _voice(seconds=2.0):
    t = np.arange(int(RATE * seconds)) / RATE
    phase = 2 * np.pi * (140 * t + 6 * np.sin(2 * np.pi * 0.7 * t))
    x = sum(np.sin(k * phase + k * k) / k for k in range(1, 12))
    swell = 0.15 + 0.85 * np.abs(np.sin(2 * np.pi * 1.3 * t)) ** 1.5
    return (0.2 * x * swell).astype(np.float64)


def _blurred(x):
    soft = signal.sosfiltfilt(signal.butter(4, 0.7, output="sos"), x)
    return (soft + np.random.default_rng(1).normal(0, 2e-4, len(x))).astype(np.float32)


def _clip(x, db):
    rail = np.max(np.abs(x)) * 10 ** (-db / 20)
    return np.clip(x, -rail, rail)


def test_blurred_clipping_is_rebuilt_when_asked():
    x = _voice()
    y = _blurred(_clip(x, 9))
    assert not any(mask.any() for mask in clipped(y, RATE))
    engine = SparseDeclipEngine(hidden=True)
    out = engine.process(y, RATE)
    assert engine.repaired > 0
    # 0.38 measured. A narrower BLUR does better on this plain low-pass (0.24 at
    # 0.92) and worse on real MP3, which is what BLUR was chosen on.
    assert np.sum((out - x) ** 2) < 0.45 * np.sum((y - x) ** 2)


def test_a_voice_that_was_never_clipped_is_left_alone():
    # Not probes.default_material: its vowels repeat one peak height exactly,
    # which is a rail by this measure and nothing a voice does.
    near_silence = np.random.default_rng(2).normal(0, 1.5 / 32768, RATE * 4)
    for x in (_blurred(_voice()), np.round(near_silence * 32768) / 32768):
        assert not any(mask.any() for mask in hidden_clipped(x, RATE)[:2])
        out = SparseDeclipEngine(hidden=True).process(x, RATE)
        assert np.array_equal(out, x.astype(np.float32))


def test_exact_clipping_is_treated_as_before():
    y = _clip(_voice(), 9).astype(np.float32)
    plain = SparseDeclipEngine().process(y, RATE)
    assert np.array_equal(SparseDeclipEngine(hidden=True).process(y, RATE), plain)


def test_the_option_loads_and_keeps_the_contract():
    assert_engine_contract(SparseDeclipEngine(hidden=True))
    assert engines.load("declip:hidden").engine.hidden
    with pytest.raises(engines.EngineError):
        engines.load("declip:nonsense")
