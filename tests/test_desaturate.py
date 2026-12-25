import numpy as np
import pytest
from scipy import signal

from earshot import engines
from earshot.engines import desaturate
from earshot.testing import assert_engine_contract

RATE = 48000


def voice(seconds=2.0, breath=3e-4):
    """Pulses through four formants. Plain sums of harmonics will not do: with
    nothing above 4 kHz the search has only the last traces of the distortion."""
    t = np.arange(int(RATE * seconds)) / RATE
    turns = np.cumsum(140 + 25 * np.sin(2 * np.pi * 0.7 * t)) / RATE
    x = signal.lfilter([1], [1, -0.97], np.diff(np.floor(turns), prepend=0.0))
    for hertz, width in ((600, 80), (1300, 100), (2600, 150), (3600, 200)):
        r = np.exp(-np.pi * width / RATE)
        x = signal.lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * hertz / RATE), r * r], x)
    x -= x.mean()
    x *= (0.15 + 0.85 * np.abs(np.sin(2 * np.pi * 1.3 * t)) ** 1.5) / np.abs(x).max()
    return x + np.random.default_rng(0).normal(0, breath, len(t))


def _driven(x, curve, db):
    return (curve(x / np.abs(x).max() * 10 ** (db / 20)) * 0.4).astype(np.float32)


def _error_db(clean, y):
    """What is left of ``y`` after the best-fitting copy of ``clean`` is taken out."""
    y = np.asarray(y, dtype=np.float64)
    clean = np.asarray(clean, dtype=np.float64)
    rest = y - clean * (clean @ y) / (clean @ clean)
    return 10 * np.log10(np.sum(rest**2) / np.sum(y**2))


def _load():
    return engines.load("desaturate").engine


@pytest.mark.parametrize("curve", [np.tanh, np.arctan])
def test_soft_overdrive_is_undone(curve):
    x = voice()
    y = _driven(x, curve, 8)
    engine = _load()
    out = engine.process(y, RATE)
    assert engine.repaired
    assert _error_db(x, out) < _error_db(x, y) - 6


def _knee(sharpness):
    return lambda v: v / (1 + np.abs(v) ** sharpness) ** (1 / sharpness)


def test_the_curve_that_is_found_is_the_curve_that_was_used():
    y = _driven(voice(), _knee(4), 12).astype(np.float64)
    upper, lower, sharpness = np.exp(desaturate.find_curve(y / np.abs(y).max(), RATE))
    # The levels are relative to the peak, which 12 dB of drive takes to the top.
    assert (upper, lower) == pytest.approx((1, 1), abs=0.01)
    assert sharpness == pytest.approx(4, abs=0.2)


def test_the_flattest_parts_are_rebuilt_and_not_turned_around(monkeypatch):
    x = voice()
    y = _driven(x, _knee(5), 12)
    rebuilt = _error_db(x, _load().process(y, RATE))
    monkeypatch.setattr(desaturate, "TOO_FLAT", 0.9995)
    assert rebuilt < _error_db(x, _load().process(y, RATE)) - 6  # -36 against -27 dB


def test_the_two_sides_may_bend_at_different_levels():
    x = voice()
    y = _driven(x, lambda v: np.where(v > 0, np.tanh(v), 1.8 * np.tanh(v / 1.8)), 9)
    assert _error_db(x, _load().process(y, RATE)) < _error_db(x, y) - 6


def test_quiet_passages_keep_their_level():
    x = voice()
    x[: RATE // 2] *= 0.02
    y = _driven(x, np.tanh, 8)
    out = _load().process(y, RATE)
    np.testing.assert_allclose(out[: RATE // 2], y[: RATE // 2], atol=2e-4)


@pytest.mark.parametrize("make", [
    lambda x: x,
    lambda x: np.clip(x, -0.5 * np.abs(x).max(), 0.5 * np.abs(x).max()),
    lambda x: 0 * x,
    lambda x: x[:200],
    lambda x: x[:0],
])
def test_everything_else_comes_back_bit_for_bit(make):
    y = make(voice()).astype(np.float32)
    engine = _load()
    np.testing.assert_array_equal(engine.process(y, RATE), y)
    assert engine.repaired == 0


def test_steady_noise_is_not_mistaken_for_overdrive():
    # Stretching the peaks lowers the share of any noise, bent or not. That fits
    # a curve to one half of the wave only, which no real stage does.
    y = voice(breath=1e-3).astype(np.float32)
    np.testing.assert_array_equal(_load().process(y, RATE), y)


def test_contract():
    assert_engine_contract(_load())


def test_an_argument_is_refused():
    with pytest.raises(engines.EngineError):
        engines.load("desaturate:hard")
