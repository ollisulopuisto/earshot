"""Ticks go, the voice around them stays exactly as it was."""

import numpy as np
from test_comb import _voice

from earshot import degrade, engines
from earshot.testing import assert_engine_contract

RATE = 48000


def _error(out, x):
    return 10 * np.log10(np.sum((out.astype(np.float64) - x) ** 2) + 1e-20)


def test_it_keeps_the_contract():
    assert_engine_contract(engines.load("declick").engine)


def test_ticks_are_replaced_and_the_rest_is_exact():
    x = _voice(RATE, 4.0)
    y = degrade.by_name("ticks").apply(x, RATE)
    engine = engines.load("declick").engine
    out = engine.process(y, RATE)
    assert _error(out, x) < _error(y, x) - 6
    assert engine.repaired >= 10
    assert np.mean(out != y) < 0.02


def test_a_voice_without_ticks_comes_back_bit_for_bit():
    x = _voice(RATE, 4.0)
    assert np.array_equal(engines.load("declick").engine.process(x, RATE), x)


def test_the_recipe_adds_short_ticks_at_the_speech_level():
    x = _voice(RATE, 4.0)
    y = degrade.by_name("ticks").apply(x, RATE)
    assert len(y) == len(x)
    hit = np.flatnonzero(y != x)
    assert 20 <= len(hit) <= 20 * 0.0004 * RATE
    assert np.array_equal(y, degrade.by_name("ticks").apply(x, RATE))


def test_short_and_silent_input_is_survived():
    for x in (np.zeros(0, np.float32), np.zeros(RATE, np.float32), _voice(RATE, 0.02)):
        assert np.array_equal(engines.load("declick").engine.process(x, RATE), x)
