"""The tail of a room is turned down; the voice in it is not turned up."""

import numpy as np
from test_comb import _voice

from earshot import degrade
from earshot.engines.late import LateEngine
from earshot.testing import assert_engine_contract

RATE = 16000


def test_it_keeps_the_contract():
    assert_engine_contract(LateEngine())


def test_the_tail_after_a_word_falls_and_the_word_stays():
    x = _voice(RATE, 3.0)
    x[RATE : 2 * RATE] = 0.0
    y = degrade.reverb(x, RATE, rt60=0.6, drr_db=5.0)
    out = LateEngine().process(y, RATE)

    def change(start, stop):
        part = slice(int(start * RATE), int(stop * RATE))
        return 10 * np.log10(np.sum(out[part] ** 2) / np.sum(y[part] ** 2))

    assert change(1.05, 1.4) < -3
    assert -2 < change(0.2, 0.9) <= 0.1


def test_short_and_silent_input_is_survived():
    for x in (np.zeros(0, np.float32), np.zeros(RATE, np.float32), _voice(RATE, 0.01)):
        assert np.array_equal(LateEngine().process(x, RATE), x)
