"""Numbers that ``tonematch``, ``voicetone`` and ``gate`` promise and nothing else held them to.

Each was found by breaking the line it covers (2026-12-24) and seeing every test pass.
"""

import numpy as np
import pytest

from earshot import engines, quality
from earshot.engines import gate, tonematch, voicetone

RATE = 48000


def test_smoothing_is_a_third_of_an_octave_wide():
    freqs = np.arange(1, 4001, dtype=float)
    power = np.zeros(4000)
    power[999] = 1.0  # a line at 1000 Hz
    heard_at = freqs[tonematch._smooth(freqs, power) > 0]
    assert heard_at[0] == pytest.approx(1000 / 2 ** (1 / 6), abs=2)
    assert heard_at[-1] == pytest.approx(1000 * 2 ** (1 / 6), abs=2)


def _noise(seconds=4.0):
    return np.random.default_rng(0).standard_normal(int(seconds * RATE))


def _tilted(x, below, above, db):
    spectrum = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    spectrum[(f >= below) & (f < above)] *= 10 ** (db / 20)
    return np.fft.irfft(spectrum, len(x))


def test_tonematch_holds_its_lowest_correction_below_80_hz():
    x = _noise()
    f, gain = tonematch.match_gain(x, _tilted(x, 0, 60, 30), RATE, 10000.0)
    low = 20 * np.log10(gain[f < 40])
    assert np.ptp(low) < 1e-9, "one value is held below the lowest frequency"
    assert low[0] > -1.0, "what is wrong under 60 Hz must not steer it"


def test_tonematch_corrects_from_80_hz_up():
    x = _noise()
    f, gain = tonematch.match_gain(x, _tilted(x, 0, 200, 5), RATE, 10000.0)
    assert 20 * np.log10(np.interp(110, f, gain)) == pytest.approx(-5, abs=0.7)


def test_tonematch_lets_go_half_an_octave_above_the_band():
    x = _noise()
    f, gain = tonematch.match_gain(x, _tilted(x, 5000, 24000, 4), RATE, 8000.0)
    db = 20 * np.log10(gain)
    assert np.interp(7900, f, db) == pytest.approx(-4, abs=0.6)
    assert np.interp(8000 * 2**0.25, f, db) == pytest.approx(-2, abs=0.4)
    assert np.allclose(db[f > 8000 * 2**0.5 + 10], 0)


def test_tonematch_with_no_band_to_compare_changes_nothing():
    x = _noise(1.0)
    _, gain = tonematch.match_gain(x, 3 * _tilted(x, 1000, 2000, 9), RATE, 50.0)
    assert np.all(gain == 1)


@pytest.mark.parametrize("removes_db,fires", [(-30.0, True), (-36.0, False)])
def test_the_gate_acts_when_isolation_would_take_more_than_33_db(monkeypatch, removes_db, fires):
    class Isolator:
        def process(self, x, rate, enough=None):
            return x * (1 - 10 ** (removes_db / 20))

    monkeypatch.setattr(gate, "_isolator", Isolator)
    monkeypatch.setattr(quality, "available", lambda: False)
    x = (_noise(2.0) * np.hanning(2 * RATE) * 0.1).astype(np.float32)
    said = [why for _, why in gate.findings(x, RATE) if "isolation" in why]
    assert bool(said) is fires
    if fires:
        assert "-30.0 dB" in said[0]


@pytest.mark.parametrize("sig,bak,kinds", [
    (3.0, 4.0, set()), (2.44, 4.0, {"sig"}), (3.0, 3.49, {"bak"}), (2.45, 3.50, set())])
def test_the_gate_reads_both_dnsmos_scores(monkeypatch, sig, bak, kinds):
    monkeypatch.setattr(gate, "_isolator", lambda: None)
    monkeypatch.setattr(quality, "available", lambda: True)
    monkeypatch.setattr(quality, "dnsmos", lambda x, rate: {"sig": sig, "bak": bak, "ovrl": 3.0})
    x = (_noise(2.0) * np.hanning(2 * RATE) * 0.1).astype(np.float32)
    assert {k for k, why in gate.findings(x, RATE) if "DNSMOS" in why} == kinds


def test_a_model_the_route_chose_is_not_replaced_by_a_small_repair(monkeypatch):
    """A clipped sample in a file that needs a model must not send it to declip alone."""
    monkeypatch.setattr(gate, "measured", lambda x, rate: [("band", "band ends at 4 kHz")])
    t = np.arange(RATE) / RATE
    x = np.clip(1.2 * np.sin(2 * np.pi * 200 * t), -1, 1).astype(np.float32)
    route = engines.load("route:band=passthrough,clip=declip").engine
    y = route.process(x, RATE)
    assert route.last_choice == "chain:declip+passthrough"
    assert np.array_equal(y[np.abs(x) < 0.99], x[np.abs(x) < 0.99])


def test_the_route_repairs_a_few_clipped_samples_in_a_clean_file(monkeypatch):
    monkeypatch.setattr(gate, "measured", lambda x, rate: [])
    monkeypatch.setattr(gate, "isolated", lambda x, rate: [])
    t = np.arange(RATE) / RATE
    whole = 1.2 * np.sin(2 * np.pi * 200 * t) * np.hanning(RATE)
    x = np.clip(whole, -1, 1).astype(np.float32)
    route = engines.load("route").engine
    y = route.process(x, RATE)
    assert route.last_choice == "declip"
    assert np.abs(y - whole).max() < 0.5 * np.abs(x - whole).max()


def test_moving_with_one_gain_throughout_is_the_plain_filter(monkeypatch):
    """The stretches have to add up to exactly one, first and last included."""
    gain = np.linspace(-3, 3, len(voicetone.CENTRES))
    x = _noise(23.0).astype(np.float32) * 0.1
    hop = int(voicetone.HOP_SECONDS * RATE)
    times = np.arange(hop // 2, len(x), hop)
    monkeypatch.setattr(voicetone, "moving_gains", lambda x, r: (times, np.tile(gain, (len(times), 1))))
    moved = engines.load("voicetone:moving").engine.process(x, RATE)
    assert np.allclose(moved, voicetone._filter(x, RATE, gain), atol=1e-5)


def test_speech_and_floor_are_read_in_decibels_from_the_right_frames():
    """Two seconds loud, one second 40 dB down: the level is the loud part's, the
    floor the quiet part's."""
    x = _noise(3.0) * 0.1
    x[2 * RATE :] *= 0.01
    speech, floor = voicetone.speech_and_floor(x, RATE)
    louder, _ = voicetone.speech_and_floor(10 * x, RATE)
    assert np.median(speech - floor) == pytest.approx(40, abs=3)
    assert np.allclose(louder - speech, 20, atol=0.01)
    alone, _ = voicetone.speech_and_floor(x[: 2 * RATE], RATE)
    assert np.allclose(speech, alone, atol=0.3), "the quiet part is not speech"
