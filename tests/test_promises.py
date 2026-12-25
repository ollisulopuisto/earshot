"""Limits, levels and frequencies that the code promises in words.

Written after breaking the source on purpose, one operator or constant at a time,
and finding that nothing failed (2026-12-23). Each test names the break it stops.
"""

import time

import numpy as np
import pytest
from scipy import signal

from earshot import degrade, engines, metrics, probes
from earshot.engines import (
    chain,
    declick,
    deresonate,
    gate,
    keepzero,
    plosive,
    tonematch,
)
from earshot.engines.fillgaps import FillGapsEngine

RATE = 48000


class Stub:
    """An engine that does what it is given."""

    name = "stub"

    def __init__(self, does):
        self.does = does

    def process(self, audio, rate):
        return np.asarray(self.does(np.asarray(audio, dtype=np.float32)), dtype=np.float32)


def _noise(seconds=4.0, seed=5):
    x = np.random.default_rng(seed).standard_normal(int(seconds * RATE))
    return (0.05 * signal.lfilter([1.0], [1.0, -0.9], x)).astype(np.float32)


def _tone(hertz, db, seconds=4.0):
    return 10 ** (db / 20) * np.sin(2 * np.pi * hertz * np.arange(int(seconds * RATE)) / RATE)


def _level(x, low, high):
    f, p = signal.welch(np.asarray(x, dtype=np.float64), RATE, nperseg=RATE)
    return 10 * np.log10(p[(f >= low) & (f <= high)].sum() + 1e-30)


def _shelf(x, db, low, high):
    spectrum, f = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / RATE)
    spectrum[(f >= low) & (f <= high)] *= 10 ** (db / 20)
    return np.fft.irfft(spectrum, len(x))


# --- tonematch: LIMIT_DB x 3 went unnoticed

@pytest.mark.parametrize(("inner_db", "expected"), [(-3, 3), (-20, 6), (20, -6)])
def test_tonematch_corrects_fully_up_to_six_decibels_and_no_further(inner_db, expected):
    inner = Stub(lambda x: _shelf(x, inner_db, 4000, 9000))
    x = _noise()
    made = inner.process(x, RATE)
    out = tonematch.ToneMatchEngine(inner).process(x, RATE)
    moved = _level(out, 5000, 8000) - _level(made, 5000, 8000)
    assert moved == pytest.approx(expected, abs=0.3)


def test_tonematch_returns_what_it_cannot_compare():
    silent = Stub(np.zeros_like)
    assert not tonematch.ToneMatchEngine(silent).process(_noise(1.0), RATE).any()
    louder = Stub(lambda x: 2 * x)
    short = _noise(0.05)
    np.testing.assert_array_equal(tonematch.ToneMatchEngine(louder).process(short, RATE), 2 * short)


# --- metrics.body: "10 * log10" became "10 / log10"

@pytest.mark.parametrize("db", [-20.0, -6.0, 6.0])
def test_body_reads_in_decibels(db):
    assert metrics.body(_tone(150, db) + _tone(1000, 0), RATE) == pytest.approx(db, abs=0.1)


# --- degrade.mains: "k * mains_hz" became "k / mains_hz"

@pytest.mark.parametrize("mains_hz", [50.0, 60.0])
def test_mains_lands_on_its_harmonics_at_the_levels_it_states(mains_hz):
    x = _noise()
    hum = degrade.mains(x, RATE, mains_hz=mains_hz, level_db=-20, harmonics=4,
                        slope_db=-6, drift_hz=0.0) - x
    levels = [_level(hum, k * mains_hz - 3, k * mains_hz + 3) for k in range(1, 5)]
    assert levels[1] - levels[0] == pytest.approx(-6, abs=0.2)
    assert levels[3] - levels[0] == pytest.approx(-12, abs=0.2)
    assert _level(hum, 4 * mains_hz + 10, 20000) < levels[0] - 60


def test_a_mains_harmonic_too_high_for_the_rate_is_left_out():
    x = _noise()[:: 6]  # 8 kHz: half the rate is 4 kHz, and nine tenths of it 3.6
    hum = degrade.mains(x, 8000, mains_hz=1000.0, harmonics=8, slope_db=0.0, drift_hz=0.0) - x
    f, p = signal.welch(hum, 8000, nperseg=8000)
    present = [k for k in range(1, 5) if p[(f > k * 1000 - 5) & (f < k * 1000 + 5)].sum() > 1e-3 * p.sum()]
    assert present == [1, 2, 3]


# --- probes.preservation: the octave windows could be moved, and better was reversed

def test_preservation_says_which_octaves_went_and_that_it_is_good():
    sos = signal.butter(10, 2000, fs=RATE, output="sos")
    run = probes.preservation(engines.Loaded(Stub(lambda x: signal.sosfiltfilt(sos, x))))
    value = {r.metric: r.value for r in run.results}
    assert abs(value["100-500Hz"]) < 0.5
    assert abs(value["500-2000Hz"]) < 3
    assert value["2000-6000Hz"] > 5
    assert value["6000-16000Hz"] > 40
    # Only voices are wanted (the owner, 2026-10-03), in every octave.
    assert {r.better for r in run.results} == {"higher"}


# --- deresonate: the lower edge of its range could be moved

def test_deresonate_works_between_its_two_edges_only():
    x = _noise()
    engine = deresonate.DeresonateEngine()

    def cut(hertz):
        ringing = (x + _tone(hertz, -20)).astype(np.float32)
        return _level(ringing, hertz - 20, hertz + 20) - _level(
            engine.process(ringing, RATE), hertz - 20, hertz + 20)

    assert cut(3000) > 4
    assert abs(cut(300)) < 0.2
    assert abs(cut(15000)) < 0.2


def test_deresonate_never_cuts_deeper_than_it_was_told():
    ringing = (_noise() + _tone(3000, 0)).astype(np.float32)
    for limit in (3.0, 8.0):
        out = deresonate.DeresonateEngine(limit).process(ringing, RATE)
        cut = _level(ringing, 2990, 3010) - _level(out, 2990, 3010)
        assert cut == pytest.approx(limit, abs=0.3)


# --- declick: ALONE x 3 went unnoticed, because every test tick was loud

def test_declick_hears_a_tick_a_little_above_the_noise():
    x = _noise()
    beside = np.median(declick._error(x.astype(np.float64), RATE))
    places = np.arange(1, 7) * RATE // 2
    found = {}
    for times in (3, 60):  # the largest error nearby is about four medians
        y = x.astype(np.float64)
        y[places] += times * beside
        found[times] = len(declick.ticks(y, RATE))
    assert found == {3: 0, 60: 6}


# --- keepzero: its fade could be any length

def test_keepzero_fades_over_five_milliseconds_and_no_further():
    x = np.full(RATE, 0.25, np.float32)
    x[20000:30000] = 0
    out = keepzero.KeepZeroEngine(engines.Loaded(Stub(lambda a: np.full_like(a, 0.5)))).process(x, RATE)
    fade = 240
    assert not out[20000:30000].any()
    assert (out[: 20000 - fade] == 0.5).all()
    assert (out[30000 + fade :] == 0.5).all()
    assert out[20000 - fade // 2] == pytest.approx(0.25, abs=0.01)
    assert out[30000 + fade // 2] == pytest.approx(0.25, abs=0.01)
    assert (np.diff(out[20000 - fade : 20000]) <= 0).all()


# --- fillgaps:hidden: exact and hidden gaps in one file were never tried

def test_exact_and_hidden_gaps_in_one_file_are_each_filled_once():
    t = np.arange(2 * RATE) / RATE
    phase = 2 * np.pi * (140 * t + 5 * t**2)
    x = 0.2 * sum(np.sin(k * phase + k * k) / k for k in range(1, 12))
    x = (x + 0.01 * np.random.default_rng(0).normal(size=len(t))).astype(np.float32)
    y = x.copy()
    y[30000:31920] = 0.0
    y[60000:61920] = 1e-4 * np.random.default_rng(1).standard_normal(1920)
    engine = FillGapsEngine(hidden=True)
    out = engine.process(y, RATE)
    assert engine.filled == 2
    for hole in (slice(30000, 31920), slice(60000, 61920)):
        assert np.sum((out[hole] - x[hole]) ** 2) < 0.25 * np.sum(x[hole] ** 2)


# --- chain: a chain of one was accepted

def test_a_chain_needs_two_stages():
    with pytest.raises(engines.EngineError):
        engines.load("chain:passthrough")
    assert isinstance(engines.load("chain:passthrough+passthrough").engine, chain.ChainEngine)


# --- the measuring tools: levels, slopes and speed against a known answer

def test_suppression_and_tilt_read_what_was_put_in():
    x = np.random.default_rng(2).standard_normal(4 * RATE)
    assert metrics.suppression(x, 0.1 * x) == pytest.approx(20, abs=1e-6)
    spectrum, f = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1 / RATE)
    for per_octave in (-6.0, 3.0):
        slope = (np.maximum(f, 20) / 1000) ** (per_octave / (20 * np.log10(2)))
        tilted = np.fft.irfft(spectrum * slope, len(x))
        assert metrics.spectral_tilt(tilted, RATE) == pytest.approx(per_octave, abs=0.1)


def test_throughput_is_seconds_of_audio_per_second():
    def slow(x):
        time.sleep(0.1)
        return x

    run = probes.throughput(engines.Loaded(Stub(slow)), RATE, seconds=2.0)
    value = {r.metric: r.value for r in run.results}
    # A loaded machine only makes it slower, so the lower side is left wide.
    assert 5 < value["realtime"] <= 20
    assert value["cores"] < 0.9  # asleep, not working


# --- the recipes: where the damage lands

def test_hum_sits_on_multiples_of_the_mains():
    x = _noise()
    hum = degrade.hum(x, RATE, mains_hz=60.0, level_db=-20.0, harmonics=3) - x
    f, p = signal.welch(hum, RATE, nperseg=RATE)
    near = sum(p[(f > k * 60 - 4) & (f < k * 60 + 4)].sum() for k in (1, 2, 3))
    assert near > 0.99 * p.sum()
    assert all(p[(f > k * 60 - 4) & (f < k * 60 + 4)].sum() > 0.01 * p.sum() for k in (1, 2, 3))


def _words():
    """Three words with half a second of quiet before each."""
    x = 1e-4 * _noise(3.0) / 0.05
    starts = [int((0.5 + k) * RATE) for k in range(3)]
    for start in starts:
        x[start : start + RATE // 2] += _noise(0.5, seed=start)
    return x.astype(np.float32), starts


def test_a_plosive_is_low_and_lands_on_the_start_of_a_word():
    x, starts = _words()
    pop = degrade.plosive(x, RATE, per_minute=60.0) - x
    assert _level(pop, 0, 150) - _level(pop, 300, 20000) > 20
    began = [start for start in starts if np.abs(pop[start - 1200 : start + 9600]).max() > 0.01]
    assert began == starts
    for start in starts:
        assert np.abs(pop[start - 9600 : start - 1200]).max() < 1e-3


def test_the_gate_holds_through_a_pause_inside_a_word():
    x, (start, *_) = _words()
    middle = start + RATE // 4
    x[middle : middle + int(0.05 * RATE)] *= 1e-3  # 50 ms, and it holds for 80
    y = degrade.gate(x, RATE, release_ms=1.0)
    np.testing.assert_array_equal(y[start + 480 : start + RATE // 2 - 480],
                                  x[start + 480 : start + RATE // 2 - 480])
    assert not y[start - RATE // 4 : start - RATE // 8].any()


def test_deplosive_says_when():
    x, (_, start, _) = _words()
    t = np.arange(int(0.2 * RATE)) / RATE
    x[start : start + len(t)] += (0.5 * np.exp(-t / 0.04) * np.sin(2 * np.pi * 45 * t)).astype(np.float32)
    engine = plosive.DeplosiveEngine()
    engine.process(x, RATE)
    ((first, last),) = engine.events
    # Early by up to 80 ms: the band filter runs both ways, so a loud pop reaches back.
    assert start / RATE - 0.08 < first < start / RATE + 0.01
    assert start / RATE + 0.05 < last < start / RATE + 0.4


def test_deplosive_is_not_told_of_a_pop_in_the_file_beside_it(monkeypatch):
    """`restore` hands several files to one engine at once. Here a file with a pop
    is done in the middle of one with a bump too small to be a pop, which has to
    come back bit for bit, as it does alone."""
    t = np.arange(int(0.2 * RATE)) / RATE
    burst = np.exp(-t / 0.04) * np.sin(2 * np.pi * 45 * t)
    small, loud = (probes.default_material(RATE, 3.0) for _ in range(2))
    small[RATE : RATE + len(t)] += (0.006 * burst).astype(np.float32)
    loud[RATE : RATE + len(t)] += (0.5 * burst).astype(np.float32)
    engine, whole = plosive.DeplosiveEngine(), plosive._levels
    np.testing.assert_array_equal(engine.process(small, RATE), small)

    def interrupted(*args):
        monkeypatch.setattr(plosive, "_levels", whole)  # once
        engine.process(loud, RATE)
        assert engine.events
        return whole(*args)

    monkeypatch.setattr(plosive, "_levels", interrupted)
    np.testing.assert_array_equal(engine.process(small, RATE), small)
    assert engine.events == []


# --- the gate: lost packets against gated pauses, where the majority decides

@pytest.mark.parametrize(("in_speech", "in_pauses", "expected"), [(3, 1, "gap"), (1, 3, "zero")])
def test_the_kind_of_silence_is_decided_by_where_most_of_it_is(
        monkeypatch, in_speech, in_pauses, expected):
    from earshot import quality

    monkeypatch.setattr(quality, "available", lambda: False)
    monkeypatch.setattr(gate, "_isolator", lambda: None)
    t = np.arange(8 * RATE) / RATE
    x = 0.1 * sum(np.sin(2 * np.pi * 130 * k * t) / k**2 for k in range(1, 120))
    x = (x * np.where(t % 1 < 0.7, 1.0, 1e-4)).astype(np.float32)
    for second in range(8):
        for n in range(in_speech):
            at = int((second + 0.1 + 0.15 * n) * RATE)
            x[at : at + 960] = 0.0
        x[int((second + 0.8) * RATE) :][: 960 * in_pauses] = 0.0
    kinds = {kind for kind, _ in gate.findings(x, RATE)}
    assert kinds & {"gap", "zero"} == ({"gap"} if expected == "gap" else {"gap", "zero"})
