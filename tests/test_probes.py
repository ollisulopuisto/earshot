"""The bench has to be right about the easy cases before it is trusted on
the hard ones.

Passthrough is the control throughout: an engine that does nothing must
score as doing nothing. A bench that rewards it, or punishes it, is
measuring itself.
"""

import numpy as np
import pytest

from earshot import degrade, engines, probes

RATE = 48000


@pytest.fixture(scope="module")
def clean():
    return probes.default_material(RATE, 6.0)


def test_passthrough_recovers_nothing(clean):
    run = probes.run_all(engines.load("passthrough"), clean, RATE,
                         degrade.by_name("narrowband-voip"))
    assert not run.failed and not run.skipped
    # It cannot have got the missing band back, because it did not try.
    assert abs(run.value("recovery", "gained")) < 0.01
    # And it is still exactly the signal it was given, in every band.
    for name, _, _ in probes.BANDS:
        r = run.value("origin", name)
        if r == r:  # not NaN
            assert r > 0.99, name


def test_passthrough_is_deterministic_and_free(clean):
    run = probes.run_all(engines.load("passthrough"), clean, RATE,
                         degrade.by_name("clean"))
    assert run.value("stability", "overall") > 200
    assert run.value("stability", "low") > 100
    assert run.value("throughput", "realtime") > 10


def test_a_gain_stage_is_not_a_restoration(clean):
    """Turning the signal up must not look like cleaning it.

    This is the trap the cleanup probe exists to avoid: a naive
    signal-to-noise reading rewards any gain change.
    """
    run = probes.run_all(engines.load("passthrough:6"), clean, RATE,
                         degrade.by_name("hiss"))
    assert run.value("cleanup", "floor_change") == pytest.approx(6.0, abs=0.5)
    assert run.value("cleanup", "speech_change") == pytest.approx(6.0, abs=0.5)
    # Both ends moved together, so no range was gained. That is the tell.
    assert abs(run.value("cleanup", "range_gained")) < 0.5


def test_recovery_band_follows_the_damage():
    """Scoring the whole spectrum would drown the part that was removed."""
    low, high = probes._damaged_band(degrade.by_name("narrowband-voip"), RATE)
    assert low == 3400.0 and high > low
    # Damage that is not band-limiting is scored across the board.
    low, high = probes._damaged_band(degrade.by_name("hiss"), RATE)
    assert low == 100.0


def test_a_broken_engine_is_reported_not_swallowed(clean):
    class Truncates:
        name = "truncates"

        def process(self, audio, rate):
            return np.asarray(audio)[: len(audio) // 2]

    run = probes.run_all(engines.Loaded(Truncates()), clean, RATE,
                         degrade.by_name("clean"))
    assert "changed the sample count" in run.failed
    assert not run.results


def test_missing_tool_is_a_skip_with_a_reason(clean, monkeypatch):
    monkeypatch.setattr(probes, "_have", lambda tool: False)
    run = probes.run_all(engines.load("passthrough"), clean, RATE,
                         degrade.by_name("opus-16k"))
    assert run.skipped == "needs ffmpeg"


def test_preservation_measures_non_speech():
    run = probes.preservation(engines.load("passthrough"), RATE, 3.0)
    assert abs(run.value("preservation", "overall")) < 1e-6
    assert run.value("preservation", "500-2000Hz") is not None


def test_recovery_is_scored_where_a_hum_actually_lives():
    """The band the probe looks in has to be the band the damage hit.

    ``ground-loop`` puts its energy at 50 Hz and a few harmonics, and the
    default recovery band starts at 100 Hz — so the fundamental, the loudest
    part of it, was outside the measurement entirely, and the harmonics that
    were inside got diluted across 100 Hz to 16 kHz. An engine that removed
    21 to 37 dB of hum scored +0.00 dB of recovery.
    """
    from earshot import degrade, engines, probes

    rate = 48000
    low, high = probes._damaged_band(degrade.by_name("ground-loop"), rate)
    assert low < 50.0, f"band starts at {low:.0f} Hz, above the mains fundamental"
    assert high < 2000.0, f"band reaches {high:.0f} Hz and dilutes the hum away"

    clean = probes.default_material(rate, 8.0)
    run = probes.run_all(engines.load("notch:50"), clean, rate,
                         degrade.by_name("ground-loop"))
    gained = run.value("recovery", "gained")
    assert gained is not None and gained > 1.0, (
        f"a notch that removes the hum scored {gained} dB of recovery"
    )


def _voiced(seconds=6.0, f0=120.0):
    """A harmonic series with real energy at the fundamental, unlike
    `default_material`, which sits 15.6 dB down in 80-250 Hz already."""
    t = np.arange(int(seconds * RATE)) / RATE
    x = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 30))
    return (0.1 * x / np.abs(x).max()).astype(np.float32)


def test_body_sees_a_telephone_band_and_passthrough_does_not_fix_it():
    """The owner heard restorations without body; measured on the listening
    sets, phone-band damage took 80-250 Hz about 20 dB down against the
    speech band and no engine put it back. The probe has to see that, and
    must not credit an engine that only passed it through."""
    run = probes.run_all(engines.load("passthrough"), _voiced(), RATE,
                         degrade.by_name("narrowband-voip"))
    assert run.value("body", "before") < -10
    assert run.value("body", "after") == pytest.approx(run.value("body", "before"), abs=0.01)
    assert abs(run.value("body", "restored")) < 0.01


def test_body_is_a_balance_not_a_level(clean):
    """Turning up the whole signal changes no balance."""
    run = probes.run_all(engines.load("passthrough:6"), clean, RATE,
                         degrade.by_name("clean"))
    assert abs(run.value("body", "after")) < 0.1


def test_removing_non_speech_counts_as_better():
    """The owner's goal, stated 2026-10-03: for podcast production only the
    voice is wanted — noise, hum, buzz and room sound are all to go. The
    probe used to score keeping non-speech as better; it is the reverse."""
    run = probes.preservation(engines.load("passthrough"))
    overall = [r for r in run.results if r.metric == "overall"][0]
    assert overall.better == "higher"


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_each_band_filter_passes_its_band_and_only_that(rate):
    """Asked of the filters' response, not of ``butter`` a second time: that
    compared floats exactly and failed once in a full run for no reason found,
    and it would have agreed with any mistake in how ``butter`` is called."""
    from scipy import signal as _signal

    filters = probes._bands_sos(rate)
    assert len(filters) == len(probes.BANDS)
    for sos, (_, low, high) in zip(filters, probes.BANDS):
        high = min(high, 0.99 * rate / 2)
        hertz = [low / 2, low, np.sqrt(low * high), high]
        _, response = _signal.sosfreqz(sos, hertz, fs=rate)
        below, first, middle, last = 20 * np.log10(np.abs(response) + 1e-12)
        assert middle == pytest.approx(0, abs=0.1)
        assert (first, last) == pytest.approx((-3, -3), abs=0.1)
        assert below < -20


def test_bands_sos_returns_cached_object_and_survives_filtering():
    """Cached filter arrays must be reused by identity across repeated calls
    and filtering audio through them must not alter the cached coefficients.
    """
    first = probes._bands_sos(48000)
    second = probes._bands_sos(48000)
    assert first is second
    copies = [sos.copy() for sos in first]

    rng = np.random.default_rng(42)
    sig = rng.normal(size=4800).astype(np.float32)
    for sos in first:
        from scipy import signal as _signal
        _signal.sosfilt(sos, sig)

    for orig_sos, current_sos in zip(copies, probes._bands_sos(48000)):
        np.testing.assert_array_equal(orig_sos, current_sos)


# --- origin declines to answer for a band that is not there -----------------
#
# Speech-shaped noise rather than `clean`: the guard is about what a band
# holds, and this material is known to hold something in all four.

def _full_band(seconds=4.0):
    rng = np.random.default_rng(3)
    n = int(seconds * RATE)
    return (0.1 * rng.normal(0, 1, n)).astype(np.float32)


def _cut_at(hz):
    return degrade.Damage(f"cut-{hz:g}", "test: nothing above the cut",
                          ((degrade.band_limit, {"low": 0.0, "high": hz}),))


def _origin(run, band):
    return next(r for r in run.results if r.probe == "origin" and r.metric == band)


def test_origin_still_answers_where_there_is_content():
    """The guard must not swallow a real reading: full-band input, untouched,
    is the input in every band."""
    run = probes.run_all(engines.load("passthrough"), _full_band(), RATE,
                         degrade.by_name("clean"))
    for name, _, _ in probes.BANDS:
        assert run.value("origin", name) > 0.99, name


def test_origin_does_not_call_an_empty_band_filtered():
    """Cut at 12 kHz and passed through, 14-20 kHz holds nothing on either
    side. The band filter still delivers the skirt of what lies below it,
    and that used to be reported as +1.00, 'filtered'."""
    broken = degrade.band_limit(_full_band(), RATE, low=0.0, high=12000.0)
    # The thing being guarded against, stated: the old number, on this input.
    from earshot import metrics
    assert metrics.band_correlation(broken, broken, RATE, 14000.0, 20000.0) > 0.99

    run = probes.run_all(engines.load("passthrough"), _full_band(), RATE, _cut_at(12000.0))
    air = _origin(run, "air")
    assert air.value != air.value  # NaN: the report prints a dash
    assert "not measured" in air.detail
    # The band below the cut is untouched by the guard.
    assert run.value("origin", "high") > 0.99


def test_origin_still_reports_an_engine_that_fills_the_empty_band():
    """One side holding content is enough. An engine that invents 14-20 kHz
    into band-limited input is exactly what `origin` exists to expose, and a
    guard that hid it would be worse than no guard."""
    from scipy import signal

    class InventsAir:
        name = "invents-air"

        def process(self, audio, rate):
            rng = np.random.default_rng(5)
            sos = signal.butter(8, 14000.0 / (rate / 2), btype="high", output="sos")
            made = signal.sosfilt(sos, rng.normal(0, 1, len(audio)))
            # At the level the band had before the cut (0.1, as _full_band):
            # a quieter fill sits under the skirt of the band below, which
            # both signals share and which pulls the correlation up.
            return (np.asarray(audio) + 0.1 * made).astype(np.float32)

    run = probes.run_all(engines.Loaded(InventsAir()), _full_band(), RATE, _cut_at(12000.0))
    air = _origin(run, "air")
    assert "not measured" not in air.detail
    assert abs(air.value) < 0.2  # reported, and reported as not the input


def test_band_content_is_a_share_and_a_relative_level():
    from scipy import signal

    from earshot import metrics

    x = _full_band().astype(np.float64)
    sos = probes._bands_sos(RATE)[3]  # air, 14-20 kHz
    whole = float(np.std(x))
    level, share = metrics.band_content(signal.sosfilt(sos, x), whole, RATE, 14000.0, 20000.0)
    assert share > 0.8

    # Louder is not fuller: both numbers survive a gain change.
    level_loud, share_loud = metrics.band_content(
        signal.sosfilt(sos, 4.0 * x), 4.0 * whole, RATE, 14000.0, 20000.0)
    assert level_loud == pytest.approx(level, abs=1e-6)
    assert share_loud == pytest.approx(share, abs=1e-6)

    # With the band removed, what the filter delivers is its neighbour.
    cut = degrade.band_limit(x.astype(np.float32), RATE, low=0.0, high=12000.0)
    _, leaked = metrics.band_content(
        signal.sosfilt(sos, cut), float(np.std(cut)), RATE, 14000.0, 20000.0)
    assert leaked < 0.1

    # Digital silence holds nothing, and says so without dividing by zero.
    assert metrics.band_content(np.zeros(4800), 0.0, RATE, 14000.0, 20000.0) == (float("-inf"), 0.0)
