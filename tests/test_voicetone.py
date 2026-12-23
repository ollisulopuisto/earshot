"""voicetone: a microphone's colour pulled part of the way to an average voice.

The owner preferred dxRevive on his own microphone (2026-12-23), where it moved
tone by up to 10 dB and every engine here by under 1. These tests hold what that
correction must not do as much as what it must.
"""

import numpy as np
import pytest
from scipy import signal

from earshot import engines
from earshot.engines import voicetone
from earshot.testing import assert_engine_contract

RATE = 48000


def _shaped(extra_db=None, seconds=8.0, floor=0.0, seed=3):
    """Noise bursts with the average voice's spectrum, plus ``extra_db`` per band."""
    n = int(seconds * RATE)
    rng = np.random.default_rng(seed)
    target = voicetone.TARGET_DB + (0 if extra_db is None else extra_db)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.fft.rfftfreq(n, 1 / RATE), 1.0)
    spectrum *= 10 ** (np.interp(np.log2(f), np.log2(voicetone.CENTRES), target) / 20)
    x = np.fft.irfft(spectrum, n)
    # Loudness that swells and dies like syllables, with digital silence between.
    x *= np.maximum(np.sin(2 * np.pi * 1.0 * np.arange(n) / RATE) + 0.3, 0) ** 2
    x = 0.05 * x / x.std()
    return (x + floor * rng.standard_normal(n)).astype(np.float32)


def _change(x, y):
    """Band change in dB, relative to 300-3000 Hz."""
    def bands(a):
        f, p = signal.welch(a, RATE, nperseg=8192)
        r = 2 ** (1 / 6)
        c = 10 * np.log10([p[(f >= k / r) & (f < k * r)].mean() for k in voicetone.CENTRES])
        return c - c[voicetone.SPEECH].mean()
    return bands(y) - bands(x)


def test_contract():
    assert_engine_contract(engines.load("voicetone").engine)


def test_an_average_voice_is_left_alone():
    x = _shaped()
    y = engines.load("voicetone").engine.process(x, RATE)
    assert np.abs(_change(x, y)[2:-2]).max() < 1.0


def test_a_dull_boxy_microphone_is_pulled_towards_the_average():
    c = voicetone.CENTRES
    colour = np.where(c > 3000, -8.0, 0.0) + np.where((c > 450) & (c < 1100), 5.0, 0.0)
    x = _shaped(colour)
    change = _change(x, engines.load("voicetone").engine.process(x, RATE))
    assert change[(c > 4500) & (c < 12000)].mean() > 1.5
    assert change[(c > 450) & (c < 1100)].mean() < -1.0
    assert np.abs(change).max() <= voicetone.LIMIT_DB + 1.0


def test_a_missing_band_is_not_turned_up():
    x = _shaped()
    sos = signal.butter(10, 7500, fs=RATE, output="sos")
    call = signal.sosfiltfilt(sos, x).astype(np.float32)
    y = engines.load("voicetone").engine.process(call, RATE)
    # Further up the filter leaves only rounding noise, and a ratio of that says nothing.
    above = (voicetone.CENTRES > 9000) & (voicetone.CENTRES < 14000)
    assert _change(call, y)[above].max() < 1.0


def test_noise_is_not_turned_up_where_it_covers_the_voice():
    dull = np.where(voicetone.CENTRES > 3000, -10.0, 0.0)
    noisy = _shaped(dull, floor=0.004)
    clean = _shaped(dull)
    engine = engines.load("voicetone").engine
    top = voicetone.CENTRES > 9000
    assert _change(clean, engine.process(clean, RATE))[top].mean() > 1.0
    assert _change(noisy, engine.process(noisy, RATE))[top].max() < 1.0


@pytest.mark.parametrize("rate", [16000, 44100])
def test_other_rates_keep_the_length(rate):
    x = _shaped()[: rate * 3 + 11]
    y = engines.load("voicetone").engine.process(x, rate)
    assert len(y) == len(x) and np.isfinite(y).all()


def test_a_long_file_is_measured_in_pieces_with_the_same_answer(monkeypatch):
    x = _shaped(np.where(voicetone.CENTRES > 3000, -8.0, 0.0), seconds=20)
    whole = voicetone.gain_db(x, RATE)
    monkeypatch.setattr(voicetone, "PIECE_SECONDS", 3)
    np.testing.assert_allclose(voicetone.gain_db(x, RATE), whole, atol=0.3)


def test_a_measured_take_sets_the_gain_for_a_short_clip(tmp_path):
    import soundfile as sf

    take = _shaped(np.where(voicetone.CENTRES > 3000, -8.0, 0.0), seconds=20)
    sf.write(tmp_path / "take.wav", take, RATE, subtype="FLOAT")
    engine = engines.load(f"voicetone:{tmp_path / 'take.wav'}").engine
    np.testing.assert_allclose(engine.gain, voicetone.gain_db(take, RATE), atol=0.01)
    assert len(engine.process(take[:RATE], RATE)) == RATE
    with pytest.raises(engines.EngineError):
        engines.load("voicetone:/no/such/take.wav")


def test_moving_follows_a_speaker_who_turns_away():
    c = voicetone.CENTRES
    near, away = _shaped(seconds=40), _shaped(np.where(c > 3000, -12.0, 0.0), seconds=40, seed=4)
    x = np.concatenate([near, away])
    y = engines.load("voicetone:moving").engine.process(x, RATE)
    top = (c > 4500) & (c < 11000)
    first, last = slice(5 * RATE, 30 * RATE), slice(50 * RATE, 75 * RATE)
    assert abs(_change(x[first], y[first])[top].mean()) < 1.0
    assert _change(x[last], y[last])[top].mean() > 1.5


def test_moving_ignores_another_voice_leaking_in():
    """Between the speaker's turns a microphone holds someone else, far away and
    dull. That must not set the correction for anyone."""
    c = voicetone.CENTRES
    own = _shaped(seconds=30)
    leak = 0.02 * _shaped(np.where(c > 3000, -12.0, 0.0), seconds=30, seed=4)
    x = np.concatenate([own, leak, own])
    gains = voicetone.moving_gains(x, RATE)[1]
    assert np.abs(gains[:, (c > 4500) & (c < 11000)]).max() < 1.0


def test_moving_keeps_the_contract():
    assert_engine_contract(engines.load("voicetone:moving").engine)
