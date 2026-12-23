"""deresonate: narrow peaks turned down while they stick out, the voice kept."""

import numpy as np
from scipy import signal

from earshot import engines
from earshot.testing import assert_engine_contract

RATE = 48000


def _voice(f0=120.0, seconds=4.0):
    """A pulse train through three formants: harmonics and formants are peaks too."""
    n = int(seconds * RATE)
    phase = np.cumsum(f0 * (1 + 0.05 * np.sin(2 * np.pi * 0.7 * np.arange(n) / RATE))) / RATE
    x = np.diff(np.floor(phase), prepend=0).astype(float)
    x += 0.002 * np.random.default_rng(1).standard_normal(n)
    out = np.zeros(n)
    for centre, width, level in ((600, 120, 1.0), (1400, 160, 0.5), (2600, 250, 0.3), (4500, 900, 0.2)):
        b, a = signal.iirpeak(centre, centre / width, fs=RATE)
        out += level * signal.lfilter(b, a, x)
    return (0.1 * out / np.abs(out).max()).astype(np.float32)


# 24 dB because 3.3 kHz is a valley between two formants here: less only fills it.
def _ring(x, centre=3300.0, gain_db=24.0, q=12.0):
    b, a = signal.iirpeak(centre, q, fs=RATE)
    return (x + (10 ** (gain_db / 20) - 1) * signal.lfilter(b, a, x)).astype(np.float32)


def _level(x, low, high):
    f, p = signal.welch(x, RATE, nperseg=8192)
    return 10 * np.log10(p[(f >= low) & (f < high)].sum())


def test_contract():
    assert_engine_contract(engines.load("deresonate").engine)


def test_a_ringing_peak_comes_down_and_its_surroundings_stay():
    """Against the same voice without the ring, because the voice's own formants
    are turned down too: 2 to 3 dB on this one."""
    engine, clean = engines.load("deresonate").engine, _voice()
    ringing = _ring(clean)

    def cut(x, low, high):
        return _level(x, low, high) - _level(engine.process(x, RATE), low, high)

    assert cut(ringing, 3150, 3450) - cut(clean, 3150, 3450) > 1.0
    assert cut(ringing, 1000, 2000) - cut(clean, 1000, 2000) < 0.5
    assert cut(clean, 1000, 3000) < 3.5


def test_harmonics_of_a_low_and_a_high_voice_are_not_resonances():
    for f0 in (100.0, 230.0):
        x = _voice(f0)
        y = engines.load("deresonate").engine.process(x, RATE)
        assert abs(_level(y, 300, 6000) - _level(x, 300, 6000)) < 1.0


def test_it_only_ever_turns_down():
    x = _ring(_voice())
    y = engines.load("deresonate").engine.process(x, RATE)
    fx, fy = (np.abs(signal.stft(a, RATE, nperseg=4096)[2]).mean(axis=1) for a in (x, y))
    assert (20 * np.log10((fy + 1e-9) / (fx + 1e-9))).max() < 0.5


def test_quiet_and_loud_are_treated_alike():
    engine, x = engines.load("deresonate").engine, _ring(_voice())
    np.testing.assert_allclose(engine.process(0.01 * x, RATE), 0.01 * engine.process(x, RATE), atol=1e-5)
