"""WPE dereverberation: the classical baseline the research survey put first.

Weighted prediction error predicts the late reverberation from the past of
the signal and subtracts it, linearly; it cannot remove the direct path, so
it should not take speech out with the echo — the failure DeepFilterNet
showed on podcast rooms (blind pick: the damaged take beat every setting).
"""

import numpy as np
import pytest
from missing import skip_if_missing

from earshot import degrade, engines

RATE = 48000


def _engine():
    with skip_if_missing("wpe"):
        return engines.load("wpe").engine


def _speech(seconds=4.0):
    from earshot import probes

    return probes.default_material(RATE, seconds)


def test_it_keeps_the_contract():
    from earshot.testing import assert_engine_contract

    assert_engine_contract(_engine())


def test_it_is_nara_wpe_and_only_takes_less_memory():
    """The settings were measured with ``nara_wpe.wpe.wpe``. Pauses of digital silence are
    in, because the floor under the weights is one for all frequencies together."""
    with skip_if_missing("wpe"):
        from nara_wpe.wpe import wpe

    from nara_wpe.utils import stft

    from earshot.engines.wpe import dereverberate

    x = degrade.reverb(_speech(1.5), RATE, rt60=0.4).astype(float)
    x[20000:30000] = 0.0
    Y = stft(x, size=1024, shift=256).T
    theirs = wpe(Y[:, None], taps=60, delay=2, iterations=5, statistics_mode="full")[:, 0]
    ours = dereverberate(Y, 60, 2, 5)
    assert np.abs(ours - theirs).max() < 1e-6 * np.abs(Y).max()  # -120 dB


def test_it_takes_out_reverberation_not_the_voice(ears):
    """On real speech in a room with a realistic direct-to-reverberant ratio
    (room-near, +6 dB): closer to the dry original, and not further from its
    speaker. Measured on five EARS excerpts: +2.17 dB, speaker +0.024.
    WPE needs speech that starts and stops — on the steady synthetic test
    material it had nothing to predict from and moved nothing."""
    import soundfile as sf

    from earshot import metrics

    dry, rate = sf.read(ears("p008"), dtype="float32")
    wet = degrade.by_name("room-near").apply(dry, rate)
    out = _engine().process(wet, rate)
    gained = (metrics.log_spectral_distance(wet, dry, rate, 100, 8000)
              - metrics.log_spectral_distance(out, dry, rate, 100, 8000))
    assert gained > 1.0
    from earshot import speaker

    if speaker.available():
        before = float(np.dot(speaker.embed(dry, rate), speaker.embed(wet, rate)))
        after = float(np.dot(speaker.embed(dry, rate), speaker.embed(out, rate)))
        assert after >= before - 0.005


def test_dry_input_is_left_nearly_alone():
    """Not untouched — the gate is what keeps clean audio away from it."""
    dry = _speech()
    out = _engine().process(dry, RATE)
    change = 10 * np.log10(np.mean((out - dry) ** 2) / np.mean(dry**2))
    assert change < -6.0


def test_options_are_checked():
    with pytest.raises(engines.EngineError):
        engines.load("wpe:taps=lots")
