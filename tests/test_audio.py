"""Changing the rate and the length, which every model's wiring rests on."""

import numpy as np
import pytest
from scipy import signal

from earshot.audio import fit_length, resample

NOISE = np.random.default_rng(1).standard_normal(4410).astype(np.float32)


@pytest.mark.parametrize(("source", "target", "up", "down"), [
    (48000, 16000, 1, 3), (16000, 48000, 3, 1), (44100, 16000, 160, 441), (44100, 48000, 160, 147)])
@pytest.mark.parametrize("kind", [np.float32, np.float64])
def test_resample_goes_to_the_rate_asked_for_in_the_precision_given(source, target, up, down, kind):
    x = NOISE.astype(kind)
    y = resample(x, source, target)
    assert y.dtype == kind
    np.testing.assert_array_equal(y, signal.resample_poly(x, up, down))


def test_the_same_rate_gives_a_copy():
    """A model may write in what it is handed; that must not be the caller's recording."""
    y = resample(NOISE, 48000, 48000)
    np.testing.assert_array_equal(y, NOISE)
    assert not np.shares_memory(y, NOISE)


def test_only_the_tail_gives_way_to_the_length():
    np.testing.assert_array_equal(fit_length(NOISE, 100), NOISE[:100])
    np.testing.assert_array_equal(fit_length(NOISE, len(NOISE)), NOISE)
    longer = fit_length(NOISE, len(NOISE) + 5)
    np.testing.assert_array_equal(longer[:-5], NOISE)
    assert longer.dtype == np.float32 and not longer[-5:].any()
