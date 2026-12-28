"""The models on real speech: whatever they rebuild has to stay where it was.

``assert_engine_contract`` checks this on a synthetic voice, which MossFormer2 and
DPDFNet remove as noise, so for them it can only be answered here.
"""

import numpy as np
import pytest
import soundfile as sf
from missing import skip_if_missing

from earshot import engines
from earshot.testing import assert_aligned

RATE = 48000


@pytest.fixture
def speech(ears):
    x, rate = sf.read(ears("p008"), dtype="float32", frames=5 * RATE)
    assert rate == RATE
    return x


@pytest.mark.parametrize("spec", [
    "dpdfnet", "dpdfnet-small", "mossformer2", "wpe", "lavasr", "reuse", "reuse:laughter", "reuse:laughter:24000", "sidon",
    "sidon:cpp", "tonematch:sidon", "unipase"])
def test_a_model_leaves_speech_where_it_was(spec, speech):
    with skip_if_missing(spec):
        engine = engines.load(spec).engine
    assert_aligned(engine, RATE, speech)


def test_an_engine_that_removes_the_speech_does_not_pass(speech):
    class Mute:
        name = "mute"

        def process(self, audio, rate):
            return np.zeros_like(audio)

    with pytest.raises(AssertionError, match="nothing that can be lined up"):
        assert_aligned(Mute(), RATE, speech)
