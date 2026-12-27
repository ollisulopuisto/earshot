"""keepvoice: a model that rebuilds speech may not delete a sound its input still had.

Found 2026-12-25 on a whole 56-minute call: Sidon, handed a minute that RE-USE had
already cleaned, left out twelve short "mm" replies that RE-USE had kept. One was still
missing two days later, and the owner's blind pick for the worst of three.
"""

import numpy as np
import pytest

from earshot import engines, ready, testing
from earshot.engines import keepvoice, route
from earshot.engines.chain import ChainEngine

RATE = 48000


def _tone(seconds, hz, level):
    t = np.arange(int(seconds * RATE)) / RATE
    wave = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 8))
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.03)
    return (level * fade * wave / np.sqrt(np.mean(wave**2))).astype(np.float32)


def _call(reply=0.05):
    """Ten seconds: speech, silence, one short reply, silence, speech."""
    x = np.zeros(10 * RATE, dtype=np.float32)
    for start, hz in ((0.5, 120), (1.6, 140), (7.0, 130), (8.2, 110)):
        s = int(start * RATE)
        x[s:s + RATE] += _tone(1.0, hz, 0.1)
    s = int(REPLY[0] * RATE)
    x[s:s + int(0.25 * RATE)] += _tone(0.25, 100, reply)
    return x


REPLY = (4.5, 4.75)


class _Model:
    """Returns the speech changed a little, and nothing at all in ``without``."""
    name = "model"

    def __init__(self, *without, gain=0.9):
        self.without, self.gain = without, gain

    def process(self, audio, rate):
        y = np.asarray(audio, dtype=np.float32) * self.gain
        for a, b in self.without:
            y[int(a * rate):int(b * rate)] = 0
        return y


def _wrapped(model):
    return keepvoice.KeepVoiceEngine(engines.Loaded(model))


def _part(x, a, b):
    return x[int(a * RATE):int(b * RATE)]


def test_a_reply_the_model_left_out_comes_back_as_it_was():
    x = _call()
    y = _wrapped(_Model((4.3, 5.0))).process(x, RATE)
    assert np.array_equal(_part(y, *REPLY), _part(x, *REPLY))


def test_the_rest_is_the_models_own_output_to_the_bit():
    x, model = _call(), _Model((4.3, 5.0))
    y, plain = _wrapped(model).process(x, RATE), model.process(x, RATE)
    for a, b in ((0, 4.3), (5.0, 10)):
        assert np.array_equal(_part(y, a, b), _part(plain, a, b))


def test_a_model_that_leaves_nothing_out_is_not_touched():
    x, model = _call(), _Model()
    assert np.array_equal(_wrapped(model).process(x, RATE), model.process(x, RATE))


def test_a_reply_comes_back_when_it_was_the_only_sound_there():
    x = np.zeros(60 * RATE, dtype=np.float32)
    x[30 * RATE:30 * RATE + RATE] = _tone(1.0, 100, 0.05)
    y = _wrapped(_Model((29, 32))).process(x, RATE)
    assert np.array_equal(_part(y, 30, 31), _part(x, 30, 31))


def test_a_model_that_only_turns_everything_down_leaves_nothing_out():
    x, model = _call(), _Model(gain=0.6)
    assert np.array_equal(_wrapped(model).process(x, RATE), model.process(x, RATE))


def test_quiet_noise_the_model_removed_stays_removed():
    noise = np.random.default_rng(3).normal(0, 0.0015, 10 * RATE).astype(np.float32)
    x = _call(reply=0) + noise
    y = _wrapped(_Model((2.8, 6.9))).process(x, RATE)
    assert np.abs(_part(y, 2.9, 6.8)).max() == 0


def test_a_click_the_model_removed_stays_removed():
    x = _call(reply=0)
    x[5 * RATE:5 * RATE + 200] = 0.5
    y = _wrapped(_Model((2.8, 6.9))).process(x, RATE)
    assert np.abs(_part(y, 2.9, 6.8)).max() == 0


def test_the_joins_do_not_click():
    x = _call()
    y = _wrapped(_Model((4.3, 5.0))).process(x, RATE)
    assert np.abs(np.diff(_part(y, 4.2, 5.1))).max() <= 1.05 * np.abs(np.diff(_part(x, 4.2, 5.1))).max()


@pytest.mark.parametrize("audio", [np.zeros(0), np.zeros(5), np.zeros(RATE), np.full(7, 0.3)])
def test_silence_and_scraps_pass(audio):
    x = audio.astype(np.float32)
    assert len(_wrapped(_Model()).process(x, RATE)) == len(x)


def test_a_sound_the_recording_never_had_stays_out():
    """RE-USE can answer silence with a murmur; Sidon is right to leave that out."""
    cleaned = _call()
    engine = _wrapped(_Model((4.3, 5.0)))
    assert np.abs(_part(engine.process(cleaned, RATE, _call(reply=0)), 4.31, 4.99)).max() == 0
    # Quieter in the recording than after the first model, as a real one was, but there.
    y = engine.process(cleaned, RATE, _call(reply=0.02))
    assert np.array_equal(_part(y, *REPLY), _part(cleaned, *REPLY))


@pytest.mark.parametrize("had", [True, False])
def test_a_chain_lets_it_hear_the_recording(had):
    class First:
        name = "first"

        def process(self, audio, rate):
            return _call()

    chain = ChainEngine([engines.Loaded(First()), engines.Loaded(_wrapped(_Model((4.3, 5.0))))])
    y = chain.process(_call(reply=0.05 if had else 0), RATE)
    assert (np.abs(_part(y, 4.55, 4.7)).max() > 0) == had


def test_it_keeps_the_contract():
    testing.assert_engine_contract(engines.load("keepvoice:passthrough").engine)


def test_it_needs_an_engine_to_wrap():
    with pytest.raises(engines.EngineError, match="wraps an engine"):
        engines.load("keepvoice")


def test_route_does_not_let_sidon_delete_what_re_use_kept():
    assert route.PICKED_ROUTE["band"] == "chain:reuse:laughter+keepvoice:sidon:cpp"


def test_a_host_is_told_what_the_wrapped_engine_needs():
    assert ready.needs("keepvoice:sidon:cpp") == ready.needs("sidon:cpp")._replace(
        engines=("sidon:cpp",))
