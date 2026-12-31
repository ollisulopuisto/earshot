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


def _three_replies():
    """Thirty seconds: speech, and three short replies with quiet around each."""
    x = np.zeros(30 * RATE, dtype=np.float32)
    for start, hz in ((0.5, 120), (1.6, 140), (26.0, 130), (27.2, 110)):
        s = int(start * RATE)
        x[s:s + RATE] += _tone(1.0, hz, 0.1)
    for at in (5.0, 12.0, 20.0):
        s = int(at * RATE)
        x[s:s + int(0.25 * RATE)] += _tone(0.25, 100, 0.05)
    return x


def test_the_recording_is_levelled_once_however_many_sounds_come_back(monkeypatch):
    """The stage runs on every chunk of a call, so its work must not grow with the
    sounds in that chunk. Until 2026-12-28 each sound squared the whole recording
    again for its beside windows, and the speech gain levelled the recording and the
    model's output a second time: eight passes here for three sounds."""
    passes, levels = [], keepvoice._levels

    def counted(x, hop, n):
        passes.append(len(x))
        return levels(x, hop, n)

    monkeypatch.setattr(keepvoice, "_levels", counted)
    recording = _three_replies()
    engine = _wrapped(_Model((4.3, 5.3), (11.3, 12.3), (19.3, 20.3)))
    out = engine.process(recording, RATE, recording)
    for at in (5.0, 12.0, 20.0):
        assert np.array_equal(_part(out, at, at + 0.25), _part(recording, at, at + 0.25)), at
    assert len(passes) == 3, passes  # the model's input, its output, and the recording


def test_a_sound_the_recording_never_had_stays_out():
    """RE-USE can answer silence with a murmur; Sidon is right to leave that out."""
    cleaned = _call()
    engine = _wrapped(_Model((4.3, 5.0)))
    assert np.abs(_part(engine.process(cleaned, RATE, _call(reply=0)), 4.31, 4.99)).max() == 0
    # Quieter in the recording than after the first model, as a real one was, but there.
    y = engine.process(cleaned, RATE, _call(reply=0.02))
    assert np.abs(_part(y, *REPLY)).max() > 0.02


def _with_knock():
    x = _call(reply=0)
    knock = np.random.default_rng(5).normal(0, 0.05, int(0.5 * RATE)).astype(np.float32)
    x[int(4.5 * RATE):int(5.0 * RATE)] += knock * np.hanning(len(knock)).astype(np.float32)
    return x


@pytest.mark.parametrize(("keep", "back"), [("all", True), ("voices", False), ("none", False)])
def test_a_noise_the_recording_had_is_for_the_user_to_decide(keep, back):
    """"By default let's err on the side of keeping stuff in and let the user adjust a
    knob for that" (the owner, 2026-12-27), after a check for voices dropped a chuckle."""
    x = _with_knock()
    engine = keepvoice.KeepVoiceEngine(engines.Loaded(_Model((4.3, 5.2))), keep)
    assert (np.abs(_part(engine.process(x, RATE, x), 4.6, 4.9)).max() > 0) == back


@pytest.mark.parametrize(("keep", "back"), [("all", True), ("voices", True), ("none", False)])
def test_a_reply_goes_only_when_the_user_asks_for_that(keep, back):
    x = _call()
    engine = keepvoice.KeepVoiceEngine(engines.Loaded(_Model((4.3, 5.0))), keep)
    assert (np.abs(_part(engine.process(x, RATE, x), *REPLY)).max() > 0) == back


@pytest.mark.parametrize("keep", ["voices", "none"])
def test_a_lone_sound_is_the_recordings_own_or_silence(keep):
    """Sidon left a trace of a noise, 30 dB down and unrecognisable. The owner: silence or
    the original sound, an alteration like that is the worst choice (2026-12-27)."""
    x = _with_knock()

    class Trace(_Model):
        def process(self, audio, rate):
            y = super().process(audio, rate)
            y[int(4.3 * rate):int(5.2 * rate)] = 0.03 * np.asarray(audio)[int(4.3 * rate):int(5.2 * rate)]
            return y

    plain = Trace().process(x, RATE)
    y = keepvoice.KeepVoiceEngine(engines.Loaded(Trace()), keep).process(x, RATE, x)
    assert np.abs(_part(plain, 4.6, 4.9)).max() > 0 and np.abs(_part(y, 4.6, 4.9)).max() == 0
    assert np.array_equal(_part(y, 0, 4.3), _part(plain, 0, 4.3))
    assert np.array_equal(_part(y, 5.2, 10), _part(plain, 5.2, 10))


def test_what_may_be_a_voice_is_kept_unless_asked():
    """The owner wanted none of the three noises in, heard blind (2026-12-27)."""
    assert engines.load("keepvoice:passthrough").engine.keep == "voices"
    assert _wrapped(_Model()).keep == "voices"
    assert engines.load("keepvoice:all:passthrough").engine.keep == "all"
    with pytest.raises(engines.EngineError, match="wraps an engine"):
        engines.load("keepvoice:voices")


def test_a_chuckle_comes_back_whole():
    """Of a real one, Sidon left the first half 10 dB down and dropped the second."""
    x = np.zeros(10 * RATE, dtype=np.float32)
    for start, hz, level in ((0.5, 120, 0.1), (7.0, 130, 0.1), (4.2, 200, 0.03), (4.5, 220, 0.05)):
        s = int(start * RATE)
        n = 1.0 if level == 0.1 else 0.25
        x[s:s + int(n * RATE)] += _tone(n, hz, level)

    class Halved(_Model):
        def process(self, audio, rate):
            y = super().process(audio, rate)
            y[int(4.2 * rate):int(4.47 * rate)] *= 0.3
            return y

    y = _wrapped(Halved((4.49, 5.0))).process(x, RATE, x)
    assert np.allclose(_part(y, 4.25, 4.7), _part(x, 4.25, 4.7), atol=2e-3)


def test_a_lone_reply_comes_back_as_the_recording_had_it():
    """The owner's blind pick in four of four quiet replies (2026-12-27)."""
    recording, cleaned = _call(), _call()
    cleaned[int(4.4 * RATE):int(4.9 * RATE)] *= 1.5
    y = _wrapped(_Model((4.3, 5.0), gain=1.3)).process(cleaned, RATE, recording)
    # As much louder as the models made the speech around it.
    assert np.allclose(_part(y, *REPLY), 1.3 * _part(recording, *REPLY), atol=2e-4)


def test_it_does_not_come_back_quieter_than_it_was():
    """Sidon turns some minutes of replies down by 6 dB; that is a fault, not a level."""
    x = _call()
    y = _wrapped(_Model((4.3, 5.0), gain=0.6)).process(x, RATE, x)
    assert np.allclose(_part(y, *REPLY), _part(x, *REPLY), atol=2e-4)


def test_its_level_is_left_alone_when_nothing_else_was_kept():
    x = np.zeros(60 * RATE, dtype=np.float32)
    x[30 * RATE:30 * RATE + RATE] = _tone(1.0, 100, 0.05)
    y = _wrapped(_Model((29, 32))).process(1.5 * x, RATE, x)
    assert np.array_equal(_part(y, 30, 31), _part(x, 30, 31))


def test_a_sound_in_the_middle_of_others_comes_back_from_the_model_before():
    """In a laugh the owner picked RE-USE's: the recording's own stood out there."""
    recording = np.zeros(10 * RATE, dtype=np.float32)
    recording[2 * RATE:8 * RATE] = _tone(6.0, 120, 0.1)
    cleaned = 0.9 * recording
    y = _wrapped(_Model((4.4, 5.0))).process(cleaned, RATE, recording)
    assert np.array_equal(_part(y, 4.5, 4.9), _part(cleaned, 4.5, 4.9))


def test_a_reply_in_a_noisy_recording_comes_back_clean():
    noise = np.random.default_rng(4).normal(0, 0.02, 10 * RATE).astype(np.float32)
    cleaned = _call()
    y = _wrapped(_Model((4.3, 5.0))).process(cleaned, RATE, cleaned + noise)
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


def test_a_chain_takes_several_recordings_at_once():
    class First:
        name = "first"

        def process(self, audio, rate):
            return np.asarray(audio) * 0.5

    class Second(_Model):
        def process_all(self, pieces, rate):
            starts.append(len(pieces))
            return [self.process(x, rate) for x in pieces]

    starts = []
    chain = ChainEngine([engines.Loaded(First()), engines.Loaded(_wrapped(Second((4.3, 5.0))))])
    given = [_call(), _call(reply=0), 0.5 * _call()]
    made = engines.process_all(chain, given, RATE)
    assert starts == [3]
    for x, y in zip(given, made, strict=True):
        np.testing.assert_array_equal(y, chain.process(x, RATE))


def test_it_keeps_the_contract():
    testing.assert_engine_contract(engines.load("keepvoice:passthrough").engine)


def test_it_needs_an_engine_to_wrap():
    with pytest.raises(engines.EngineError, match="wraps an engine"):
        engines.load("keepvoice")


def test_route_does_not_let_sidon_delete_what_re_use_kept():
    assert route.PICKED_ROUTE["band"] == "chain:reuse:laughter:24000+keepvoice:sidon:cpp"


def test_a_host_is_told_what_the_wrapped_engine_needs():
    assert ready.needs("keepvoice:sidon:cpp") == ready.needs("sidon:cpp")._replace(
        engines=("sidon:cpp",))
