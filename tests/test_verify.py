"""earshot verify: what a restored file lost and what it made up, against its recording.

The same counts decided on Sidon, RE-USE and keepvoice in December 2026, by scripts that
were never in the repo; a new version has to be measured the same way as the last.
"""

import json
import sys

import numpy as np
import pytest
import soundfile as sf

from earshot import verify
from earshot.cli import main

RATE = 48000


def _tone(seconds, level, hz=120):
    t = np.arange(int(seconds * RATE)) / RATE
    wave = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 8))
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.03)
    return level * fade * wave / np.sqrt(np.mean(wave**2))


def _recording():
    """Twelve seconds: speech, silence, a quiet reply at 5.0, silence, a knock at 7.0, speech."""
    x = np.zeros(12 * RATE)
    for start, seconds, level in ((0.5, 2.0, 0.1), (5.0, 0.3, 0.02), (9.0, 2.0, 0.1)):
        s = int(start * RATE)
        x[s:s + int(seconds * RATE)] += _tone(seconds, level)
    knock = np.random.default_rng(1).normal(0, 0.05, int(0.3 * RATE))
    x[7 * RATE:7 * RATE + len(knock)] += knock * np.hanning(len(knock))
    return x


def _files(tmp_path, x, y):
    for name, audio in (("in.wav", x), ("out.wav", y)):
        sf.write(tmp_path / name, audio, RATE, subtype="FLOAT")
    return str(tmp_path / "in.wav"), str(tmp_path / "out.wav")


def _cut(x, a, b):
    y = x.copy()
    y[int(a * RATE):int(b * RATE)] = 0
    return y


def test_the_same_file_lost_nothing(tmp_path):
    x = _recording()
    found = verify.compare(*_files(tmp_path, x, x))
    assert found.voices_lost == [] and found.other_lost == [] and found.made_up_s == 0
    assert found.level_db == pytest.approx(0, abs=0.01)


def test_a_reply_that_is_gone_is_found_where_it_was(tmp_path):
    x = _recording()
    found = verify.compare(*_files(tmp_path, x, _cut(x, 4.9, 5.4)))
    (at, seconds), = found.voices_lost
    assert at == pytest.approx(5.0, abs=0.05) and seconds == pytest.approx(0.3, abs=0.06)
    assert found.other_lost == []


def test_a_knock_that_is_gone_is_not_a_lost_voice(tmp_path):
    x = _recording()
    found = verify.compare(*_files(tmp_path, x, _cut(x, 6.9, 7.5)))
    assert found.voices_lost == [] and len(found.other_lost) == 1


def test_a_change_of_level_is_not_a_loss(tmp_path):
    x = _recording()
    found = verify.compare(*_files(tmp_path, x, 0.3 * x))
    assert found.voices_lost == [] and found.other_lost == []
    assert found.level_db == pytest.approx(20 * np.log10(0.3), abs=0.1)


def test_sound_made_up_in_silence_is_counted(tmp_path):
    x = _recording()
    y = x.copy()
    y[int(3.5 * RATE):int(4.0 * RATE)] += _tone(0.5, 0.02)
    found = verify.compare(*_files(tmp_path, x, y))
    assert found.made_up_s == pytest.approx(0.5, abs=0.08)


def test_a_noisy_recording_says_that_it_cannot_tell(tmp_path):
    """Made-up sound is only visible where the recording is silent."""
    x = _recording() + np.random.default_rng(2).normal(0, 0.005, 12 * RATE)
    assert verify.compare(*_files(tmp_path, x, x)).silent_s == 0
    clean = _recording()
    assert verify.compare(*_files(tmp_path, clean, clean)).silent_s > 5


def test_it_reads_a_file_in_pieces_with_the_same_result(tmp_path, monkeypatch):
    x = _recording()
    files = _files(tmp_path, x, _cut(x, 4.9, 5.4))
    whole = verify.compare(*files)
    monkeypatch.setattr(verify, "BLOCK_S", 1.0)
    assert verify.compare(*files) == whole


def test_files_that_do_not_line_up_are_refused(tmp_path):
    x = _recording()
    with pytest.raises(ValueError, match="same length"):
        verify.compare(*_files(tmp_path, x, x[:-1]))


def test_the_command_fails_on_a_lost_reply_and_says_where(tmp_path, capsys):
    x = _recording()
    before, after = _files(tmp_path, x, _cut(x, 4.9, 5.4))
    assert main(["verify", before, before]) == 0
    capsys.readouterr()
    assert main(["verify", before, after]) == 1
    assert "0:05.0" in capsys.readouterr().out
    assert main(["verify", before, after, "--voices-lost", "1"]) == 0
    capsys.readouterr()
    assert main(["verify", before, after, "--json"]) == 1
    said = json.loads(capsys.readouterr().out)
    assert len(said["voices_lost"]) == 1 and said["passed"] is False


def test_the_command_fails_on_made_up_sound(tmp_path):
    x = _recording()
    y = x.copy()
    y[int(3.5 * RATE):int(4.2 * RATE)] += _tone(0.7, 0.02)
    files = _files(tmp_path, x, y)
    assert main(["verify", *files, "--made-up", "0.2"]) == 1
    assert main(["verify", *files, "--made-up", "5"]) == 0


@pytest.mark.parametrize(("before", "after", "changed"), [
    ("no niin, mennään sitten", "No niin mennään sitten.", []),
    ("me lähdettiin aamulla kotiin", "me lähdettiin illalla kotiin", [("aamulla", "illalla")]),
    ("joo se oli hyvä", "se oli hyvä", [("joo", "")]),
    ("se oli hyvä", "se oli kyllä hyvä", [("", "kyllä")]),
    ("", "", []),
])
def test_words_that_changed_are_named(before, after, changed):
    """A model that fills a gap can say something else than was said."""
    assert verify.changed_words(before, after) == changed


def _transcriber(tmp_path, says):
    script = tmp_path / "says.py"
    heard = dict(zip(("in.wav", "out.wav"), says, strict=True))
    script.write_text(f"import sys\nprint({heard!r}[sys.argv[1].split('/')[-1]])", encoding="utf-8")
    return f"'{sys.executable}' '{script}'"


def test_the_command_compares_what_a_recogniser_heard(tmp_path, capsys):
    x = _recording()
    files = _files(tmp_path, x, x)
    said = _transcriber(tmp_path, ("yksi kaksi kolme neljä", "yksi kaksi viisi neljä"))
    assert main(["verify", *files, "--transcriber", said]) == 0  # told, not judged, unless asked
    assert "kolme -> viisi" in capsys.readouterr().out
    assert main(["verify", *files, "--transcriber", said, "--words-changed", "10"]) == 1
    assert main(["verify", *files, "--transcriber", said, "--words-changed", "30"]) == 0


def test_a_recogniser_that_fails_is_an_error_not_a_pass(tmp_path, capsys):
    x = _recording()
    files = _files(tmp_path, x, x)
    assert main(["verify", *files, "--transcriber", f"'{sys.executable}' -c 'raise SystemExit(3)'"]) == 2
    assert "transcriber" in capsys.readouterr().err
    assert main(["verify", *files, "--transcriber", "no-such-program-here"]) == 2


def test_the_voice_is_compared_where_there_is_speech(tmp_path, monkeypatch, capsys):
    """A fake embedding: the sign of the spectrum's tilt stands for who is speaking."""
    from earshot import speaker

    heard = []

    def embed(x, rate):
        heard.append(float(np.sqrt(np.mean(x**2))))
        low = np.abs(np.diff(x)).mean() / (np.abs(x).mean() + 1e-9) < 0.1
        return np.array([1.0, 0.0]) if low else np.array([0.6, 0.8])

    monkeypatch.setattr(speaker, "embed", embed)
    x = _recording()
    y = x.copy()
    y[9 * RATE:11 * RATE] = _tone(2.0, 0.1, hz=900)
    y[int(0.5 * RATE):int(2.5 * RATE)] = _tone(2.0, 0.1, hz=900)
    same, other = _files(tmp_path, x, x), None
    assert verify.same_voice(*same, window_s=2.0) == pytest.approx(1.0)
    assert min(heard) > 0.01  # not the silence
    other = _files(tmp_path, x, y)
    assert verify.same_voice(*other, window_s=2.0) == pytest.approx(0.6)
    monkeypatch.setattr(verify, "VOICE_WINDOW_S", 2.0)
    assert main(["verify", *other, "--same-voice", "0.8", "--voices-lost", "9"]) == 1
    assert "voice" in capsys.readouterr().out
    assert main(["verify", *other, "--same-voice", "0.5", "--voices-lost", "9"]) == 0
