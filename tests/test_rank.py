"""Which candidates are worth a listener's time. The measure is faked: its value is what
it said of 164 pairs that a listener had judged, in results/2026-12-28-measures-and-picks.json."""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from earshot import quality, rank
from earshot.cli import main

RATE = 16000


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A recording, and candidates whose level stands for how good they are."""
    seen = []

    def score(x, rate):
        seen.append(len(x) / rate)
        value = float(np.abs(x).max()) * 10
        return {"sig": 0.0, "bak": value + 0.2, "ovrl": value - 0.2}

    monkeypatch.setattr(quality, "dnsmos", score)

    def make(*values, seconds=12, silent_from=None):
        wave = np.sin(2 * np.pi * 200 * np.arange(seconds * RATE) / RATE)
        if silent_from:
            wave[silent_from * RATE:] = 0
        paths = []
        for i, value in enumerate((3.0, *values)):
            paths.append(str(tmp_path / f"{i}.wav"))
            sf.write(paths[-1], wave * value / 10, RATE, subtype="FLOAT")
        return paths

    make.seen = seen
    return make


def test_the_best_comes_first_and_the_close_ones_are_for_the_ears(files):
    recording, a, b, c = files(2.0, 3.0, 2.95)
    ranked = rank.rank(recording, [a, b, c])
    assert [r.path for r in ranked] == [b, c, a]
    assert [r.close for r in ranked] == [True, True, False]
    assert ranked[0].score == pytest.approx(3.0, abs=0.01)


def test_a_clear_winner_leaves_nothing_to_hear(files):
    recording, a, b = files(2.0, 3.0)
    assert [r.close for r in rank.rank(recording, [a, b])] == [True, False]


def test_only_places_with_speech_are_measured(files):
    """An hour is not read through, and silence says nothing about a voice."""
    recording, a = files(2.0, seconds=300, silent_from=60)
    assert rank.rank(recording, [a])[0].score == pytest.approx(2.0, abs=0.01)
    assert 1 <= len(files.seen) <= rank.PLACES
    assert max(files.seen) < 10


def test_a_file_of_another_length_is_refused(files, tmp_path, capsys):
    recording, a = files(2.0)
    short = str(tmp_path / "short.wav")
    sf.write(short, np.zeros(RATE), RATE)
    assert main(["rank", recording, a, short]) == 2
    assert "short.wav" in capsys.readouterr().err


def test_silence_is_refused(files, tmp_path, capsys):
    silent = str(tmp_path / "silent.wav")
    sf.write(silent, np.zeros(12 * RATE), RATE)
    assert main(["rank", silent, silent]) == 2
    assert "silent" in capsys.readouterr().err


def test_the_command_says_what_to_listen_to(files, capsys):
    recording, a, b, c = files(2.0, 3.0, 2.95)
    assert main(["rank", recording, a, b, c]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "2.wav" in out[0] and "listen" in out[0]
    assert "1.wav" in out[2] and "listen" not in out[2]
    assert main(["rank", recording, a, b, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["path"] == b
