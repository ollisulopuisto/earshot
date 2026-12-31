"""How many audio.cpp calls this machine can hold at once.

Each call starts its own process, and that process holds the model and its workspace:
RE-USE took 4.4 GB for eight seconds of sound on an M1 Max (2026-12-24, see
``engines/reuse.py``). A batch of files runs one file per worker, so without a limit an
eight-core machine starts eight of those at once, which is what an 8 GB MacBook cannot do.
"""

import sys

import numpy as np
import pytest

from earshot import memory

RATE = 16000


def test_this_computer_says_how_much_memory_it_has():
    gigabytes = memory.physical_memory_gb()
    assert gigabytes is None or gigabytes > 0.5


@pytest.mark.parametrize(("ram", "calls"), [
    (4.0, 1), (8.0, 1), (12.0, 1), (16.0, 2), (24.0, 3), (32.0, 4), (64.0, 8),
])
def test_a_small_machine_holds_one_call_and_a_large_one_several(ram, calls):
    assert memory.calls_at_once(ram) == calls


def test_an_unknown_machine_is_not_limited_on_a_guess(monkeypatch):
    monkeypatch.setattr(memory, "physical_memory_gb", lambda: None)
    assert memory.calls_at_once() is None


def test_a_said_number_of_calls_wins(monkeypatch):
    monkeypatch.setenv("EARSHOT_AUDIOCPP_CALLS", "3")
    assert memory.calls_at_once(8.0) == 3
    monkeypatch.setenv("EARSHOT_AUDIOCPP_CALLS", "nonsense")
    assert memory.calls_at_once(8.0) == 1


@pytest.mark.parametrize(("engine", "told"), [("route", True), ("passthrough", False)])
def test_restore_says_when_the_machine_holds_fewer_calls_than_files(
        tmp_path, monkeypatch, capsys, engine, told):
    """A batch on a small machine is slower than its cores suggest; it says so once, and
    only of an engine that may make such calls."""
    import soundfile as sf

    from earshot import cli

    monkeypatch.setattr(memory, "calls_at_once", lambda *_: 1)
    monkeypatch.setenv("EARSHOT_AUDIOCPP", sys.executable)  # offered on any computer
    for i in range(2):
        sf.write(tmp_path / f"{i}.wav", np.zeros(RATE, np.float32), RATE)
    assert cli.main(["restore", str(tmp_path), "--engine", engine,
                     "--workers", "2", "-o", str(tmp_path / "out")]) == 0
    said = capsys.readouterr().out
    assert ("2 files, 2 at a time; audio.cpp calls run 1 at a time" in said) == told


def test_a_single_file_says_nothing_about_calls(tmp_path, monkeypatch, capsys):
    import soundfile as sf

    from earshot import cli

    monkeypatch.setattr(memory, "calls_at_once", lambda *_: 1)
    sf.write(tmp_path / "one.wav", np.zeros(RATE, np.float32), RATE)
    assert cli.main(["restore", str(tmp_path / "one.wav"), "--engine", "passthrough",
                     "-o", str(tmp_path / "out.wav")]) == 0
    assert "audio.cpp calls run" not in capsys.readouterr().out


@pytest.mark.parametrize(("ram", "small"), [(8.0, True), (16.0, False), (32.0, False), (None, False)])
def test_a_small_machine_takes_less_at_a_time(monkeypatch, ram, small):
    monkeypatch.setattr(memory, "physical_memory_gb", lambda: ram)
    assert memory.is_small() is small
