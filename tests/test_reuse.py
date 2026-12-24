"""RE-USE through audio.cpp, without the program or the weights where they are absent."""

import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from missing import skip_if_missing

from earshot import engines, fetch
from earshot.engines import audiocpp, reuse

RATE = 48000


def test_the_files_are_pinned():
    for asset in (audiocpp.PROGRAM, reuse.MODEL):
        assert len(asset.sha256) == 64, asset.name
        assert "/resolve/main/" not in asset.url and "latest" not in asset.url, asset.name


def test_the_model_that_moves_the_bass_is_refused():
    with pytest.raises(engines.EngineError, match="no argument"):
        engines.load("reuse:laughter")


def test_no_download_names_the_files(tmp_path, monkeypatch):
    monkeypatch.setenv("EARSHOT_CACHE", str(tmp_path))
    monkeypatch.setenv("EARSHOT_NO_DOWNLOAD", "1")
    monkeypatch.setenv("EARSHOT_AUDIOCPP", "/bin/echo")
    with pytest.raises(engines.EngineError, match="reuse-nemotronlabs"):
        engines.load("reuse")


def test_a_program_of_your_own_has_to_exist(monkeypatch):
    monkeypatch.setenv("EARSHOT_AUDIOCPP", "/no/such/program")
    with pytest.raises(engines.EngineError, match="EARSHOT_AUDIOCPP"):
        audiocpp.program()


def test_elsewhere_than_on_an_apple_mac_it_asks_for_a_program(monkeypatch):
    monkeypatch.delenv("EARSHOT_AUDIOCPP", raising=False)
    monkeypatch.setattr(audiocpp.platform, "system", lambda: "Linux")
    with pytest.raises(engines.EngineError, match="EARSHOT_AUDIOCPP"):
        audiocpp.program()


def _pretend(monkeypatch, does):
    monkeypatch.setattr(audiocpp.subprocess, "run", does)
    return reuse.ReuseEngine("/bin/echo", "model.gguf", "reuse")


def test_a_failing_program_is_an_error_that_says_why(monkeypatch):
    engine = _pretend(monkeypatch, lambda command, **_: subprocess.CompletedProcess(
        command, 1, "", "out of memory"))
    with pytest.raises(engines.EngineError, match="out of memory"):
        engine.process(np.ones(RATE, np.float32), RATE)


def test_a_result_of_another_length_is_an_error(monkeypatch):
    def short(command, **_):
        sf.write(command[command.index("--out") + 1], np.zeros(100), RATE, subtype="FLOAT")
        return subprocess.CompletedProcess(command, 0, "", "")

    with pytest.raises(engines.EngineError, match="100 samples"):
        _pretend(monkeypatch, short).process(np.ones(RATE, np.float32), RATE)


def test_silence_and_scraps_never_reach_the_program(monkeypatch):
    def never(*_, **__):
        raise AssertionError("the program was started")

    engine = _pretend(monkeypatch, never)
    for x in (np.zeros(RATE, np.float32), np.ones(900, np.float32), np.zeros(0, np.float32)):
        assert np.array_equal(engine.process(x, RATE), x)


def test_the_real_model_keeps_the_contract():
    from earshot.testing import assert_engine_contract

    with skip_if_missing("reuse"):
        engine = engines.load("reuse").engine
    assert_engine_contract(engine)


def test_the_cache_is_only_read_after_its_checksum(tmp_path, monkeypatch):
    monkeypatch.setenv("EARSHOT_CACHE", str(tmp_path))
    monkeypatch.setenv("EARSHOT_NO_DOWNLOAD", "1")
    monkeypatch.delenv("EARSHOT_AUDIOCPP", raising=False)
    monkeypatch.setattr(audiocpp.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(audiocpp.platform, "machine", lambda: "arm64")
    fake = audiocpp.PROGRAM.path
    fake.parent.mkdir(parents=True)
    fake.write_bytes(b"something else")
    with pytest.raises(engines.EngineError, match="downloading is disabled"):
        audiocpp.program()
    assert fetch.cache_dir() == tmp_path


def test_a_changed_program_is_not_started(tmp_path, monkeypatch):
    """The archive is checked, but it is the unpacked file that runs."""
    monkeypatch.setenv("EARSHOT_CACHE", str(tmp_path))
    monkeypatch.delenv("EARSHOT_AUDIOCPP", raising=False)
    monkeypatch.setattr(audiocpp.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(audiocpp.platform, "machine", lambda: "arm64")
    archive = tmp_path / "audiocpp" / "a.tar.gz"
    archive.parent.mkdir()
    good, bad = tmp_path / "audiocpp_cli", b"#!/bin/sh\necho changed\n"
    good.write_bytes(b"#!/bin/sh\necho as released\n")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(good, "audiocpp_cli")
    monkeypatch.setattr(audiocpp, "ensure", lambda asset: archive)
    monkeypatch.setattr(audiocpp, "PROGRAM_SHA256", fetch.digest(good))
    unpacked = Path(audiocpp.program())
    unpacked.write_bytes(bad)
    assert Path(audiocpp.program()).read_bytes() == good.read_bytes()
    monkeypatch.setattr(audiocpp, "PROGRAM_SHA256", "0" * 64)
    with pytest.raises(engines.EngineError, match="checksum"):
        audiocpp.program()


def test_the_program_is_not_handed_the_whole_environment(monkeypatch):
    monkeypatch.setenv("SOME_API_TOKEN", "secret")
    seen = {}

    def look(command, **how):
        seen.update(how["env"])
        return subprocess.CompletedProcess(command, 1, "", "")

    with pytest.raises(engines.EngineError):
        _pretend(monkeypatch, look).process(np.ones(RATE, np.float32), RATE)
    assert "SOME_API_TOKEN" not in seen and seen["PATH"]
