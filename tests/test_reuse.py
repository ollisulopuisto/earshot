"""RE-USE through audio.cpp, without the program or the weights where they are absent."""

import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from missing import skip_if_missing
from scipy import signal

from earshot import engines, fetch
from earshot.engines import audiocpp, reuse

RATE = 48000


def test_the_files_are_pinned():
    for asset in (audiocpp.PROGRAM, *reuse.MODELS.values()):
        assert len(asset.sha256) == 64, asset.name
        assert "/resolve/main/" not in asset.url and "latest" not in asset.url, asset.name


def test_an_unknown_model_is_refused():
    with pytest.raises(engines.EngineError, match="laughter"):
        engines.load("reuse:singing")


def test_a_turned_bass_is_turned_back():
    """What the laughter model does to calls: the bass late, the rest in place."""
    x = np.random.default_rng(0).normal(0, 0.1, 3 * RATE)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    late = 0.0008 * np.exp(-((f / 250) ** 2))  # seconds
    turned = np.fft.irfft(np.fft.rfft(x) * np.exp(-2j * np.pi * f * late), len(x))
    back = reuse.turn_back(x, turned, RATE)
    bass = signal.butter(4, 300, fs=RATE, output="sos")
    error = [np.std(signal.sosfiltfilt(bass, y - x)[RATE:-RATE]) / np.std(
        signal.sosfiltfilt(bass, x)) for y in (turned, back)]
    assert error[0] > 0.3 and error[1] < 0.1


def test_turning_back_leaves_alone_what_was_in_place():
    x = np.random.default_rng(0).normal(0, 0.1, RATE).astype(np.float32)
    np.testing.assert_allclose(reuse.turn_back(x, x, RATE), x, atol=1e-5)
    assert not reuse.turn_back(x, np.zeros_like(x), RATE).any()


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


def _pretend(monkeypatch, does, starts=None):
    """``does`` handles one file; as audio.cpp does, a folder is gone through in one start."""

    def run(command):
        if starts is not None:
            starts.append(command)
        each = [command]
        if "--batch-audio-dir" in command:
            made = Path(command[command.index("--out-dir") + 1])
            each = [[*command, "--audio", str(path), "--out", str(made / path.name)]
                    for path in sorted(Path(command[command.index("--batch-audio-dir") + 1]).iterdir())]
        for one in each:
            done = does(one)
            if done.returncode:
                break
        return done.returncode, done.stderr or done.stdout

    monkeypatch.setattr(audiocpp, "_run", run)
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


def _echoing(sizes, gain=0.5):
    def does(command, **_):
        x, rate = sf.read(command[command.index("--audio") + 1], dtype="float32")
        sizes.append(len(x))
        sf.write(command[command.index("--out") + 1], x * gain, rate, subtype="FLOAT")
        return subprocess.CompletedProcess(command, 0, "", "")
    return does


def _speech_with_a_pause(pause_db):
    x = np.random.default_rng(0).normal(0, 0.05, 20 * RATE).astype(np.float32)
    x[5 * RATE: 15 * RATE] *= 10 ** (pause_db / 20)
    return x


def test_long_silence_costs_nothing_and_stays_as_it_was(monkeypatch):
    sizes = []
    x = _speech_with_a_pause(-60)
    y = _pretend(monkeypatch, _echoing(sizes)).process(x, RATE)
    assert len(sizes) == 2 and sum(sizes) < 11.5 * RATE
    np.testing.assert_array_equal(y[6 * RATE: 14 * RATE], x[6 * RATE: 14 * RATE])
    np.testing.assert_allclose(y[: 5 * RATE], x[: 5 * RATE] / 2, atol=1e-6)
    np.testing.assert_allclose(y[15 * RATE:], x[15 * RATE:] / 2, atol=1e-6)
    assert np.abs(np.diff(y[5 * RATE + 100: 15 * RATE - 100])).max() < 1e-3, "a click at a seam"


def _five_stretches():
    """Speech of 1 to 1.4 s, three seconds apart, and one of 9 s: longer than a piece."""
    noise = np.random.default_rng(0).normal(0, 0.05, 40 * RATE).astype(np.float32)
    x = np.zeros_like(noise)
    for i in range(5):
        a, b = int((1 + 4.3 * i) * RATE), int((2 + 4.4 * i) * RATE)
        x[a:b] = noise[a:b]
    x[26 * RATE: 35 * RATE] = noise[26 * RATE: 35 * RATE]
    return x


def test_the_program_starts_once_for_many_stretches(monkeypatch):
    """A call of 57 minutes had 205 of them, and each start loads the model again."""
    x, starts, sizes = _five_stretches(), [], []
    y = _pretend(monkeypatch, _echoing(sizes), starts).process(x, RATE)
    assert len(sizes) == 6
    assert len(starts) == 2  # the long one is cut up by audio.cpp, the others are not
    assert [("audio_chunk_duration_sec=4" in c) for c in starts].count(True) == 1
    np.testing.assert_allclose(y[int(1.2 * RATE): int(1.8 * RATE)],
                               x[int(1.2 * RATE): int(1.8 * RATE)] / 2, atol=1e-6)
    np.testing.assert_allclose(y[28 * RATE: 33 * RATE], x[28 * RATE: 33 * RATE] / 2, atol=1e-6)


def test_the_program_starts_once_for_many_minutes(monkeypatch):
    x, starts = _five_stretches(), []
    minutes = [x, np.zeros(RATE, np.float32), -0.5 * x]
    engine = _pretend(monkeypatch, _echoing([]), starts)
    made = engine.process_all(minutes, RATE)
    assert len(starts) == 2
    for minute, out in zip(minutes, made, strict=True):
        np.testing.assert_array_equal(out, engine.process(minute, RATE))


def test_a_stretch_the_program_left_out_is_an_error(monkeypatch):
    def forgets(command, **_):
        done = _echoing([])(command)
        if "0002" in command[-1]:
            Path(command[-1]).unlink()
        return done

    with pytest.raises(engines.EngineError, match="audio.cpp failed"):
        _pretend(monkeypatch, forgets).process(_five_stretches(), RATE)


def test_a_sound_made_up_in_a_short_pause_is_left_out(monkeypatch):
    """RE-USE put a sound of -33 dBFS where a real track had -87 (2026-12-24)."""
    x = np.random.default_rng(0).normal(0, 0.05, 6 * RATE).astype(np.float32)
    x[2 * RATE: 3 * RATE] *= 1e-3

    def invents(command, **_):
        y, rate = sf.read(command[command.index("--audio") + 1], dtype="float32")
        y[int(2.5 * rate): int(2.6 * rate)] += 0.02
        sf.write(command[command.index("--out") + 1], y, rate, subtype="FLOAT")
        return subprocess.CompletedProcess(command, 0, "", "")

    np.testing.assert_allclose(_pretend(monkeypatch, invents).process(x, RATE), x, atol=1e-6)


def test_quiet_speech_is_not_taken_for_silence(monkeypatch):
    sizes = []
    x = _speech_with_a_pause(-25)
    _pretend(monkeypatch, _echoing(sizes)).process(x, RATE)
    assert sizes == [len(x)]
    _pretend(monkeypatch, _echoing(sizes)).process(x * 10 ** (-35 / 20), RATE)
    assert sizes[1:] == [len(x)], "a quiet recording has quiet speech"


def _listening(*replies, minute=60, rest_db=-97.0):
    """Someone who listens: a minute of next to nothing with quarter-second replies in it."""
    rng = np.random.default_rng(1)
    x = rng.normal(0, 10 ** (rest_db / 20), minute * RATE)
    t = np.arange(RATE // 4) / RATE
    for at in replies:
        x[at * RATE:at * RATE + len(t)] += 0.05 * np.sin(2 * np.pi * 110 * t)
    return x.astype(np.float32)


def test_the_microphones_own_noise_is_not_sent_for_a_faint_sound(monkeypatch):
    """A minute of a real call: a bleed at -43 dBFS, and noise at -85 that counted as sound."""
    sizes = []
    x = np.random.default_rng(0).normal(0, 10 ** (-85 / 20), 60 * RATE).astype(np.float32)
    x[20 * RATE: 21 * RATE] *= 10 ** (42 / 20)
    y = _pretend(monkeypatch, _echoing(sizes)).process(x, RATE)
    assert sum(sizes) <= 2.2 * RATE
    np.testing.assert_allclose(y[20 * RATE: 21 * RATE], x[20 * RATE: 21 * RATE] / 2, atol=1e-6)


def test_next_to_nothing_is_silence_also_when_someone_mostly_listens(monkeypatch):
    """83 of 160 real minutes, 2026-12-25: silence was judged against silence, so all of it
    was used, and the model made sounds of -20 dBFS where the recording had -101."""
    def invents(command, **_):
        y, rate = sf.read(command[command.index("--audio") + 1], dtype="float32")
        sf.write(command[command.index("--out") + 1], y + 0.05, rate, subtype="FLOAT")
        return subprocess.CompletedProcess(command, 0, "", "")

    x = _listening(20, 41)
    y = _pretend(monkeypatch, invents).process(x, RATE)
    changed = np.abs(y - x).reshape(-1, RATE // 10).max(axis=1) > 0
    at = np.flatnonzero(changed) / 10
    assert set(at.astype(int)) <= {19, 20, 40, 41} and {20, 41} <= set(at.astype(int))


@pytest.mark.parametrize("rest_db", [-97.0, -72.0])
def test_a_minute_without_a_word_never_reaches_the_program(monkeypatch, rest_db):
    def never(*_, **__):
        raise AssertionError("the program was started")

    x = _listening(rest_db=rest_db)
    assert np.array_equal(_pretend(monkeypatch, never).process(x, RATE), x)


def test_silence_and_scraps_never_reach_the_program(monkeypatch):
    def never(*_, **__):
        raise AssertionError("the program was started")

    engine = _pretend(monkeypatch, never)
    for x in (np.zeros(RATE, np.float32), np.ones(900, np.float32), np.zeros(0, np.float32)):
        assert np.array_equal(engine.process(x, RATE), x)


def test_a_lower_rate_of_its_own_comes_back_whole_and_in_place(monkeypatch):
    """Half the rate is half the work, and what follows it on a call hears no more."""
    rates = []

    def halving(command, **_):
        x, rate = sf.read(command[command.index("--audio") + 1], dtype="float32")
        rates.append(rate)
        sf.write(command[command.index("--out") + 1], x / 2, rate, subtype="FLOAT")
        return subprocess.CompletedProcess(command, 0, "", "")

    engine = _pretend(monkeypatch, halving)
    engine.rate = 24000
    t = np.arange(2 * 48000 + 1) / 48000
    x = (0.1 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 15000 * t)).astype(np.float32)
    y = engine.process(x, 48000)
    assert rates == [24000] and y.shape == x.shape and y.dtype == np.float32
    np.testing.assert_allclose(y[2000:-2000], 0.05 * np.sin(2 * np.pi * 440 * t)[2000:-2000], atol=1e-3)
    engine.process(x[:32000], 16000)
    assert rates[-1] == 16000, "never raised to its rate"


@pytest.mark.parametrize("argument", ["laughter:7000", "laughter:x", ":24000:1"])
def test_a_rate_it_cannot_work_at_is_refused(argument):
    with pytest.raises(engines.EngineError):
        engines.load(f"reuse:{argument}")


@pytest.mark.parametrize("spec", ["reuse", "reuse:laughter", "reuse:laughter:24000"])
def test_the_real_model_keeps_the_contract(spec):
    from earshot.testing import assert_engine_contract

    with skip_if_missing(spec):
        engine = engines.load(spec).engine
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


def test_the_program_is_not_handed_the_whole_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_API_TOKEN", "secret")
    program = tmp_path / "audiocpp"
    program.write_text(f'#!/bin/sh\nenv > "{tmp_path}/seen"\necho no >&2\nexit 3\n')
    program.chmod(0o755)
    with pytest.raises(engines.EngineError, match=r"\(3\): no"):
        audiocpp.convert(str(program), "reuse", "model", np.ones(RATE, np.float32), RATE)
    seen = (tmp_path / "seen").read_text()
    assert "PATH=" in seen and "secret" not in seen


def _program(folder, log, seconds=0.05):
    """A stand-in for audiocpp_cli: it copies its input to its output and logs when."""
    import sys

    script = folder / "audiocpp_cli"
    script.write_text(f"""#!{sys.executable}
import sys, time, shutil
call = sys.argv[1:]
with open({str(log)!r}, "a") as handle:
    handle.write("start %f\\n" % time.time())
time.sleep({seconds})
shutil.copyfile(call[call.index("--audio") + 1], call[call.index("--out") + 1])
with open({str(log)!r}, "a") as handle:
    handle.write("stop %f\\n" % time.time())
""")
    script.chmod(0o755)
    return str(script)


def _most_at_once(log):
    events = [line.split() for line in log.read_text().splitlines() if line]
    events.sort(key=lambda e: (float(e[1]), e[0] == "stop"))
    running = most = 0
    for kind, _ in events:
        running += 1 if kind == "start" else -1
        most = max(most, running)
    return most


def test_one_call_at_a_time_when_that_is_what_was_asked_for(tmp_path, monkeypatch):
    """Each call holds a model and its workspace - 4.4 GB for eight seconds of RE-USE on
    an M1 Max - so a batch of files must not start several on a small machine."""
    import threading

    monkeypatch.setenv("EARSHOT_AUDIOCPP_CALLS", "1")
    # The limit is made once per process, and a test that ran a call before this one has
    # already made it from this machine's memory. Start again from the setting above.
    monkeypatch.setattr(audiocpp, "_slots", None)
    log = tmp_path / "calls.log"
    program = _program(tmp_path, log)
    audio = np.zeros(RATE, np.float32)

    def one():
        audiocpp.convert(program, "reuse", tmp_path / "model.gguf", audio, RATE)

    threads = [threading.Thread(target=one) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert _most_at_once(log) == 1
