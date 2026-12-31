"""What a program that runs ``earshot restore`` for its user can rely on."""

import json
import os
import signal
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
import soundfile as sf

from earshot import cli, engines, fetch, hosts, ready
from earshot.engines import audiocpp, gate, reuse, route

RATE = 48000


def _noise(seconds, level=0.05):
    return (level * np.random.default_rng(4).standard_normal(int(seconds * RATE))).astype(np.float32)


def _run(tmp_path, capsys, *options, sound=None):
    source, target = tmp_path / "mic.wav", tmp_path / "out.wav"
    sf.write(source, _noise(3) if sound is None else sound, RATE, subtype="FLOAT")
    code = cli.main(["restore", str(source), "-o", str(target), "--progress", "--chunk", "1",
                     "--overlap", "0.1", *options])
    lines = capsys.readouterr().out.splitlines()
    steps = [int(line.split()[1]) for line in lines if line.startswith("PROGRESS ")]
    assert lines[-1].startswith("@@earshot ")
    return code, steps, json.loads(lines[-1].removeprefix("@@earshot ")), target


def test_progress_only_rises_and_the_last_line_says_what_was_done(tmp_path, capsys):
    code, steps, said, target = _run(tmp_path, capsys, "--engine", "passthrough:3")
    assert code == 0 and target.exists()
    assert steps == sorted(steps) and steps[-1] == 100 and len(steps) >= 4
    assert said == {**said, "schema": 1, "event": "restored", "engine": "passthrough:3",
                    "model": "passthrough:3", "changed": True, "steps": []}
    assert said["version"] and said["output"] == str(target)


def test_a_track_that_needs_nothing_is_reported_unchanged(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(gate, "measured", lambda x, rate: [])
    _, _, said, _ = _run(tmp_path, capsys, "--engine", "route:band=passthrough:3")
    assert (said["changed"], said["model"], said["reason"]) == (False, None, "")


def test_the_report_gives_the_choice_and_the_repairs(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(gate, "measured", lambda x, rate: [("band", "band ends at 4 kHz")])
    t = np.arange(3 * RATE) / RATE
    x = 0.3 * np.sin(2 * np.pi * 200 * t)
    x[: RATE // 2] = np.clip(3 * x[: RATE // 2], -0.5, 0.5)
    _, _, said, _ = _run(tmp_path, capsys, "--engine", "route:band=passthrough:3,clip=declip",
                         sound=x.astype(np.float32))
    assert (said["model"], said["reason"]) == ("passthrough:3", "band ends at 4 kHz")
    assert [step["name"] for step in said["steps"]] == ["declip"]
    assert said["steps"][0]["detail"] == "in 1 of 4 parts"


def test_a_failure_is_an_event_too_and_leaves_no_file(tmp_path, capsys, monkeypatch):
    def fail(self, audio, rate):
        raise engines.EngineError("out of breath")

    monkeypatch.setattr(type(engines.load("passthrough").engine), "process", fail)
    code, steps, said, target = _run(tmp_path, capsys, "--engine", "passthrough")
    assert code == 1 and said["event"] == "failed" and "out of breath" in said["error"]
    assert 100 not in steps and not target.exists()
    assert cli.main(["restore", str(tmp_path / "mic.wav"), "--progress", "--engine", "nosuch"]) == 2
    assert '"event": "failed"' in capsys.readouterr().out


def test_blending_is_judged_by_what_would_cancel():
    x = _noise(2)
    late = np.roll(x, 60)
    for y, blends in ((0.5 * x, True), (x + _noise(2, 0.005)[::-1], True), (late, False), (-x, False)):
        meter = hosts.Blend(RATE)
        meter.add(x, y)
        assert (meter.loss_db() > hosts.BLENDS_ABOVE_DB) is blends


# --- is everything here?

def test_every_engine_says_what_it_needs():
    for scheme in engines.schemes():
        assert scheme in ready.NOTHING or scheme in ready.NEEDS, scheme
    assert not ready.NOTHING & ready.NEEDS.keys()


@pytest.mark.parametrize("spec", ["route", "reuse:laughter", "sidon:cpp", "chain:wpe+dpdfnet",
                                  "keepzero:unipase", "router:lavasr@20", "sidon", "mossformer2"])
def test_what_would_be_downloaded_has_a_size(spec, monkeypatch):
    monkeypatch.setenv("EARSHOT_AUDIOCPP", "")
    monkeypatch.setattr(audiocpp.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(audiocpp.platform, "machine", lambda: "arm64")
    needed = ready.needs(spec)
    assert needed.assets
    for asset in needed.assets:
        assert ready.SIZES[asset.name] > 0
        if asset.path.exists():
            assert asset.path.stat().st_size == ready.SIZES[asset.name], asset.name


def test_check_counts_the_download_and_starts_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EARSHOT_CACHE", str(tmp_path))
    monkeypatch.setenv("EARSHOT_AUDIOCPP", "/bin/echo")
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda *a, **k: pytest.fail("fetched"))
    assert cli.main(["check", "--engine", "reuse:laughter", "--json"]) == 0
    said = json.loads(capsys.readouterr().out)
    assert said["usable"] is True and said["download_bytes"] == 38675712
    assert [m["name"] for m in said["missing"]] == ["audiocpp/reuse-laughter-f32.gguf"]
    assert len(said["weights"]) == 64 and said["models"] == ["reuse:laughter"]


def test_check_says_why_it_cannot_run_here(monkeypatch, capsys):
    monkeypatch.delenv("EARSHOT_AUDIOCPP", raising=False)
    monkeypatch.setattr(audiocpp.platform, "system", lambda: "Linux")
    monkeypatch.setattr(ready, "_installed", lambda module: module != "nara_wpe")
    assert cli.main(["check", "--engine", "chain:wpe+reuse", "--json"]) == 1
    said = json.loads(capsys.readouterr().out)
    assert said["usable"] is False
    assert "earshot[wpe]" in said["problems"][0] and "audio.cpp" in said["problems"][1]
    assert cli.main(["check", "--engine", "nosuch"]) == 1
    assert "nosuch" in capsys.readouterr().out


def test_no_download_is_refused_before_the_network(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EARSHOT_CACHE", str(tmp_path))
    monkeypatch.setenv("EARSHOT_AUDIOCPP", "/bin/echo")
    monkeypatch.setenv("EARSHOT_NO_DOWNLOAD", "")
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda *a, **k: pytest.fail("fetched"))
    sf.write(tmp_path / "mic.wav", _noise(1), RATE)
    assert cli.main(["restore", str(tmp_path / "mic.wav"), "--no-download", "--engine", "reuse"]) == 2
    assert "downloading is disabled" in capsys.readouterr().err


# --- stopping

@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize("files", [1, 3])
def test_stopping_takes_the_child_programs_along_and_leaves_no_file(tmp_path, files):
    slow = tmp_path / "audiocpp"
    slow.write_text(f'#!/bin/sh\necho $$ >> "{tmp_path}/children"\nexec sleep 60\n')
    slow.chmod(0o755)
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    inputs.mkdir()
    for i in range(files):
        sf.write(inputs / f"{i}.wav", _noise(2), RATE)
    code = textwrap.dedent(f"""
        import sys
        from earshot import cli
        from earshot.engines import reuse
        reuse.ensure = lambda asset: "model"
        sys.exit(cli.main(["restore", {str(inputs)!r}, "-o", {str(outputs / "a.wav") if files == 1 else str(outputs)!r},
                           "--engine", "reuse", "--workers", "2", "--progress"]))
    """)
    # Two calls at once, whatever this machine's memory would allow: that is what the
    # test is about, and the limit itself is tested in test_reuse.
    run = subprocess.Popen([sys.executable, "-c", code], text=True, stdout=subprocess.PIPE,
                           env={**os.environ, "EARSHOT_AUDIOCPP": str(slow), "EARSHOT_NO_DOWNLOAD": "1",
                                "EARSHOT_AUDIOCPP_CALLS": "2"})
    children = tmp_path / "children"
    wanted = min(files, 2)
    until = time.monotonic() + 30
    while time.monotonic() < until and not (
            children.exists() and len(children.read_text().split()) == wanted):
        time.sleep(0.05)
    started = [int(pid) for pid in children.read_text().split()]
    run.send_signal(signal.SIGTERM)
    said = run.communicate(timeout=10)[0]
    assert run.returncode == 143
    assert '"event": "stopped"' in said.splitlines()[-1]
    assert len(children.read_text().split()) == wanted  # nothing new was started
    for pid in started:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    assert not outputs.exists() or not list(outputs.iterdir())


@pytest.mark.parametrize("spec", ["route", "reuse:laughter:24000", *route.PICKED_ROUTE.values()])
def test_the_check_knows_a_model_told_to_work_at_a_lower_rate(monkeypatch, spec):
    # `reuse:laughter:24000` is in route's own rules. The check read "laughter:24000" as the
    # name of a model and called route unusable, so a mixing program would not start it.
    monkeypatch.setattr(ready.audiocpp, "offered", lambda: True)
    needed = ready.needs(spec)
    assert not needed.problems
    if "reuse:laughter" in " ".join((spec, *needed.engines)):
        assert reuse.MODELS["laughter"] in needed.assets
