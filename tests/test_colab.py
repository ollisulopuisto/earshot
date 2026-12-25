"""The Colab driver: what it will run, before it runs anything.

`plan` is the only place `colab` commands are built, and `--dry-run` prints
exactly its output — the pattern from the podcast repo's colab-transcribe.
These tests hold the two properties that matter: nothing of the owner's
leaves this machine unless asked for by name, and the VM runs the exact
commit that was checked here, not whatever a branch points at by then.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


colab = _load("colab")
job = _load("colab_job")

SHA = "0123456789abcdef0123456789abcdef01234567"


SCRATCH = Path("/scratch")


def _plan(**overrides):
    options = dict(
        session="earshot", gpu="T4", commit=SHA, run="uv run earshot bench",
        result="out/colab", out=Path("/tmp/x"), extras=("universr",),
        ears=("p001",), upload=(), keep=False,
    )
    options.update(overrides)
    return colab.plan(colab.Options(**options), SCRATCH)


def _verb(command):
    """The colab subcommand, after the global options."""
    return command[3] if command[0] == "colab" else None


def _flat(commands):
    return [" ".join(map(str, c)) for c in commands]


def test_a_vm_is_made_first_and_stopped_last():
    commands = _plan()
    assert _verb(commands[0]) == "new" and "T4" in commands[0]
    assert _verb(commands[-1]) == "stop"


def test_keep_leaves_the_vm_running():
    assert all(_verb(c) != "stop" for c in _plan(keep=True))


def test_nothing_is_uploaded_unless_named():
    """The default material is EARS, fetched on the VM from its public
    release. The owner's voices go up only when listed with --upload."""
    assert not any(_verb(c) == "upload" for c in _plan())
    uploading = _plan(upload=(Path("material/local/x.wav"),))
    assert any(_verb(c) == "upload" for c in uploading)


def test_the_vm_is_told_the_commit_not_the_branch():
    joined = " ".join(_flat(_plan()))
    assert f"EARSHOT_COMMIT={SHA}" in joined


def test_the_job_gets_its_settings_and_a_long_timeout():
    (job_call,) = [c for c in _plan() if _verb(c) == "exec"]
    assert job_call[job_call.index("-f") + 1].endswith("colab_job.py")
    assert float(job_call[job_call.index("--timeout") + 1]) >= 3600
    envs = {job_call[i + 1].split("=", 1)[0] for i, a in enumerate(job_call) if a == "--env"}
    assert {"EARSHOT_COMMIT", "EARSHOT_RUN", "EARSHOT_RESULT", "EARSHOT_EXTRAS",
            "EARSHOT_EARS"} <= envs


def test_results_come_back_as_one_file():
    downloads = [c for c in _plan() if _verb(c) == "download"]
    assert len(downloads) == 1
    assert downloads[0][-2] == job.RESULT_TAR


def test_an_unpushed_commit_is_refused(monkeypatch):
    """The VM clones from GitHub. A commit that is not there would fail on
    the VM after a GPU was paid for, or — worse — a branch name would run
    something other than what was tested here."""
    monkeypatch.setattr(colab, "_on_origin", lambda sha: False)
    with pytest.raises(SystemExit) as caught:
        colab.check_pushed(SHA)
    assert "push" in str(caught.value)


@pytest.mark.parametrize(
    "found, expected",
    [
        ("p008/freeform_speech_01.wav", "p008 freeform 01.wav"),
        ("p001/freeform_speech_02.wav", "p001 freeform 02.wav"),
        ("p008/rainbow_03_regular.wav", None),
    ],
)
def test_ears_files_get_the_names_the_listening_plan_uses(found, expected):
    assert job.freeform_name(found) == expected


def test_every_colab_call_uses_application_default_credentials():
    """The tool's default login wants a code pasted from a browser, which an
    unattended run cannot give; this machine's colab use goes through ADC."""
    for command in _plan(upload=(Path("x"),)):
        if command[0] == "colab":
            assert command[1:3] == ["--auth", "adc"], command


def test_a_failed_step_still_stops_the_vm(monkeypatch):
    """A VM left running holds the GPU quota, and with --upload it holds the
    owner's audio too."""
    ran = []

    def fake_run(command, **_):
        ran.append(command)
        failed = _verb(command) == "exec"
        return type("Done", (), {"returncode": 1 if failed else 0})()

    monkeypatch.setattr(colab.subprocess, "run", fake_run)
    assert colab.execute(_plan(), session="earshot", keep=False) == 1
    assert _verb(ran[-1]) == "stop"
    assert not any(_verb(c) == "download" for c in ran)


def test_ctrl_c_stops_the_vm_too(monkeypatch):
    """Six hours is a long time to wait, and Ctrl-C left the VM running with
    whatever had been uploaded to it."""
    ran = []

    def fake_run(command, **_):
        ran.append(command)
        if _verb(command) == "exec":
            raise KeyboardInterrupt
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(colab.subprocess, "run", fake_run)
    with pytest.raises(KeyboardInterrupt):
        colab.execute(_plan(), session="earshot", keep=False)
    assert _verb(ran[-1]) == "stop"
    ran.clear()
    with pytest.raises(KeyboardInterrupt):
        colab.execute(_plan(), session="earshot", keep=True)
    assert not any(_verb(c) == "stop" for c in ran)


@pytest.mark.parametrize("fails", [False, True])
def test_no_copy_of_the_recordings_stays_on_this_machine(tmp_path, monkeypatch, fails):
    """The upload is packed into a file here first. It was left in the shared
    temporary folder, under a name anyone could guess, after every run."""
    packed = []

    def fake_run(command, **_):
        if command[0] == "tar" and command[1] == "-cf":
            packed.append(Path(command[2]))
            packed[0].write_bytes(b"a voice")
            assert packed[0].parent.stat().st_mode & 0o077 == 0
        failed = fails and _verb(command) == "exec"
        return type("Done", (), {"returncode": int(failed), "stdout": SHA})()

    monkeypatch.setattr(colab.subprocess, "run", fake_run)
    monkeypatch.setattr(colab, "check_pushed", lambda sha: None)
    monkeypatch.setattr(colab.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["colab.py", "--upload", "material/local/x.wav",
                                      "--out", str(tmp_path / "out")])
    assert colab.main() == int(fails)
    assert packed and list(tmp_path.iterdir()) == []


def test_a_result_that_does_not_unpack_is_kept(tmp_path, monkeypatch):
    """By then the VM is about to be stopped: the file is all there is."""
    def fake_run(command, **_):
        if _verb(command) == "download":
            Path(command[-1]).write_bytes(b"six hours of work")
        return type("Done", (), {"returncode": int(command[:2] == ["tar", "-xf"]), "stdout": SHA})()

    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(colab.subprocess, "run", fake_run)
    monkeypatch.setattr(colab, "check_pushed", lambda sha: None)
    monkeypatch.setattr(sys, "argv", ["colab.py", "--out", str(out)])
    assert colab.main() == 1
    assert [p.read_bytes() for p in out.iterdir()] == [b"six hours of work"]


def test_a_stale_result_cannot_pass_for_a_new_one(tmp_path, monkeypatch):
    """`colab exec` returns success even when the job raises — the kernel
    swallows the exit — so the result file is what proves a run finished.
    One left by an earlier run on the same VM must be gone before this run
    starts, or a failed run downloads it as if it were new."""
    stale = tmp_path / "result.tar"
    stale.write_bytes(b"old")
    monkeypatch.setattr(job, "RESULT_TAR", str(stale))
    job.clear_result()
    assert not stale.exists()


def test_the_default_extras_install_on_colab():
    """deepfilterlib has no wheel for Colab's Python 3.13 and needs a Rust
    build there (measured on the first run, 2026-10-02)."""
    assert "deepfilternet" not in colab.DEFAULT_EXTRAS


def test_the_vm_uses_the_allocator_that_does_not_fragment():
    """The second T4 run died of fragmentation: 3.44 GiB reserved but
    unallocated, 2.2 GiB asked for, 0.86 GiB free."""
    assert job.GPU_ENV["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


def test_audiosr_gets_its_own_python_only_when_asked():
    def env(commands):
        (call,) = [c for c in commands if _verb(c) == "exec"]
        return dict(call[i + 1].split("=", 1) for i, a in enumerate(call) if a == "--env")

    assert env(_plan())["EARSHOT_AUDIOSR"] == ""
    assert env(_plan(audiosr=True))["EARSHOT_AUDIOSR"] == "1"
