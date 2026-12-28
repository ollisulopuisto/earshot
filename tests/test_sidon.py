"""Sidon's wiring, without the gigabyte of weights.

Sidon (sarulab-speech, MIT) is the research survey's first pick: 48 kHz,
self-reported speaker similarity above Miipher's. Like UniPASE it re-speaks
the signal from SSL features, so `origin` reads near zero by design and the
waveform cannot be compared sample for sample. What can be checked is that
the speech stays where it was in time: the envelope of the output must line
up with the envelope of the input.
"""

import numpy as np
import pytest
from missing import skip_if_missing
from scipy import signal

from earshot import degrade, engines, fetch
from earshot.engines import sidon

RATE = 48000


def test_the_weights_are_pinned_to_a_commit():
    names = {asset.name.rsplit("/", 1)[1] for asset in sidon.ASSETS}
    assert {"feature_extractor_cpu.pt", "decoder_cpu.pt", "preprocessor_config.json"} <= names
    for asset in (*sidon.ASSETS, sidon.CPP_MODEL):
        assert len(asset.sha256) == 64, asset.name
        assert "/resolve/main/" not in asset.url, asset.name


def test_torch_stays_where_sidon_can_load():
    """torch 2.16 removed torch.jit.load, the only way to open Sidon's
    exports. CI installs no torch, so an update past it came up green; the
    declaration is what CI can check. Every extra, because the lock holds one
    torch for all of them."""
    import inspect
    import tomllib
    from pathlib import Path

    from packaging.requirements import Requirement

    if "torch.jit.load(" not in inspect.getsource(sidon):
        pytest.fail("Sidon no longer uses torch.jit.load: lift the torch cap "
                    "in pyproject.toml and dependabot.yml, and drop this test")
    root = Path(__file__).parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = {extra: req for extra, reqs in project["optional-dependencies"].items()
                for req in map(Requirement, reqs) if req.name == "torch"}
    assert "sidon" in declared
    for extra, req in declared.items():
        assert not req.specifier.contains("2.16.0"), extra
    locked = [p["version"] for p in
              tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]
              if p["name"] == "torch"]
    assert locked and all(v.startswith("2.15.") for v in locked)


def test_it_takes_no_options():
    with pytest.raises(engines.EngineError):
        engines.load("sidon:fast")


def test_no_download_names_the_files(tmp_path, monkeypatch):
    monkeypatch.setenv("EARSHOT_CACHE", str(tmp_path))
    monkeypatch.setenv("EARSHOT_NO_DOWNLOAD", "1")
    with pytest.raises(engines.EngineError) as caught:
        fetch.ensure_all(sidon.assets_for("cpu"))
    assert "feature_extractor_cpu.pt" in str(caught.value)


def test_the_audiocpp_result_is_brought_back_in_time_and_level(monkeypatch):
    """That build comes back 7.5 ms late, with its input scaled to a 0.9 peak."""
    def model(command, family, path, audio, rate, **_):
        late = np.concatenate([np.zeros(360, np.float32), audio])
        return late[: len(audio)] * 0.9 / np.abs(audio).max(), rate

    monkeypatch.setattr(sidon.audiocpp, "convert", model)
    x = np.random.default_rng(0).normal(0, 0.05, RATE).astype(np.float32)
    out = sidon.SidonCppEngine("program", "model").process(x, RATE)
    np.testing.assert_allclose(out, x, atol=1e-6)


def _talk(*places, seconds=20.0, rate=48000):
    """A buzz for a second at each of ``places``, silence elsewhere."""
    x = np.zeros(int(seconds * rate), dtype=np.float32)
    t = np.arange(rate) / rate
    for start in places:
        buzz = 0.1 * np.sign(np.sin(2 * np.pi * (110 + start) * t)) * np.hanning(rate)
        x[int(start * rate):int(start * rate) + rate] = buzz
    return x


@pytest.fixture
def heard(monkeypatch):
    """Lengths of what the model was given; it answers with its input, 360 samples late."""
    lengths = []

    def model(command, family, weights, audio, rate, **options):
        lengths.append(len(audio) / rate)
        late = np.concatenate([np.zeros(sidon.DELAY, np.float32), audio])
        return late * np.float32(0.9 / np.abs(audio).max()), sidon.OUTPUT_RATE

    monkeypatch.setattr(sidon.audiocpp, "convert", model)
    return lengths


def test_long_silence_is_not_sent_and_nothing_moves(heard):
    """Of a real call 54 % was pauses of over two seconds, and Sidon was two thirds of
    the time a minute took (2026-12-28)."""
    x = _talk(2, 10, 17)
    y = sidon.SidonCppEngine("cmd", "weights").process(x, 48000)
    assert len(heard) == 1 and heard[0] < 7  # in one go, so that it hears the context
    assert len(y) == len(x)
    assert np.abs(y - x).max() < 1e-4
    assert np.abs(y[5 * 48000:8 * 48000]).max() == 0


def test_speech_without_long_silence_is_sent_whole(heard):
    x = _talk(0, 1, 2.5, 4, seconds=5.0)
    sidon.SidonCppEngine("cmd", "weights").process(x, 48000)
    assert heard[0] == pytest.approx(5.01, abs=0.001)


def test_a_noisy_floor_is_not_silence(heard):
    x = _talk(2, 17) + np.random.default_rng(0).normal(0, 0.003, 20 * 48000).astype(np.float32)
    sidon.SidonCppEngine("cmd", "weights").process(x, 48000)
    assert heard[0] == pytest.approx(20.01, abs=0.001)


def test_nothing_but_murmur_far_down_comes_back_silent(heard):
    x = 1e-4 * _talk(2)
    y = sidon.SidonCppEngine("cmd", "weights").process(x, 48000)
    assert heard == [] and np.abs(y).max() == 0


def _engine(spec="sidon"):
    with skip_if_missing(spec):
        return engines.load(spec).engine


@pytest.mark.parametrize("spec", ["sidon", "sidon:cpp"])
def test_the_real_model_keeps_the_contract(spec):
    from earshot.testing import assert_engine_contract

    assert_engine_contract(_engine(spec))


def test_both_builds_say_the_same():
    """0.989 on 2026-12-24. With half a second of padding instead of 10 ms it was 0.886:
    how much silence follows changes how Sidon speaks all of it."""
    from earshot import probes

    x = degrade.by_name("narrowband-voip").apply(probes.default_material(RATE, 4.0), RATE)
    a, b = (_engine(s).process(x, RATE) for s in ("sidon", "sidon:cpp"))
    assert np.corrcoef(a, b)[0, 1] > 0.97


def test_the_speech_stays_where_it_was():
    """A resynthesiser can return the right number of samples and still
    shift the speech; the envelope's cross-correlation peak must sit within
    10 ms of zero."""
    engine = _engine()
    from earshot import probes

    x = probes.default_material(RATE, 4.0)
    damaged = degrade.by_name("narrowband-voip").apply(x, RATE)
    y = engine.process(damaged, RATE)

    def envelope(a):
        sos = signal.butter(4, 30.0, fs=RATE, output="sos")
        return signal.sosfiltfilt(sos, np.abs(a))

    a, b = envelope(damaged), envelope(y)
    lags = signal.correlation_lags(len(b), len(a))
    lag = lags[np.argmax(signal.correlate(b - b.mean(), a - a.mean(), method="fft"))]
    assert abs(lag) < 0.010 * RATE, f"speech moved by {lag / RATE * 1000:.1f} ms"


@pytest.mark.parametrize("spec", ["sidon", "sidon:cpp"])
def test_real_speech_is_not_moved_by_a_millisecond(spec, ears):
    """It came back 2.4 ms early until 2026-12-25, which the contract's 10 ms let pass:
    unheard by itself, a comb filter when mixed with the input or another microphone.
    The median over speakers and bands, because one clip's reading strays by 1 ms."""
    import soundfile as sf

    from earshot.testing import _peak_lag

    engine = _engine(spec)
    smooth = signal.butter(2, 60.0, fs=RATE, output="sos")
    lags = []
    for speaker in ("p008", "p001"):
        x, rate = sf.read(ears(speaker), dtype="float32", frames=6 * RATE)
        assert rate == RATE
        y = engine.process(x, RATE)
        for band in ((300, 1000), (1000, 2000), (2000, 3400)):
            sos = signal.butter(4, band, "band", fs=RATE, output="sos")
            a, b = (signal.sosfiltfilt(smooth, np.abs(signal.sosfiltfilt(sos, v)))
                    for v in (x, y))
            lags.append(_peak_lag(a, b)[0])
    assert abs(np.median(lags)) < 0.001 * RATE, f"moved by {lags} samples"
