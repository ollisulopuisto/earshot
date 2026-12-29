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
    def model(command, family, path, pieces, rate, **_):
        starts.append(len(pieces))
        late = [np.concatenate([np.zeros(360, np.float32), audio]) for audio in pieces]
        return [(y[: len(x)] * 0.9 / np.abs(x).max(), rate)
                for x, y in zip(pieces, late, strict=True)]

    starts = []
    monkeypatch.setattr(sidon.audiocpp, "convert_all", model)
    x = np.random.default_rng(0).normal(0, 0.05, RATE).astype(np.float32)
    engine = sidon.SidonCppEngine("program", "model")
    np.testing.assert_allclose(engine.process(x, RATE), x, atol=1e-6)
    minutes = [x, np.zeros(RATE, np.float32), 0.1 * x[:9000]]
    for given, out in zip(minutes, engine.process_all(minutes, RATE), strict=True):
        np.testing.assert_allclose(out, given, atol=1e-6)
    assert starts == [1, 2], "one start for all, and none for silence"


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


def test_a_minute_goes_in_with_its_pauses_as_they_are(monkeypatch):
    """Pauses sent as one second made Sidon end a sentence with a sizzle above 12 kHz, 10 dB
    over the released version. The owner heard it (VKP4, 2026-12-28)."""
    from earshot.engines import audiocpp, sidon

    sent = []

    def convert_all(command, family, model, pieces, rate, **options):
        sent.extend(map(len, pieces))
        return [(np.zeros(len(x) + sidon.DELAY, np.float32), rate) for x in pieces]

    monkeypatch.setattr(audiocpp, "convert_all", convert_all)
    x = np.zeros(20 * 48000, np.float32)
    x[48000:2 * 48000] = x[-48000:] = 0.1
    y = sidon.SidonCppEngine("/bin/echo", "model.gguf").process(x, 48000)
    assert y.shape == x.shape and sent == [len(x) + 480]


@pytest.mark.parametrize("rate", [16000, 48000])
def test_a_small_machine_gets_short_pieces_joined_where_it_is_quiet(monkeypatch, rate):
    """A minute at once takes 4.5 GB of the GPU's memory, 15 s take 2.8 (M1 Max, 2026-12-29)."""
    from earshot import memory
    from earshot.engines import audiocpp, sidon

    given = []

    def echo(command, family, model, pieces, rate, **options):
        given.extend(len(p) / rate for p in pieces)
        made = []
        for p in pieces:
            y = sidon.resample(p, rate, 48000) if rate != 48000 else p
            peak = np.abs(p[: -rate // 100]).max()
            made.append((np.concatenate([np.zeros(sidon.DELAY), y * 0.9 / peak]).astype("f4"), 48000))
        return made

    monkeypatch.setattr(audiocpp, "convert_all", echo)
    engine = sidon.SidonCppEngine("program", "model")
    t = np.arange(50 * rate) / rate
    # A pause of 0.3 s in every 4 s, and different loudness from one stretch to the next.
    x = (np.sin(2 * np.pi * 200 * t) * (t % 4 < 3.7) * (0.1 + 0.05 * (t // 10))).astype("f4")
    monkeypatch.setattr(memory, "is_small", lambda: False)
    whole = engine.process(x, rate)
    assert len(given) == 1
    given.clear()
    monkeypatch.setattr(memory, "is_small", lambda: True)
    short = engine.process_all([x, x[: 5 * rate]], rate)
    assert len(given) >= 5 and max(given) <= sidon.SMALL_S + 0.02
    assert [len(y) for y in short] == [len(x), 5 * rate]
    assert np.abs(short[0] - whole).max() < 0.01


def test_the_cuts_are_in_the_pauses():
    from earshot.engines import sidon

    rate, t = 16000, np.arange(50 * 16000) / 16000
    x = np.sin(2 * np.pi * 200 * t) * (t % 4 < 3.7)
    cuts = sidon.cuts(x, rate, 15.0)
    assert np.all(np.diff([0, *cuts, len(x)]) <= 15 * rate)
    assert all(x[c] == 0 and x[c - 160] == 0 for c in cuts)
    assert sidon.cuts(x[: 15 * rate], rate, 15.0) == []
