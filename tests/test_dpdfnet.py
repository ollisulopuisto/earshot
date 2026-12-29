"""DPDFNet: the contract, and that clean speech goes through it nearly unchanged."""

import numpy as np
import pytest
from missing import skip_if_missing
from scipy import signal
from test_comb import _voice

from earshot import degrade, engines, fetch
from earshot.engines import dpdfnet

RATE = 48000


def _engine(spec="dpdfnet"):
    with skip_if_missing(spec):
        return engines.load(spec).engine


def test_the_weights_are_pinned():
    for asset in dpdfnet.WEIGHTS.values():
        assert len(asset.sha256) == 64 and "/resolve/main/" not in asset.url


def test_no_download_names_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("EARSHOT_CACHE", str(tmp_path))
    monkeypatch.setenv("EARSHOT_NO_DOWNLOAD", "1")
    with pytest.raises(engines.EngineError, match="dpdfnet8_48khz_hr.onnx"):
        fetch.ensure(dpdfnet.WEIGHTS["dpdfnet"])


@pytest.mark.parametrize("argument", ["loud", "-3", "nan"])
def test_a_nonsense_limit_is_refused(argument):
    with pytest.raises(engines.EngineError, match="attenuation limit"):
        engines.load(f"dpdfnet:{argument}")


@pytest.mark.parametrize("spec", ["dpdfnet", "dpdfnet-small"])
def test_the_real_model_keeps_the_contract(spec):
    from earshot.testing import assert_engine_contract

    assert_engine_contract(_engine(spec))


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_noise_goes_and_the_output_stays_in_place(rate):
    x = _voice(rate, 3.0)
    x[rate : 2 * rate] = 0.0
    y = degrade.noise(x, rate, snr_db=15.0)
    out = _engine().process(y, rate)
    pause = slice(int(1.2 * rate), int(1.8 * rate))
    assert np.mean(out[pause] ** 2) < 0.03 * np.mean(y[pause] ** 2)
    speech = slice(int(0.1 * rate), int(0.9 * rate))
    lag = signal.correlate(out[speech], x[speech], "same", method="fft").argmax()
    assert lag == len(x[speech]) // 2


def test_the_limit_leaves_that_much_noise():
    x = np.zeros(2 * RATE, np.float32)
    y = degrade.noise(_voice(RATE, 2.0), RATE, snr_db=10.0) - _voice(RATE, 2.0)
    assert len(x) == len(y)
    out = _engine("dpdfnet:12").process(y, RATE)
    level = 10 * np.log10(np.mean(out[RATE:] ** 2) / np.mean(y[RATE:] ** 2))
    assert -14 < level < -9


def test_long_audio_is_cut_and_joined_without_a_seam(monkeypatch):
    """Pieces run side by side, one per core. With a model that changes nothing
    the joins must vanish; and the core count must not change the samples."""
    engine = object.__new__(dpdfnet.DPDFNetEngine)
    engine._clean = lambda x: x.copy()
    x = np.random.default_rng(0).standard_normal(int(61.3 * RATE))
    for workers in ("1", "4"):
        monkeypatch.setenv("EARSHOT_NUM_THREADS", workers)
        np.testing.assert_allclose(engine._pieces(x), x, atol=1e-12)
    for length in (dpdfnet.PIECE_S, dpdfnet.PIECE_S + dpdfnet.LEAD_S, 2 * dpdfnet.PIECE_S + 2.001):
        y = x[: int(length * RATE)]
        np.testing.assert_allclose(engine._pieces(y), y, atol=1e-12)


class _Session:
    """Holds back as many frames as the model, and keeps ``share`` of each."""

    def __init__(self, share):
        self.share, self.held, self.heard = share, [], 0

    def run(self, _, given):
        self.heard += 1
        self.held.append(given["spec"] * self.share)
        late = self.held.pop(0) if len(self.held) > dpdfnet.LAG else 0 * given["spec"]
        return late, given["state"]


@pytest.mark.parametrize(("share", "seconds"), [(0.5, 1.2), (0.99, 10.2)])
def test_the_isolator_stops_once_there_is_certainly_too_much_noise(monkeypatch, share, seconds):
    """What was taken out only adds up, so past the limit the rest of the ten seconds
    cannot change the answer. On 51 stretches of 11 recordings it heard 5.8 s of 10."""
    from earshot.engines import gate

    engine = object.__new__(dpdfnet.DPDFNetEngine)
    engine.attenuation_db, engine._inputs, engine._start = 0.0, ("spec", "state"), None
    engine._session = _Session(share)
    monkeypatch.setattr(gate, "_isolator", lambda: engine)
    x = np.random.default_rng(0).normal(0, 0.1, 10 * 48000).astype(np.float32)
    found = gate.isolated(x, 48000)
    assert bool(found) == (share == 0.5)
    assert engine._session.heard <= seconds * 48000 / dpdfnet.HOP


def test_the_gpu_says_the_same(monkeypatch):
    from earshot.engines import mlx_gpu

    if mlx_gpu.mlx() is None:
        pytest.skip("needs earshot[mlx] on an Apple Mac")
    monkeypatch.delenv("EARSHOT_DEVICE", raising=False)
    engine = _engine()
    assert engine._on_gpu is not None
    rng = np.random.default_rng(0)
    t = np.arange(3 * 48000) / 48000
    voice = 0.1 * sum(np.sin(2 * np.pi * 120 * k * t + k) / k for k in range(1, 40)) * (t % 1 < 0.7)
    for x in (voice + 0.01 * rng.standard_normal(len(t)), voice[:20000], 0.5 * rng.random(700)):
        there = engine.process(x, 48000)
        with mlx_gpu.left_alone():
            here = engine.process(x, 48000)
        assert np.abs(here).max() > 1e-4
        assert np.abs(there - here).max() < 1e-5 * np.abs(here).max()


def test_recordings_that_wait_for_the_gpu_go_in_together():
    """Four cost it 1.4 times what one does. The network is replaced: what is tested is who
    gets which answer."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from earshot.engines.dpdfnet_mlx import Together

    began, go, sizes = threading.Event(), threading.Event(), []

    def run(batch):
        sizes.append(len(batch))
        began.set()
        assert go.wait(10)
        return batch * 2

    shared = Together(run, most=3)
    with ThreadPoolExecutor(6) as pool:
        first = pool.submit(shared, np.full(4, 1.0))
        assert began.wait(10)
        rest = [pool.submit(shared, np.full(4 if n < 6 else 7, float(n))) for n in range(2, 7)]
        while len(shared.waiting) < 5:
            assert not any(job.done() for job in rest)
        go.set()
        assert np.array_equal(first.result(10), np.full(4, 2.0))
        for n, job in enumerate(rest, 2):
            assert np.array_equal(job.result(10), np.full(4 if n < 6 else 7, 2.0 * n))
    assert sizes[0] == 1 and sorted(sizes[1:]) == [1, 1, 3]  # the longer one by itself


def test_a_failure_reaches_everyone_who_waited():
    from earshot.engines.dpdfnet_mlx import Together

    def run(batch):
        raise RuntimeError("the GPU gave up")

    shared = Together(run)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="gave up"):
            shared(np.zeros(3))
    assert not shared.waiting


def test_the_processor_takes_over_when_the_gpu_fails(monkeypatch):
    from earshot.engines import mlx_gpu

    engine = dpdfnet.DPDFNetEngine.__new__(dpdfnet.DPDFNetEngine)
    engine.attenuation_db, engine._session = 0.0, _Session(0.5)
    engine._inputs, engine._start = ["spec", "state"], np.zeros(1)

    def fails(_):
        raise RuntimeError("[METAL] Command buffer execution failed")

    engine._on_gpu = fails
    monkeypatch.setattr(mlx_gpu, "wanted", lambda: True)
    x = np.random.default_rng(0).normal(size=48000)
    with pytest.warns(UserWarning, match="GPU"):
        assert np.any(engine.process(x, 48000))
    assert engine._on_gpu is None
