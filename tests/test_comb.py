"""The joint hum fit: what it removes, and that it abstains without hum."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from earshot import degrade, engines, probes
from earshot.engines import comb, gate
from earshot.engines.dehum import DehumEngine, LockedDehumEngine
from earshot.testing import assert_engine_contract

RATE = 16000


def _voice(rate=RATE, seconds=6.0):
    """Gliding harmonics in half-second syllables, with pauses, over a little noise."""
    t = np.arange(int(rate * seconds)) / rate
    phase = 2 * np.pi * np.cumsum(
        130 + 20 * np.sin(2 * np.pi * 0.71 * t) + 15 * np.sin(2 * np.pi * 0.43 * t + 1)) / rate
    tone = sum(np.sin(k * phase + k * k) / k for k in range(1, 12))
    syllables = np.clip(3 * np.sin(2 * np.pi * 0.9 * t), 0, 1)
    noise = 3e-4 * np.random.default_rng(0).normal(size=len(t))
    return (0.1 * tone * syllables + noise).astype(np.float32)


def _buzz(x, rate, **changes):
    settings = {"level_db": -36.0, "harmonics": 60, "slope_db": -3.0, "odd_only": True}
    return degrade.mains(x, rate, **{**settings, **changes})


def _left(out, damaged, x):
    clean = x.astype(np.float64)
    return 10 * np.log10(np.sum((out - clean) ** 2) / np.sum((damaged - clean) ** 2))


def test_it_keeps_the_contract():
    assert_engine_contract(LockedDehumEngine())


@pytest.mark.parametrize(("mains", "rate"), [(50.0, 16000), (60.0, 16000), (50.0, 44100)])
def test_buzz_is_removed_at_either_mains_frequency(mains, rate):
    x = _voice(rate)
    y = _buzz(x, rate, mains_hz=mains)
    engine = LockedDehumEngine()
    assert _left(engine.process(y, rate), y, x) < -15
    assert engine.found["nominal"] == mains
    assert _left(DehumEngine(mains).process(y, rate), y, x) > -8  # what it replaces


# Eight samples, from the 5000th on and 12000 apart, of the hum that the fit found in
# ``_buzz(_voice())`` before 2026-12-25, when it was made faster. The results in
# ``results/`` were measured with that one.
FOUND = {
    50.0: [1.4197656025758227e-3, -1.0047761697007263e-3, -7.268154937091983e-4,
           1.7876149051349898e-3, -1.3526065029427653e-5, -7.053241501770035e-3,
           -1.7928428925801819e-4, -1.4349534473778844e-3],
    60.0: [2.515503430538073e-3, -1.0003114544546259e-3, -2.938892036207117e-3,
           -2.6415065882634432e-3, -2.532814323532027e-3, -1.2574583534848602e-4,
           4.404134661285737e-3, 1.5426959191234008e-3],
}


@pytest.mark.parametrize("mains", FOUND)
def test_the_hum_found_is_the_one_the_stored_results_were_measured_with(mains):
    y = _buzz(_voice(), RATE, mains_hz=mains).astype(float)
    hum = comb.strongest(y, RATE)
    assert hum.nominal == mains and hum.harmonics == list(range(1, 60, 2))
    off = np.abs(hum.wave[5000::12000] - FOUND[mains]).max()
    assert off < 1e-6 * np.sqrt(np.mean(y**2))  # -120 dB; -230 dB measured


def test_a_signal_is_read_between_its_samples_as_scipy_reads_it():
    from scipy import ndimage

    x = np.random.default_rng(0).normal(size=5000)
    where = np.r_[np.linspace(0, len(x) - 1, 7919), 0.0, 1.5, len(x) - 1.5, len(x) - 1]
    slowly = ndimage.map_coordinates(x, [where], order=3, mode="nearest")
    assert np.abs(comb._sound(x, RATE).at(where) - slowly).max() < 1e-10


def test_a_track_that_nothing_turns_is_read_only_once(monkeypatch):
    """Most are not, in a recording without hum. The frames read first then serve every
    number of harmonics; until 2026-12-25 each of them read the signal again."""
    read, frames = [], comb._frames
    monkeypatch.setattr(comb, "_frames", lambda *a: read.append(a) or frames(*a))
    sound = comb._sound(np.random.default_rng(5).normal(size=6 * RATE), RATE)
    straight = 50.0 * np.arange(6 * RATE) / RATE
    found = comb._lock(sound, straight, 50.0, (8, 16, 32, 64))
    assert np.array_equal(found.phase, straight)
    assert len(read) == 1


def test_a_fast_drift_is_followed():
    x = _voice()
    for seed in (1, 2, 3):
        y = _buzz(x, RATE, drift_hz=0.3, seed=seed)
        assert _left(LockedDehumEngine(50.0).process(y, RATE), y, x) < -12, seed


def test_speech_without_hum_comes_back_bit_for_bit():
    for x, rate in ((_voice(), RATE), (probes.default_material(48000, 4.0), 48000)):
        assert comb.strongest(np.asarray(x, float), rate) is None
        assert np.array_equal(LockedDehumEngine().process(x, rate), x)


def test_a_held_note_is_not_hum():
    t = np.arange(4 * RATE) / RATE
    for pitch in (110, 130, 175, 220):
        note = 0.1 * sum(np.sin(2 * np.pi * k * pitch * t) / k**2 for k in range(1, 30))
        note += 1e-4 * np.random.default_rng(0).normal(size=len(t))
        assert comb.strongest(note, RATE) is None, pitch


def test_a_lone_tone_falls_back_on_the_first_version():
    x = _voice()
    y = degrade.mains(x, RATE, level_db=-20.0, harmonics=1)
    engine = LockedDehumEngine()
    assert _left(engine.process(y, RATE), y, x) < -10
    assert engine.found["harmonics"] == [1]


def test_asking_the_lowest_harmonics_first_changes_only_the_time():
    single = DehumEngine()
    y = degrade.hum(_voice(), RATE, level_db=-20.0, harmonics=3)
    whole, found = single.treat(y, RATE)
    assert {1, 2} & set(found["harmonics"])
    early, same = single.treat(y, RATE, 2)
    assert np.array_equal(early, whole) and same == found
    x = probes.default_material(48000, 4.0)  # a voice it takes for higher harmonics
    assert single.treat(x, 48000)[1]["harmonics"]
    out, found = single.treat(x, 48000, 2)
    assert np.array_equal(out, x) and found["harmonics"] == []


def test_short_silent_and_broken_input_is_survived():
    for x in (np.zeros(RATE * 3, np.float32), np.zeros(0, np.float32),
              _voice(seconds=1.0), np.full(RATE * 3, 0.1, np.float32)):
        out = LockedDehumEngine().process(x, RATE)
        assert len(out) == len(x) and np.all(np.isfinite(out))
    gated = _buzz(_voice(), RATE)
    gated[RATE : 3 * RATE] = 0.0  # a platform's gate silences the hum too
    out = LockedDehumEngine().process(gated, RATE)
    assert np.all(np.isfinite(out))


def test_the_gate_hears_a_buzz_no_single_harmonic_gives_away():
    x = _voice()
    assert "hum" not in [kind for kind, _ in gate.findings(x, RATE)]
    y = _buzz(x, RATE, level_db=-46.0)
    assert "hum" in [kind for kind, _ in gate.findings(y, RATE)]


def test_the_first_version_is_still_there():
    assert engines.load("dehum:50@1").engine.name == "dehum(50)"
    assert engines.load("dehum:50").engine.name == "dehum(50, locked)"


def test_reconstructing_a_mains_cycle_ignores_frames_with_zero_weight(monkeypatch):
    nominal = 50.0
    phase = np.linspace(0, 180 * nominal, 180 * 2000)
    centres = np.arange(4, phase[-1], comb.HOP)
    lines = np.full((len(centres), 3), 0.01 + 0.005j)
    weight = np.full_like(lines.real, 1e5)
    evidence = np.full(3, comb.EVIDENCE * 2)
    # Start at the end of the fit so this counts only the reconstruction work.
    monkeypatch.setattr(comb, "fit", lambda *_: (phase, evidence, (centres, lines, weight)))
    sizes, exp = [], np.exp

    def count_exp(x):
        sizes.append(x.size)
        return exp(x)

    monkeypatch.setattr(comb.np, "exp", count_exp)
    hum = comb._estimate(None, nominal)
    assert hum.harmonics == [1, 2, 3]
    assert hum.wave.shape == phase.shape and np.isfinite(hum.wave).all()
    assert np.max(np.abs(hum.wave)) > 0.02
    radius = 40 * comb.STRENGTH_S * nominal / 2
    assert max(sizes) <= int(2 * radius / comb.HOP) + 1
def test_many_harmonics_are_not_all_held_at_once(monkeypatch):
    """One minute of a call took 4 GB: every harmonic's own wave was kept until the last.
    Then 1.4 GB, 60 times the recording: each worker still held a whole minute."""
    import tracemalloc

    from earshot.engines import dehum

    monkeypatch.setenv("EARSHOT_NUM_THREADS", "9")
    rate = 16000
    t = np.arange(20 * rate) / rate
    x = np.random.default_rng(0).normal(0, 1e-3, len(t))
    x += sum(0.01 * np.sin(2 * np.pi * 50 * k * t + k) for k in range(1, 61))
    engine = dehum.DehumEngine()
    tracemalloc.start()
    y, found = engine.treat(x, rate)
    peak = tracemalloc.get_traced_memory()[1] / (8 * len(x))
    tracemalloc.stop()
    assert len(found["harmonics"]) == 60 and y.std() < 0.1 * x.std()
    assert peak < 25, f"{peak:.0f} times the recording"


@pytest.mark.parametrize("seconds", [0.6, 1.0, 7.013])
def test_a_harmonic_is_brought_down_the_same_in_pieces_as_at_once(seconds):
    from earshot.engines import dehum

    rate = 16000
    n, block = round(seconds * rate), 160
    x = np.random.default_rng(1).normal(size=n)
    phase = 2 * np.pi * 50.03 * np.arange(1, n + 1) / rate
    odd = block | 1
    whole = np.pad(x * np.exp(-3j * phase), 2 * odd, mode="reflect")
    for _ in range(2):
        whole = dehum._moving_average(whole, odd)
    whole = whole[2 * odd :][:n]
    whole = np.array([whole[a : a + block].mean() for a in range(0, n, block)])
    assert np.allclose(dehum._baseband(x, phase, 3, block), whole, rtol=0, atol=1e-12)


@pytest.mark.parametrize("nominal", [50.0, 60.0])
def test_the_quietest_moment_is_never_under_the_hum(nominal):
    t = np.arange(30 * RATE) / RATE
    hum = 1e-3 * sum(np.sin(2 * np.pi * nominal * k * t + k * k) / k for k in range(1, 20))
    level = 10 * np.log10(np.mean(hum**2))
    talk = np.random.default_rng(0).standard_normal(len(t)) * 0.1 * (t % 5 < 4)
    assert abs(comb.at_most(hum + talk, RATE) - level) < 0.5
    assert comb.at_most(hum + talk + 0.01, RATE) < level + 0.5  # an offset is not hum
    assert comb.at_most(np.zeros(RATE), RATE) < -190


def test_the_gpu_is_left_to_the_models_and_to_those_who_ask(monkeypatch):
    from earshot.engines import mlx_gpu

    monkeypatch.setattr(mlx_gpu, "mlx", lambda: object())
    monkeypatch.delenv("EARSHOT_DEVICE", raising=False)
    assert mlx_gpu.wanted()
    with mlx_gpu.left_alone():
        assert not mlx_gpu.wanted()
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(mlx_gpu.wanted).result(), "another recording has its own say"
    with mlx_gpu.left_alone(False):
        assert mlx_gpu.wanted()
    monkeypatch.setenv("EARSHOT_DEVICE", "cpu")
    assert not mlx_gpu.wanted()


def test_without_mlx_the_processor_does_it(monkeypatch):
    from earshot.engines import mlx_gpu

    monkeypatch.setattr(mlx_gpu, "mlx", lambda: None)
    assert comb._sound(np.zeros(RATE), RATE).on_gpu is None


@pytest.mark.parametrize("rate", [8000, 44100, 48000])
def test_the_gpu_finds_the_same_hum(monkeypatch, rate):
    from earshot.engines import mlx_gpu

    monkeypatch.delenv("EARSHOT_DEVICE", raising=False)
    if mlx_gpu.mlx() is None:
        pytest.skip("needs earshot[mlx] on an Apple Mac")
    t = np.arange(12 * rate) / rate
    phase = 50 * t + 0.02 * np.sin(2 * np.pi * t / 9)
    x = 1e-3 * sum(np.cos(2 * np.pi * k * phase + k * k) / k for k in range(1, 30))
    x += np.random.default_rng(0).standard_normal(len(t)) * 0.02 * (t % 3 < 2)
    with mlx_gpu.left_alone():
        by_hand = comb._sound(x, rate)
    there = comb._sound(x, rate)
    assert there.on_gpu is not None and by_hand.on_gpu is None
    one, two = (comb._frames(sound, phase, 60) for sound in (by_hand, there))
    np.testing.assert_array_equal(one.centres, two.centres)
    # 32 bits have a noise of their own, 130 dB under the sound.
    np.testing.assert_allclose(two.lines, one.lines, rtol=0, atol=3e-7 * np.abs(x).max())
    np.testing.assert_allclose(two.between, one.between, rtol=1e-3, atol=1e-12)

    with ThreadPoolExecutor(4) as pool:  # `route` hears four stretches at once
        found = list(pool.map(lambda _: comb.strongest(x, rate), range(4)))
    with mlx_gpu.left_alone():
        want = comb.strongest(x, rate)
    for hum in found:
        assert hum.harmonics == want.harmonics
        assert np.abs(hum.wave - want.wave).max() < 1e-3 * np.abs(want.wave).max()
