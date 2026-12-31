"""A gate: restore only what is damaged, leave clean audio alone.

Both lead candidates harm clean podcast audio (pp53 bench, 2026-10-03:
UniPASE −3.47 dB, Sidon −4.46 dB of log-spectral distance on clean input, mean of six).
The gate decides from cheap measurements whether the input needs a
generative engine at all. Its first detectors are the ones measured to
separate damage from clean pp53 audio — a band edge under 10 kHz, flat-topped
clipping, gated digital silence — and it is honest that hiss and room
reverberation are invisible to all three.
"""

import numpy as np
import pytest
from scipy import signal

from earshot import degrade, engines
from earshot.engines import gate
from earshot.engines import route as route_engine

RATE = 48000


@pytest.fixture(autouse=True)
def _no_dnsmos_on_synthetic(request, monkeypatch):
    """DNSMOS rightly reads the synthetic test voice as poor speech; the
    mechanics are tested without it, and DNSMOS on real speech below."""
    if "real_speech" not in request.keywords:
        from earshot import quality

        monkeypatch.setattr(quality, "available", lambda: False)
        monkeypatch.setattr(gate, "_isolator", lambda: None)


def _voice(seconds=4.0):
    rng = np.random.default_rng(3)
    t = np.arange(int(seconds * RATE)) / RATE
    # Harmonics falling about 12 dB an octave, as a voice's do. With a flat
    # 1/k series, the clipping inside narrowband-voip regenerated harmonics up
    # to 12.9 kHz; real pp53 speech under the same damage reads 4.3-6.4 kHz.
    x = sum(np.sin(2 * np.pi * k * 130 * t) / k**2 for k in range(1, 120) if k * 130 < 20000)
    x = x * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    # A room tone, so nothing is empty: low-passed, as a real room's is. White
    # noise here would be hiss, which the gate now detects by its flatness.
    tone = signal.sosfilt(signal.butter(2, 400.0, fs=RATE, output="sos"),
                          rng.standard_normal(len(t)))
    x = x + 0.002 * tone / np.std(tone)
    return (0.1 * x / np.abs(x).max()).astype(np.float32)


class Marker:
    """Stands in for a generative engine; says that it ran."""

    name = "marker"

    def __init__(self):
        self.calls = 0

    def process(self, audio, rate):
        self.calls += 1
        return np.asarray(audio, dtype=np.float32) * 0.5


def test_clean_full_band_audio_is_passed_through_untouched():
    inner = Marker()
    x = _voice()
    out = gate.GateEngine(inner).process(x, RATE)
    np.testing.assert_array_equal(out, x)
    assert inner.calls == 0


def test_a_clean_file_is_not_judged_by_the_file_beside_it():
    """`restore` hands several files to one engine at once. What it remembers of
    the last verdict is for reading afterwards: another file's may already be there."""
    class Shared(gate.GateEngine):
        last_reasons = property(lambda self: ["another file's"], lambda self, _: None)

    inner, x = Marker(), _voice()
    np.testing.assert_array_equal(Shared(inner).process(x, RATE), x)
    assert inner.calls == 0


@pytest.mark.parametrize("damage", ["telephone band", "landline", "wideband-voip"])
def test_a_missing_band_sends_it_to_the_engine(damage):
    """A plain telephone band, not narrowband-voip: that recipe clips after
    band-limiting, and on this strongly harmonic test voice the clipping
    refills the top to 13.4 kHz — the detector's known blind spot, recorded
    in the gate's docstring. Real pp53 speech under it read 4.3-6.4 kHz."""
    inner = Marker()
    x = _voice()
    y = (degrade.band_limit(x, RATE, 300.0, 3400.0) if damage == "telephone band"
         else degrade.by_name(damage).apply(x, RATE))
    gate.GateEngine(inner).process(y, RATE)
    assert inner.calls == 1


def test_clipping_sends_it_to_the_engine():
    inner = Marker()
    gate.GateEngine(inner).process(degrade.overload(_voice(), RATE, 12.0), RATE)
    assert inner.calls == 1


def test_gated_silence_sends_it_to_the_engine():
    inner = Marker()
    x = _voice()
    x[: RATE] = 0.0
    gate.GateEngine(inner).process(x, RATE)
    assert inner.calls == 1


def test_the_reasons_are_reported():
    y = degrade.band_limit(_voice(), RATE, 300.0, 3400.0)
    assert "band" in " ".join(gate.reasons(y, RATE))
    assert gate.reasons(_voice(), RATE) == []


def test_it_loads_around_any_engine_and_keeps_the_contract():
    loaded = engines.load("gate:passthrough")
    assert loaded.engine.name == "gate(passthrough)"
    from earshot.testing import assert_engine_contract

    assert_engine_contract(loaded.engine)


def test_dnsmos_weights_are_pinned():
    from earshot import quality

    (asset,) = quality.ASSETS
    assert len(asset.sha256) == 64
    assert "/raw/master/" not in asset.url and "/raw/main/" not in asset.url


@pytest.mark.real_speech
def test_hiss_and_room_reach_the_engine_when_quality_is_available(ears, monkeypatch):
    """The first detectors were blind to both (0/5 on pp53). DNSMOS measured
    room at SIG 1.22-2.25 against clean 2.62-3.51, and hiss at BAK
    2.64-3.64 against clean 3.55-3.95 (five pp53 excerpts, 2026-10-04)."""
    import soundfile as sf

    from earshot import quality

    if not quality.available():
        pytest.skip("DNSMOS needs onnxruntime and its weights")
    x, rate = sf.read(ears("p008"), dtype="float32")
    assert gate.reasons(x, rate) == []
    # Neither is for the isolator to say, which has a test of its own and is the slowest.
    monkeypatch.setattr(gate, "isolated", lambda x, rate: [])
    assert any("background" in r for r in gate.reasons(degrade.noise(x, rate, snr_db=15.0), rate))
    assert any("speech quality" in r for r in gate.reasons(degrade.reverb(x, rate, rt60=0.6), rate))


def test_the_quality_detector_is_optional():
    """CI has no onnxruntime; the gate must still run on its other detectors
    (the autouse fixture plays the part of the missing model)."""
    assert gate.reasons(_voice(), RATE) == []


class Named(Marker):
    def __init__(self, name):
        super().__init__()
        self.name = name


def test_route_sends_each_damage_to_its_engine(monkeypatch):
    """One engine does not win everywhere (pp53 bench, 2026-10-03): Sidon
    leads on every call-like damage, UniPASE on room. The route reads the
    gate's findings and picks."""
    made = {}

    def fake_load(spec):
        made[spec] = Named(spec)
        return engines.Loaded(made[spec])

    monkeypatch.setattr(engines, "load", fake_load)
    route = route_engine.RouteEngine({"band": "sidon", "clip": "declip"})
    x = _voice()
    np.testing.assert_array_equal(route.process(x, RATE), x)  # clean: nothing runs
    route.process(degrade.band_limit(x, RATE, 300.0, 3400.0), RATE)
    assert made["sidon"].calls == 1
    route.process(degrade.overload(x, RATE, 12.0), RATE)
    assert made["declip"].calls == 1
    assert route.last_choice == "declip"


def _told(monkeypatch, *answers):
    """The detectors give these answers in turn; engines say what they were given."""
    order, answers = [], iter(answers)

    class Engine:
        def __init__(self, name):
            self.name = name

        def process(self, audio, rate):
            order.append(self.name)
            return np.asarray(audio, dtype=np.float32) * 0.5

    monkeypatch.setattr(engines, "load", lambda spec: engines.Loaded(Engine(spec)))
    monkeypatch.setattr(gate, "measured", lambda x, rate: [(k, k) for k in next(answers)])
    monkeypatch.setattr(gate, "isolated", lambda x, rate: [])
    return order


RULES = {"band": "sidon", "zero": "unipase", "clip": "declip", "gap": "fillgaps",
         "hum": "dehum", "sig": "wpe", "bak": "reuse"}


@pytest.mark.parametrize(("first", "then", "engines_run"), [
    (("zero", "hum", "bak", "sig"), ("zero", "bak", "sig"), ["dehum", "wpe"]),  # the owner's laptop
    (("zero", "bak"), (), ["reuse"]),
    (("clip", "bak"), (), ["declip"]),  # the clipping was the whole problem
    (("clip", "band"), ("band",), ["declip", "sidon"]),
    (("zero",), (), ["unipase"]),
])
def test_a_small_fault_does_not_hide_a_large_one(monkeypatch, first, then, engines_run):
    """Until 2026-12-24 the first finding decided alone, so a weak hum or 1.3 % of
    zeros kept the echo of a laptop across a room."""
    order = _told(monkeypatch, first, then)
    route = route_engine.RouteEngine(RULES)
    route.process(_voice(), RATE)
    assert order == engines_run
    assert route.last_choice == ("chain:" if len(order) > 1 else "") + "+".join(order)


def test_the_picks_are_the_default_only_where_they_can_run(monkeypatch):
    from earshot.engines import audiocpp

    monkeypatch.delenv("EARSHOT_AUDIOCPP", raising=False)
    monkeypatch.setattr(audiocpp.platform, "system", lambda: "Linux")
    assert route_engine.default_route()["band"] == "sidon"
    assert not any("reuse" in spec or "cpp" in spec for spec in route_engine.default_route().values())
    monkeypatch.setenv("EARSHOT_AUDIOCPP", "/bin/echo")
    assert route_engine.default_route()["band"] == "chain:reuse:laughter:24000+keepvoice:sidon:cpp"


def test_route_parses_its_spec_and_refuses_unknown_damage():
    loaded = engines.load("route:band=passthrough,clip=passthrough")
    assert loaded.engine.rules == {"band": "passthrough", "clip": "passthrough"}
    with pytest.raises(engines.EngineError):
        engines.load("route:unknown_damage=passthrough")


def test_route_keeps_the_contract():
    from earshot.testing import assert_engine_contract

    assert_engine_contract(engines.load("route:band=passthrough").engine)


def test_white_hiss_is_found_without_a_model():
    """In the quietest frames hiss is flat: 0.555-0.567 measured, against at
    most 0.519 for clean EARS and 0.462 for clean pp53 (2026-10-04). DNSMOS's
    background score overlapped there (EARS hiss 3.42-3.70, clean 3.52-4.11)."""
    x = _voice(6.0)
    gate_reasons = gate.reasons(degrade.noise(x, RATE, snr_db=20.0), RATE)
    assert any("hiss" in r for r in gate_reasons)


def test_hum_and_buzz_are_routed_to_dehum(monkeypatch):
    """Mains hum and ground loop buzz are detected as 'hum' and routed to 'dehum'."""
    made = {}

    def fake_load(spec):
        made[spec] = Named(spec)
        return engines.Loaded(made[spec])

    monkeypatch.setattr(engines, "load", fake_load)
    route = route_engine.RouteEngine(route_engine.default_route())
    x = _voice(6.0)

    # Clean audio is untouched
    np.testing.assert_array_equal(route.process(x, RATE), x)
    assert route.last_choice is None

    # Hum and ground-loop trigger hum kind and route to dehum
    for d in ("ground-loop", "hum", "buzz"):
        damaged = degrade.by_name(d).apply(x, RATE)
        r = gate.reasons(damaged, RATE)
        assert any("mains hum" in reason for reason in r), f"{d} did not trigger mains hum reason: {r}"
        route.process(damaged, RATE)
        assert route.last_choice == "dehum"
    assert made["dehum"].calls == 3


@pytest.mark.real_speech
def test_a_kitchen_behind_the_voice_reaches_the_engine(ears, monkeypatch):
    """DNSMOS and flatness both missed real backgrounds (kitchen 0/5 on EARS).
    What a voice isolator would remove finds them: at -12 dB, EARS clean was
    left alone 5/5 and office, kitchen and cafeteria caught 5/5 each
    (2026-10-04)."""
    import soundfile as sf

    from earshot import probes

    if gate._isolator() is None or not probes._have("demand"):
        pytest.skip("needs mossformer2 and the DEMAND recordings")
    x, rate = sf.read(ears("p008"), dtype="float32")
    monkeypatch.setattr(gate, "measured", lambda x, rate: [])  # they missed it, see above
    assert not any("isolation" in r for r in gate.reasons(x, rate))
    kitchen = degrade.by_name("kitchen").apply(x, rate)
    assert any("isolation" in r for r in gate.reasons(kitchen, rate))
