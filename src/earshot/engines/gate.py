"""Gate: send audio to a generative engine only when it is damaged.

    earshot bench --engine gate:sidon
    earshot bench --engine 'gate:chain:declip+unipase'

Both lead candidates harm clean podcast audio — on the pp53 bench (2026-10-03)
UniPASE cost −3.47 dB and Sidon −4.46 dB of log-spectral distance (mean of six excerpts) on input
that needed nothing. A good microphone should come out as it went in, so the
gate measures the input first and passes it through, bit for bit, unless a
detector fires.

The detectors are the ones measured to separate damage from clean pp53
audio (three excerpts of guest A and guest B, 2026-10-03):

* **missing band** — content edge under ``BAND_EDGE_HZ``. Clean measured
  11.0–14.5 kHz, the call damages 3.6–9.3 kHz. The margin is small: a dull
  microphone near 10 kHz would be sent for restoration.
* **clipping** — at least ``CLIPPED_PERCENT`` of samples within 0.1 % of the
  peak. Overload measured 0.9–10.8 %, everything else 0.0 %.
* **gated silence** — at least ``ZERO_PERCENT`` of samples exactly zero.
  Platform audio measured 5.4–8.1 %, clean and the calls 0.0–0.1 %.

* **speech quality and background** — DNSMOS SIG under ``SIG_BELOW`` or BAK
  under ``BAK_BELOW``, when onnxruntime is installed (``earshot.quality``).
  Added for the two damages the first three could not see.

**Blind spots of the first three, measured:** hiss and room reverberation
moved none of them.
And clipping after band-limiting can hide the missing band: on a strongly
harmonic test voice, `narrowband-voip`'s clipping refilled the top to
13.4 kHz, though real pp53 speech under it read 4.3–6.4 kHz.
Hiss even raises the band edge to 24 kHz by filling the top with noise. A
learned quality estimate (DNSMOS background, UTMOS) is the next detector.

**Measured, gate v2** (2026-10-04), share of excerpts sent for restoration:

| damage | pp53, 5 (thresholds set here) | EARS, 5 (held out) |
|---|---|---|
| clean | 0/5 | 0/5 |
| room | 5/5 | 5/5 |
| hiss | 4/5 | 2/5 |
| wideband-voip, narrowband-voip, landline, overload, overload-call | 5/5 each | 5/5 each |
| voip-call | 5/5 | 4/5 |
| platform-upload | 4/5 | 1/5 (the recipe's gate rarely closes on EARS) |

Clean audio was never touched. Hiss at 20 dB SNR is the weak spot held out.
(First recorded as ten EARS excerpts: the two EARS listening sets share the
same five, so every one was counted twice. Proportions unchanged.)

The decision is for the whole input. Applied to an episode, run it through
``process_in_chunks`` so a guest's segment and the host's are judged apart.
"""

from __future__ import annotations

import time

import numpy as np

from . import EngineError, Loaded, register
from .declip import clipped
from .fillgaps import gaps

# In the order the route lets them choose a model. Zeros last: any engine that treats
# something worse is preferred to one that only guards silence.
KINDS = ("band", "clip", "gap", "hum", "sig", "bak", "zero")

# These rebuild only the samples that are damaged and return the rest exactly,
# so the route may run them on audio with no other finding, however little
# there is to repair, and may run both. Clipping first: a filled gap may peak above the
# rail and hide it.
EXACT = {"clip": "declip", "gap": "fillgaps"}
# These leave the voice as it was, so a model may still follow them.
REPAIRS = {**EXACT, "hum": "dehum"}

BAND_EDGE_HZ = 10000.0
CLIPPED_PERCENT = 0.3
ZERO_PERCENT = 1.0
# DNSMOS, when installed. Just under the clean minimums measured on five pp53
# excerpts (SIG 2.62, BAK 3.55): room read SIG 1.22-2.25, hiss BAK 2.64-3.64.
# Five excerpts is few; these move when more material is measured.
SIG_BELOW = 2.45
BAK_BELOW = 3.50
# Hiss without a model: in the quietest tenth of frames, 1-12 kHz, hiss is
# spectrally flat. Measured 2026-10-04: hiss at 20 dB SNR 0.555-0.567;
# clean EARS at most 0.519, clean pp53 at most 0.462; rooms and calls lower
# still. Thin margin on EARS, and only white-ish hiss reads this flat.
HISS_FLATNESS = 0.54
# Real backgrounds (office, kitchen, cafeteria) moved neither DNSMOS nor the
# flatness enough. What a voice isolator would take out does: DPDFNet's removal
# relative to the input, above 200 Hz because it also takes the rumble out of
# clean recordings. Measured 2026-12-23 on eight EARS excerpts: clean at most
# -37.5 dB, office at least -31.4, kitchen -12.7, cafeteria -8.2. Eight studio
# excerpts is few, and a clean recording from a live room will read higher.
# Until then MossFormer2 did this, over the whole band, at -12 dB (2026-10-04).
ISOLATE_ABOVE_DB = -33.0
ISOLATE_FROM_HZ = 200.0
_ISOLATOR = None


def _isolator():
    """DPDFNet, loaded once, or None where it is not installed."""
    global _ISOLATOR
    if _ISOLATOR is None:
        try:
            from . import load as load_engine

            _ISOLATOR = load_engine("dpdfnet").engine
        except EngineError:
            _ISOLATOR = False
    return _ISOLATOR or None


def quiet_flatness(x: np.ndarray, rate: int) -> float:
    """Median spectral flatness, 1–12 kHz, of the quietest tenth of frames
    (exact zeros excluded); NaN when there are too few frames."""
    from scipy import signal

    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(x) < 2048 * 11:  # fewer than ten frames: no verdict
        return float("nan")
    f, _, z = signal.stft(x, rate, nperseg=2048, noverlap=1024)
    power = np.abs(z) ** 2
    band = (f >= 1000) & (f <= min(12000, rate / 2 * 0.95))
    energy = power[band].sum(axis=0)
    keep = energy > 0
    if keep.sum() < 10:
        return float("nan")
    quietest = np.argsort(energy[keep])[: max(5, int(0.1 * keep.sum()))]
    q = power[band][:, keep][:, quietest] + 1e-20
    return float(np.median(np.exp(np.mean(np.log(q), axis=0)) / np.mean(q, axis=0)))


def findings(audio: np.ndarray, rate: int) -> list[tuple[str, str]]:
    """``(kind, why)`` for each detector that fired; kinds are ``KINDS``."""
    from .universr import content_edge

    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    found = []
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak <= 0.0:
        return found
    edge = content_edge(x, rate)
    if edge < BAND_EDGE_HZ:
        found.append(("band", f"band ends at {edge / 1000:.1f} kHz"))
    at_peak = 100.0 * float(np.mean(np.abs(x) >= 0.999 * peak))
    if at_peak >= CLIPPED_PERCENT:
        found.append(("clip", f"{at_peak:.1f} % of samples at the peak"))
    # A lost packet is a hole in a word, a gated pause is meant to be silent;
    # counted together, 20 lost packets a minute read as gating and were kept.
    lost = 100.0 * sum(stop - start for start, stop in gaps(x, rate)) / len(x)
    if lost >= ZERO_PERCENT:
        found.append(("gap", f"{lost:.1f} % lost inside speech"))
    zeros = 100.0 * float(np.mean(x == 0.0))
    # Packets are lost from pauses too, so the majority decides for the file.
    # Four EARS speakers, 2026-12-23: with 5-10 % of packets lost, 58-100 % of
    # the zeros were inside speech; with pauses gated, at most 40 % once zeros
    # reached ZERO_PERCENT.
    if zeros >= ZERO_PERCENT and lost < 0.5 * zeros:
        found.append(("zero", f"{zeros:.1f} % exact zero"))
    from .notch import NotchEngine

    notch_engine = NotchEngine(50.0)
    spec, _ = notch_engine._steady_spectrum(x, rate)
    if spec is not None:
        detected_mains = []
        for mains in (50.0, 60.0):
            present = [k for k in range(1, 7) if notch_engine._present(x, rate, mains * k)]
            if len(present) >= 2 or (len(present) == 1 and 1 in present):
                detected_mains.append((mains, present))
        if detected_mains:
            mains, harmonics = max(detected_mains, key=lambda pair: len(pair[1]))
            found.append(("hum", f"mains hum: {mains:.0f} Hz ({len(harmonics)} harmonics)"))
    if not any(kind == "hum" for kind, _ in found):
        # The notch needs a harmonic that stands out by itself. A buzz 46 dB
        # under the speech has none and went unseen on eight EARS excerpts of
        # eight; fitted together its harmonics were found on all eight, and
        # nothing was on the same speech clean, noisy or band-limited.
        from .comb import strongest

        hum = strongest(x.astype(np.float64), rate)
        if hum:
            found.append(("hum", f"mains hum: {hum.nominal:.0f} Hz "
                                 f"({len(hum.harmonics)} harmonics)"))
    isolator = _isolator()
    if isolator is not None and rate == 48000 and len(x) >= rate:
        from scipy.signal import butter, sosfiltfilt

        above = butter(4, ISOLATE_FROM_HZ, "high", fs=rate, output="sos")
        kept = sosfiltfilt(above, isolator.process(x, rate))
        voice = sosfiltfilt(above, x)
        removed = 10 * np.log10(np.mean((voice - kept) ** 2) / max(np.mean(voice**2), 1e-20) + 1e-20)
        if removed > ISOLATE_ABOVE_DB:
            found.append(("bak", f"voice isolation would remove {removed:.1f} dB"))
    flatness = quiet_flatness(x, rate)
    if flatness == flatness and flatness >= HISS_FLATNESS:
        found.append(("bak", f"hiss: quiet frames {flatness:.2f} flat"))
    from .. import quality

    if quality.available():
        scores = quality.dnsmos(x, rate)
        if scores["sig"] < SIG_BELOW:
            found.append(("sig", f"speech quality {scores['sig']:.2f} (DNSMOS SIG)"))
        if scores["bak"] < BAK_BELOW:
            found.append(("bak", f"background {scores['bak']:.2f} (DNSMOS BAK)"))
    return found


def reasons(audio: np.ndarray, rate: int) -> list[str]:
    """Why ``audio`` needs restoring; an empty list means leave it alone."""
    return [why for _, why in findings(audio, rate)]


class GateEngine:
    def __init__(self, inner, inner_name: str | None = None):
        self.inner = inner
        self.name = f"gate({inner_name or getattr(inner, 'name', 'engine')})"
        self.last_reasons: list[str] = []

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        self.last_reasons = reasons(x, rate)
        if not self.last_reasons:
            return x.copy()
        return np.asarray(self.inner.process(x, rate), dtype=np.float32)


@register("gate")
def _load(argument: str) -> Loaded:
    """``gate:<engine spec>``."""
    from . import load as load_engine

    if not argument:
        raise EngineError("gate needs an engine, e.g. gate:sidon")
    started = time.perf_counter()
    inner = load_engine(argument)
    return Loaded(GateEngine(inner.engine, inner.engine.name),
                  load_seconds=time.perf_counter() - started,
                  notes={"inner": argument, "band_edge_hz": BAND_EDGE_HZ,
                         "clipped_percent": CLIPPED_PERCENT, "zero_percent": ZERO_PERCENT})


# Which engine each damage goes to, where it was measured. Missing band:
# Sidon led on every call-like damage (pp53 bench, 2026-10-03). Room (SIG):
# WPE, the one engine that moved speaker similarity *towards* the speaker
# (+0.011/+0.024 on realistic rooms, 2026-10-04) while UniPASE and Sidon
# cleaned further at -0.09 to -0.11 — the owner's rule puts the voice first;
# "chain:wpe+unipase" is the stronger alternative. Gated silence keeps its
# zeros. Clipping: declip alone (its first, cubic version), +2.01 dB and speaker +0.017 on five EARS
# excerpts, where every generative engine made overload worse (UniPASE
# -0.48, Sidon -0.84 dB). Hiss: unbounded DeepFilterNet, +6.80 dB, and the
# owner's blind pick on hiss; deepfilternet:12 costs less identity (-0.014
# against -0.052) for +5.88 dB (2026-10-04).
# Then MossFormer2 (2026-10-04, five EARS excerpts): on hiss +9.07 dB,
# speaker -0.047, OVRL +0.30 against DeepFilterNet's +8.95 / -0.052 / +0.27 —
# small margins, against the owner's blind pick, so for the owner's ears to settle.
# Lost packets: fillgaps, 2026-12-23, results/2026-12-23-fillgaps-ears.json.
# After WPE on room-laptop: +1.28 dB, speaker +0.008, OVRL +0.81 against WPE
# alone +0.88 / +0.011 / +0.57. In front of Sidon on calls it added nothing.
DEFAULT_ROUTE = {
    "band": "sidon",
    "zero": "keepzero:unipase",
    "clip": "declip",
    "gap": "fillgaps",
    "hum": "dehum",
    "sig": "chain:wpe+mossformer2",
    "bak": "mossformer2",
}
# The owner's blind picks of 2026-12-24 (docs/handover.md), for computers that can run
# audio.cpp: RE-USE then Sidon on real calls, WPE then RE-USE in a room, and the
# RE-USE that keeps laughter, where MossFormer2 removed some.
PICKED_ROUTE = {
    **DEFAULT_ROUTE,
    "band": "chain:reuse:laughter+sidon:cpp",
    "sig": "chain:wpe+reuse:laughter",
    "bak": "reuse:laughter",
}


def default_route() -> dict[str, str]:
    from . import audiocpp

    return dict(PICKED_ROUTE if audiocpp.offered() else DEFAULT_ROUTE)


class RouteEngine:
    """The gate, with a choice: first the repairs that leave the voice alone, then one
    model for what is still wrong, by the first finding in ``KINDS`` order. With no
    finding the input passes through untouched."""

    def __init__(self, rules: dict[str, str]):
        self.rules = dict(rules)
        self.name = "route(" + ",".join(f"{k}={v}" for k, v in self.rules.items()) + ")"
        self._loaded: dict[str, object] = {}
        self.last_choice: str | None = None
        self.last_reasons: list[str] = []

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        found = findings(x, rate)
        self.last_reasons = [why for _, why in found]
        kinds = {kind for kind, _ in found}
        steps = self._repairs(x, rate, kinds)
        out = x.copy()
        for spec in steps:
            out = self._run(spec, out, rate)
        rest = {k: spec for k, spec in self.rules.items() if REPAIRS.get(k) != spec}
        if steps and kinds & rest.keys():  # the repair may have been all it needed
            kinds = {kind for kind, _ in findings(out, rate)}
        model = next((rest[k] for k in KINDS if k in kinds and k in rest), None)
        if model:
            out = self._run(model, out, rate)
            steps.append(model)
        self.last_choice = _joined(steps)
        return out

    def _run(self, spec: str, x: np.ndarray, rate: int) -> np.ndarray:
        from . import load as load_engine

        if spec not in self._loaded:
            self._loaded[spec] = load_engine(spec).engine
        return np.asarray(self._loaded[spec].process(x, rate), dtype=np.float32)

    def _repairs(self, x: np.ndarray, rate: int, kinds: set[str]) -> list[str]:
        """The repairs that are due, the exact ones however little there is to repair."""
        present = {"clip": int(np.count_nonzero(np.logical_or(*clipped(x, rate)))),
                   "gap": len(gaps(x, rate))}
        # Only where the rule still names the exact engine: a model in its
        # place would touch the whole file for one sample.
        due = [kind for kind, engine in REPAIRS.items()
               if self.rules.get(kind) == engine and (present.get(kind) or kind in kinds)]
        unit = {"clip": "clipped samples", "gap": "gaps inside speech"}
        self.last_reasons += [f"{present[kind]} {unit[kind]}" for kind in due if kind not in kinds]
        return [REPAIRS[kind] for kind in due]


def _joined(steps: list[str]) -> str | None:
    if len(steps) < 2:
        return steps[0] if steps else None
    return "chain:" + "+".join(spec.removeprefix("chain:") for spec in steps)


@register("route")
def _load_route(argument: str) -> Loaded:
    """``route`` (the measured defaults) or ``route:band=sidon,sig=unipase``."""
    rules = default_route()
    if argument:
        rules = {}
        for part in argument.split(","):
            kind, _, spec = part.partition("=")
            if kind not in KINDS or not spec:
                raise EngineError(
                    f"route takes kind=engine pairs with kinds {', '.join(KINDS)}; got {part!r}")
            rules[kind] = spec
    started = time.perf_counter()
    return Loaded(RouteEngine(rules), load_seconds=time.perf_counter() - started,
                  notes={"rules": rules})
