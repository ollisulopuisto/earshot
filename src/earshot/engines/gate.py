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
"""

from __future__ import annotations

import time

import numpy as np

from . import EngineError, Loaded, register
from .fillgaps import gaps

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


def warm_up() -> None:
    """Load the detectors' models, so that threads find them ready."""
    from .. import quality

    _isolator()
    quality.available()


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


def measured(audio: np.ndarray, rate: int) -> list[tuple[str, str]]:
    """What the quick detectors say: about a second for ten seconds of sound."""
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
            found.append(
                ("hum", f"mains hum: {hum.nominal:.0f} Hz ({len(hum.harmonics)} harmonics)"))
    flatness = quiet_flatness(x, rate)
    if flatness >= HISS_FLATNESS:  # never true of NaN, which means no verdict
        found.append(("bak", f"hiss: quiet frames {flatness:.2f} flat"))
    from .. import quality

    if quality.available():
        scores = quality.dnsmos(x, rate)
        if scores["sig"] < SIG_BELOW:
            found.append(("sig", f"speech quality {scores['sig']:.2f} (DNSMOS SIG)"))
        if scores["bak"] < BAK_BELOW:
            found.append(("bak", f"background {scores['bak']:.2f} (DNSMOS BAK)"))
    return found


def isolated(audio: np.ndarray, rate: int) -> list[tuple[str, str]]:
    """What a voice isolator would take out. It costs three times all the other
    detectors together, so ``route`` asks only when the answer can change its choice."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    isolator = _isolator() if rate == 48000 and len(x) >= rate and np.any(x) else None
    if isolator is None:
        return []
    from scipy.signal import butter, sosfiltfilt

    above = butter(4, ISOLATE_FROM_HZ, "high", fs=rate, output="sos")
    voice = max(float(np.sum(sosfiltfilt(above, x) ** 2)), 1e-20)

    def removed_db(kept):
        gone = sosfiltfilt(above, x[: len(kept)] - kept)
        if len(kept) < len(x):  # the filter has not settled at a cut
            gone = gone[: -rate // 20]
        return 10 * np.log10(np.sum(gone**2) / voice + 1e-20)

    # Measured against the whole recording's voice, what is removed can only add up: once
    # over the limit the rest cannot change the answer. On 51 stretches of 11 recordings it
    # was heard 5.8 s of 10 (2026-12-29), and it was most of the CPU work of listening.
    sure = []

    def enough(kept):
        removed = removed_db(kept)
        if removed > ISOLATE_ABOVE_DB:
            sure.append(removed)
        return bool(sure)

    kept = isolator.process(x, rate, enough)
    if sure:
        return [("bak", f"voice isolation would remove at least {sure[0]:.1f} dB")]
    removed = removed_db(kept)
    return [("bak", f"voice isolation would remove {removed:.1f} dB")] if removed > ISOLATE_ABOVE_DB else []


def findings(audio: np.ndarray, rate: int) -> list[tuple[str, str]]:
    """``(kind, why)`` for each detector that fired; the kinds are ``route.KINDS``."""
    return measured(audio, rate) + isolated(audio, rate)


def reasons(audio: np.ndarray, rate: int) -> list[str]:
    """Why ``audio`` needs restoring; an empty list means leave it alone."""
    return [why for _, why in findings(audio, rate)]


class GateEngine:
    def __init__(self, inner):
        self.inner = inner
        self.name = f"gate({inner.name})"
        self.last_reasons: list[str] = []

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        # Decided on this call's own answer: `restore` runs several files through
        # one engine, and the attribute may hold another file's by now.
        self.last_reasons = why = reasons(x, rate)
        if not why:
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
    return Loaded(GateEngine(inner.engine),
                  load_seconds=time.perf_counter() - started,
                  notes={"inner": argument, "band_edge_hz": BAND_EDGE_HZ,
                         "clipped_percent": CLIPPED_PERCENT, "zero_percent": ZERO_PERCENT})
