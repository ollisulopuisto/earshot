"""The questions the bench asks, and how each one is answered.

A probe is one question with one number. Together they are meant to be
enough to choose an engine without listening — not because listening is
unnecessary, but because listening cannot be repeated identically, cannot
be run in CI, and cannot tell you that the 14 kHz band is invented.

The set is deliberately small. Each probe here exists because it changed a
decision at least once:

``recovery``      Did it get the missing band back? The only probe that
                  needs a clean reference, and the only one that can say an
                  engine restored rather than merely altered.
``origin``        Is the output still the input, band by band? Separates a
                  mask from a synthesiser. Nothing else reveals this.
                  Silent on a band neither side holds: it used to read
                  +1.00 there, from the neighbouring band's leakage.
``cleanup``       Did the floor come down without the speech coming with it?
``preservation``  What happens to sound that is not a voice? For podcast
                  production the owner wants it gone (2026-10-03): noise,
                  hum, buzz, room — only voices stay. More removed is
                  better; the probe used to score it the other way.
``stability``     Same input twice, how close? Decides whether results can
                  be cached and whether a measured difference is the setting
                  or the dice. Reported as a margin, not a yes/no — the
                  first plug-in measured was neither bit-exact nor unstable.
``perceptual``    PESQ and STOI, when the optional dependency is present.
                  Here for comparability with published claims, not because
                  they are the truth: both are referenced and both were
                  designed for telephony.
``tonal``         On hum and buzz only: how much is left at the mains
                  harmonics. The only way to see hum; LSD averages it away.
``throughput``    How much faster than realtime, and on how many cores.

Every probe returns ``Result`` objects with ``better`` set, so the report
can rank without knowing what any of it means.
"""

from __future__ import annotations

from functools import lru_cache
import resource
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import signal as _signal

from . import degrade, metrics
from .engines import Loaded, check_contract


@dataclass
class Result:
    """One measurement, with enough context to be read a year later.

    ``spread`` and ``n`` are filled in when several excerpts are averaged.
    An engine that wins on average and loses badly on one speaker is a
    different proposition from one that wins everywhere, and the mean alone
    cannot tell them apart.
    """

    probe: str
    metric: str
    value: float
    unit: str = "dB"
    better: str = "lower"  # "lower", "higher" or "" when it is not a score
    detail: str = ""
    spread: float = 0.0
    n: int = 1

    def __str__(self) -> str:
        return f"{self.probe}/{self.metric} = {self.value:.2f} {self.unit}".strip()


@dataclass
class Run:
    """Everything one engine produced on one piece of material."""

    engine: str
    damage: str
    material: str = ""
    speaker: str = ""
    results: list[Result] = field(default_factory=list)
    skipped: str = ""
    failed: str = ""

    def value(self, probe: str, metric: str) -> float | None:
        for result in self.results:
            if result.probe == probe and result.metric == metric:
                return result.value
        return None


# Bands the probes report in. Chosen to match how speech restoration fails:
# the bottom is rumble and proximity, 1–4 kHz is intelligibility and where
# engines do most of their work, above 12 kHz is air — the part most often
# invented rather than recovered.
BANDS: tuple[tuple[str, float, float], ...] = (
    ("low", 100.0, 1000.0),
    ("mid", 1000.0, 4000.0),
    ("high", 6000.0, 12000.0),
    ("air", 14000.0, 20000.0),
)


# When `origin` declines to answer for a band. Its band filters always
# deliver something, so a band with nothing in it still yields a correlation:
# of the neighbouring band's leakage, or of two noise floors. Both numbers
# are from eight EARS excerpts, four speakers, 10 s each
# (results/2026-12-20-origin-band-guard.json):
#
# * share of the filtered power that is really inside the band. Untouched
#   speech measured 0.65-0.81 in 14-20 kHz and 0.80-0.99 lower down; cut at
#   14 kHz it is 0.07-0.14 and at 15 kHz 0.29-0.46. A cut at 15.6 kHz, the
#   highest the platform files showed, straddles the line at 0.44-0.60 -
#   fairly, since 1.6 kHz of the band is still there.
# * level against the whole signal. The quietest band that passed the share
#   test and held real content was -57.0 dB (narrowband-voip, 14-20 kHz:
#   what its clipping puts there); the landline recipe's 14-20 kHz passed it
#   too, at 0.93-0.98, with nothing in it but a floor at -83.5 to -81.6 dB.
ORIGIN_MIN_SHARE = 0.5
ORIGIN_MIN_LEVEL_DB = -70.0


def _holds(filtered: np.ndarray, whole_rms: float, rate: int,
           low: float, high: float) -> bool:
    level, share = metrics.band_content(filtered, whole_rms, rate, low, high)
    return level > ORIGIN_MIN_LEVEL_DB and share >= ORIGIN_MIN_SHARE


@lru_cache(maxsize=16)
def _bands_sos(rate: int) -> tuple[np.ndarray, ...]:
    """Precompute the 4 Butterworth band filters for a given sample rate.

    Designing SOS filters via signal.butter involves analog filter design,
    bilinear transform, and pole-zero pairing. Timing the four filters at
    48 kHz over 500 alternating iterations gave a median of 1.269 ms for
    direct design and 0.00034 ms for cached retrieval (Python 3.10, scipy
    1.15, Linux x86_64; reproduce with scripts/benchmark_bands_sos.py).
    Caching by sample rate keeps the design cost off every run_all
    invocation across identical rates.
    """
    nyquist = rate / 2
    return tuple(
        _signal.butter(
            4,
            [lo / nyquist, min(hi, nyquist * 0.99) / nyquist],
            btype="band",
            output="sos",
        )
        for _, lo, hi in BANDS
    )


def warm_up(loaded: Loaded, rate: int = 48000, seconds: float = 1.0) -> None:
    """Call the engine once, untimed, so the first timed call is not the cold one.

    ``realtime`` is meant to be a property of the engine and the machine, and
    without this it is mostly a property of when the measurement happened.
    Measured here with LavaSR on one fixed 10 s buffer: cold calls ran 6.9x
    to 15x realtime and warmed ones 23x to 50x, and the same engine on the
    same machine read 6-13x, 10-23x and 26-46x across three bench runs.
    Pinning the ONNX thread count did not account for it — the spread stayed
    between 1.5x and 2.7x at one, two, four and automatic threads — so the
    cost is the first call itself: allocation, graph optimisation, and the
    scheduler deciding this is real work.

    Failures are swallowed on purpose. This buys accuracy in a number, and an
    engine that cannot process a second of silence will say so clearly enough
    when it is actually measured.
    """
    try:
        silence = np.zeros(int(rate * seconds), dtype=np.float32)
        loaded.engine.process(silence, rate)
    except Exception:
        pass


def throughput(
    loaded: Loaded,
    rate: int = 48000,
    seconds: float = 10.0,
    repeats: int = 5,
) -> Run:
    """How fast the engine is, measured in a burst instead of between chores.

    Speed cannot be read off the quality pass. That loop alternates engines
    and computes damage and PESQ between calls, so an engine is never in a
    sustained burst and every timed call is semi-cold. Measured here: LavaSR
    warmed and called back to back holds 46x realtime with a 1.64x spread,
    while the same engine inside the bench loop read 5x to 20x across runs.

    CPU time is not the answer either — wall and CPU tracked each other
    exactly, 1.64x against 1.65x, because CPU time counts time *on* a core
    and so absorbs frequency scaling and core assignment along with the work.

    So: repeats back to back, and the median. The spread goes in beside it,
    because on a contended machine a speed without a spread is a guess with
    a decimal point. This machine runs a VM and local models that hold
    20.7 GB wired, and the numbers have to be readable anyway.
    """
    run = Run(engine=loaded.engine.name, damage="speed")
    signal = default_material(rate, seconds)

    warm_up(loaded, rate)
    times: list[float] = []
    cpu_total = 0.0
    for _ in range(max(1, repeats)):
        started = time.perf_counter()
        cpu_before = _cpu_seconds()
        try:
            loaded.engine.process(signal, rate)
        except Exception as exc:
            run.failed = str(exc)
            return run
        times.append(time.perf_counter() - started)
        cpu_total += _cpu_seconds() - cpu_before

    times.sort()
    middle = times[len(times) // 2]
    run.results.append(
        Result("throughput", "realtime", seconds / max(middle, 1e-6), "x", "higher")
    )
    run.results.append(
        Result("throughput", "spread", times[-1] / max(times[0], 1e-9), "x", "lower")
    )
    run.results.append(
        Result("throughput", "cores", cpu_total / max(sum(times), 1e-6), "", "")
    )
    run.results.append(
        Result("throughput", "load", loaded.load_seconds, "s", "lower")
    )
    return run


def run_all(
    loaded: Loaded,
    clean: np.ndarray,
    rate: int,
    damage: degrade.Damage,
    reference_band: tuple[float, float] | None = None,
) -> Run:
    """Damage the clean signal, restore it, and answer every question.

    The clean signal is the reference throughout. Probes that do not need
    it still use the *damaged* signal as their input, because that is what
    the engine was given and a "before" that the engine never saw would
    make the numbers unreadable.
    """
    run = Run(engine=loaded.engine.name, damage=damage.name)
    if damage.needs and not _have(damage.needs):
        run.skipped = f"needs {damage.needs}"
        return run

    try:
        broken = np.asarray(damage.apply(np.asarray(clean, dtype=np.float32), rate))
    except Exception as exc:
        run.skipped = f"could not apply damage: {exc}"
        return run

    try:
        started = time.perf_counter()
        cpu_before = _cpu_seconds()
        restored = check_contract(
            broken, loaded.engine.process(broken, rate), loaded.engine.name
        )
        wall = time.perf_counter() - started
        cpu = _cpu_seconds() - cpu_before
    except Exception as exc:
        run.failed = str(exc)
        return run

    clean = np.asarray(clean, dtype=np.float32)[: len(restored)]

    # --- recovery: how close to the original, in the band the damage hit
    low, high = reference_band or _damaged_band(damage, rate)
    if high > low:
        plan = metrics.LogSpectralDistancePlan(clean, rate, low, high)
        before = plan.score(broken)
        after = plan.score(restored)
        run.results += [
            Result("recovery", "lsd_before", before, "dB", "lower",
                   f"{low:.0f}–{high:.0f} Hz, damaged vs clean"),
            Result("recovery", "lsd_after", after, "dB", "lower",
                   f"{low:.0f}–{high:.0f} Hz, restored vs clean"),
            Result("recovery", "gained", before - after, "dB", "higher",
                   "positive means closer to the original than the damage was"),
        ]

    # --- tonal: what is left at the mains harmonics, when the damage put
    # something there. Hum lives in a few narrow bins, and a log-spectral
    # distance averaged over the whole band does not see it: measured on six
    # EARS excerpts, a subtraction that took one excerpt's error from -61.3
    # to -67.7 dBFS scored +0.01 dB of `gained`.
    tonal = [o for f, o in damage.steps if f in (degrade.hum, degrade.mains)]
    if tonal:
        fundamental = float(tonal[0].get("mains_hz", 50.0))
        plan = metrics.LineResiduePlan(clean, rate, fundamental)
        before = plan.score(broken - clean)
        after = plan.score(restored - clean)
        run.results += [
            Result("tonal", "before", before, "dB", "lower",
                   "error at the mains harmonics, relative to the speech"),
            Result("tonal", "after", after, "dB", "lower",
                   "the same after the engine"),
            Result("tonal", "removed", before - after, "dB", "higher",
                   "positive means less hum than the damage left"),
        ]

    # --- body: the low end a voice sounds full with, against the original.
    # Asked because the owner heard restorations without it: the telephone
    # band takes 80-250 Hz about 20 dB down, and LavaSR, NovaSR and the
    # router all pass that loss straight through (listening sets, 2026-10-03).
    reference_body = metrics.body(clean, rate)
    before = metrics.body(broken, rate) - reference_body
    after = metrics.body(restored, rate) - reference_body
    run.results += [
        Result("body", "before", before, "dB", "",
               "80-250 Hz against 300-3000 Hz, damaged minus clean; negative is thin"),
        Result("body", "after", after, "dB", "",
               "the same after the engine; 0 is the original's balance"),
        Result("body", "restored", abs(before) - abs(after), "dB", "higher",
               "positive means nearer the original's balance than the damage was"),
    ]

    # --- speaker: is the take still its owner's voice? UniPASE, the owner's
    # blind favourite (7 of 8 picks, 2026-10-03), re-speaks everything and
    # keeps no input sample, so `origin` cannot say; this can. Optional, like
    # the perceptual scores: without the model it is left out, not guessed.
    from . import speaker as _speaker

    if _speaker.available():
        before = metrics.speaker_similarity(clean, broken, rate)
        after = metrics.speaker_similarity(clean, restored, rate)
        run.results += [
            Result("speaker", "before", before, "cos", "higher",
                   "damaged against clean; 1 is the same voice"),
            Result("speaker", "after", after, "cos", "higher",
                   "restored against clean"),
            Result("speaker", "change", after - before, "cos", "higher",
                   "negative means the engine moved the voice away from its owner"),
        ]

    # --- perceptual: the literature's numbers, for comparison with papers
    before_scores = metrics.perceptual(clean, broken, rate)
    after_scores = metrics.perceptual(clean, restored, rate)
    for key, better in (("pesq", "higher"), ("stoi", "higher")):
        if key in before_scores and key in after_scores:
            run.results += [
                Result("perceptual", f"{key}_before", before_scores[key], "",
                       better, "damaged against clean"),
                Result("perceptual", f"{key}_after", after_scores[key], "",
                       better, "restored against clean"),
                Result("perceptual", f"{key}_gained",
                       after_scores[key] - before_scores[key], "", "higher",
                       "positive means the engine improved the score"),
            ]

    # --- origin: filtering or invention, band by band
    # The same four band filters are reused in the per-band stability probe
    # below, so each signal is sosfilt'ed once per band instead of once per
    # probe (restored: 8x -> 4x). Filter coefficients are cached via
    # _bands_sos(rate) to avoid re-evaluating signal.butter on every call.
    # The math is identical to metrics.band_correlation on the raw signals:
    # same filter, same frames, same correlation.
    nyquist = rate / 2
    _soses = _bands_sos(rate)
    _n = min(len(broken), len(restored))
    _fb = [_signal.sosfilt(sos, np.asarray(broken)[:_n]) for sos in _soses]
    _fr = [_signal.sosfilt(sos, np.asarray(restored)[:_n]) for sos in _soses]

    _rms_b = float(np.std(np.asarray(broken, dtype=np.float64)[:_n]))
    _rms_r = float(np.std(np.asarray(restored, dtype=np.float64)[:_n]))

    for index, (name, band_low, band_high) in enumerate(BANDS):
        if band_low >= nyquist:
            continue
        fa, fr = _fb[index], _fr[index]
        detail = f"{band_low:.0f}–{band_high:.0f} Hz; ~1 filtered, ~0 synthesised"
        top = min(band_high, nyquist * 0.99)
        if np.std(fa) < 1e-12 or np.std(fr) < 1e-12:
            correlation = float("nan")  # matches band_correlation's guard
        elif not (_holds(fa, _rms_b, rate, band_low, top)
                  or _holds(fr, _rms_r, rate, band_low, top)):
            # Neither the engine's input nor its output has anything here,
            # so there is nothing to have been filtered or invented. One
            # side is enough to keep the reading: an engine that fills an
            # empty band must still be reported as having invented it.
            correlation = float("nan")
            detail = (f"{band_low:.0f}–{band_high:.0f} Hz; not measured: "
                      "neither input nor output holds content in this band")
        else:
            correlation = float(np.corrcoef(fa, fr)[0, 1])
        run.results.append(Result("origin", name, correlation, "r", "", detail))

    # --- cleanup: floor down, speech left alone
    before_dynamics = metrics.dynamics(broken, rate)
    after_dynamics = metrics.dynamics(restored, rate)
    run.results += [
        Result("cleanup", "floor_change", after_dynamics.floor - before_dynamics.floor,
               "dB", "lower", "negative is a quieter noise floor"),
        Result("cleanup", "speech_change", after_dynamics.speech - before_dynamics.speech,
               "dB", "", "should be near zero: cleaning is not turning down"),
        Result("cleanup", "range_gained",
               after_dynamics.range_db - before_dynamics.range_db, "dB", "higher",
               "speech-to-silence distance opened up by this much"),
    ]

    # --- stability
    repeat = check_contract(
        broken, loaded.engine.process(broken, rate), loaded.engine.name
    )
    run.results.append(
        Result("stability", "overall", metrics.repeatability(restored, repeat),
               "dB", "higher",
               "how far below the signal two runs of the same input differ; "
               ">120 is bit-identical, >60 is inaudible but not a pure function")
    )
    # Per band, because the aggregate hides the thing worth knowing. Measured
    # on a commercial plug-in: below 1 kHz it repeats to +74 dB, and in the
    # band it invents the two runs differ by *more than the signal* (-1 dB).
    # An engine can be a pure function where it filters and a dice roll where
    # it generates, and only a per-band reading says so.
    # `repeat` is filtered with the same four band filters built for origin
    # (`_soses`/`_fr`), so `restored` is never filtered twice for one band.
    _n2 = min(len(restored), len(repeat))
    _fr2 = [_signal.sosfilt(sos, np.asarray(repeat)[:_n2]) for sos in _soses]

    for index, (name, band_low, band_high) in enumerate(BANDS):
        if band_low >= rate / 2:
            continue
        run.results.append(
            Result("stability", name,
                   metrics.repeatability(_fr[index], _fr2[index]),
                   "dB", "higher",
                   f"{band_low:.0f}–{band_high:.0f} Hz; low means this band is "
                   "generated afresh each run")
        )

    # --- throughput
    seconds_of_audio = len(broken) / rate
    run.results += [
        Result("throughput", "realtime", seconds_of_audio / max(wall, 1e-6), "x",
               "higher", "seconds of audio per second of wall clock"),
        Result("throughput", "cores", cpu / max(wall, 1e-6), "", "",
               "CPU seconds per wall second; 1.0 means single-threaded"),
        Result("throughput", "load", loaded.load_seconds, "s", "lower",
               "one-off cost of getting the engine ready"),
    ]
    return run


def preservation(loaded: Loaded, rate: int = 48000, seconds: float = 5.0) -> Run:
    """What the engine does to sound that is not a voice.

    Its own probe because it needs its own material: a speech signal cannot
    answer it. A logarithmic sweep covers every band with the same energy,
    so the answer comes out per octave rather than as one number.

    A speech-only model scores tens of decibels here. That is not a bug in
    the model — it is the correct behaviour for a lone microphone, and it is
    exactly wrong for a microphone that also has a room, a guitar, or a
    second person's laugh in it. The bench states the number and leaves the
    judgement to whoever knows the material.
    """
    from scipy import signal as _signal

    run = Run(engine=loaded.engine.name, damage="sweep")
    t = np.arange(int(seconds * rate)) / rate
    sweep = (0.2 * _signal.chirp(t, 100, seconds, 16000, method="logarithmic")).astype(
        np.float32
    )
    try:
        out = check_contract(sweep, loaded.engine.process(sweep, rate), loaded.engine.name)
    except Exception as exc:
        run.failed = str(exc)
        return run

    run.results.append(
        Result("preservation", "overall", metrics.suppression(sweep, out), "dB", "higher",
               "how much of a non-speech signal disappeared; for podcasts, more is better")
    )
    # The sweep is logarithmic, so the time at which it passes a frequency is
    # known and each octave can be looked at where it actually happened.
    span = np.log(16000 / 100)
    for low, high in ((100, 500), (500, 2000), (2000, 6000), (6000, 16000)):
        window = (t >= seconds * np.log(low / 100) / span) & (
            t < seconds * np.log(high / 100) / span
        )
        if window.sum() > rate // 100:
            run.results.append(
                Result("preservation", f"{low}-{high}Hz",
                       metrics.suppression(sweep[window], out[window]), "dB", "higher",
                       "positive means this octave was removed")
            )
    return run


def _damaged_band(damage: degrade.Damage, rate: int) -> tuple[float, float]:
    """Which band to score recovery in, given what the damage did.

    Band-limiting removes a specific region and that is where the question
    lies. A mains hum is narrower still and sits below where the default band
    even starts. Everything else damages the whole signal, so the whole signal
    is the band.
    """
    ceiling = min(16000.0, rate / 2 * 0.95)
    for function, options in damage.steps:
        if function is degrade.band_limit:
            high = float(options.get("high") or 0)
            if 0 < high < ceiling:
                return high, ceiling
        if function is degrade.hum:
            # The fundamental is the loudest part and the default floor of
            # 100 Hz sat above it, so the damage was outside the measurement
            # and an engine that removed 21 to 37 dB of hum scored +0.00.
            # The top follows the harmonics rather than the spectrum: scored
            # to 16 kHz, a narrowband change is diluted into nothing.
            mains = float(options.get("mains_hz") or 50.0)
            count = int(options.get("harmonics") or 6)
            return mains * 0.4, min(mains * (count + 1), ceiling)
    return 100.0, ceiling


def _have(tool: str) -> bool:
    """Whether every ``+``-joined requirement is present: a program on PATH,
    or ``libopus``, which is a library rather than a program."""
    import shutil

    for part in tool.split("+"):
        if part == "demand":
            # Recorded noise: present in the cache, or fetchable.
            import os

            from .degrade import ENVIRONMENTS
            from .fetch import missing

            if missing(ENVIRONMENTS.values()) and os.environ.get("EARSHOT_NO_DOWNLOAD"):
                return False
        elif part == "libopus":
            from .degrade import _libopus

            if _libopus() is None:
                return False
        elif shutil.which(part) is None:
            return False
    return True


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def default_material(rate: int = 48000, seconds: float = 12.0) -> np.ndarray:
    """Synthetic speech-like material, for when there is no recording.

    Not a substitute for real voices and not offered as one: it exists so
    the bench, its tests and CI can run anywhere. It is a pulse train
    through moving formant resonances with pauses — enough structure that
    the dynamics and band metrics mean something, and enough silence that
    the noise floor is measurable.
    """
    from scipy import signal as _signal

    rng = np.random.default_rng(11)
    n = int(seconds * rate)
    t = np.arange(n) / rate

    f0 = 110 + 20 * np.sin(2 * np.pi * 0.7 * t)
    excitation = _signal.square(2 * np.pi * np.cumsum(f0) / rate, duty=0.06)
    excitation += 0.05 * rng.normal(0, 1, n)

    out = np.zeros(n)
    for centre, base, gain in ((520, 620, 1.0), (1200, 900, 0.5), (2600, 1200, 0.25)):
        sweep = centre + base * 0.25 * np.sin(2 * np.pi * 1.3 * t + centre)
        sos = _signal.butter(
            2, [np.clip(sweep.mean() * 0.6, 60, rate / 2 - 100) / (rate / 2),
                np.clip(sweep.mean() * 1.6, 120, rate / 2 - 50) / (rate / 2)],
            btype="band", output="sos",
        )
        out += gain * _signal.sosfilt(sos, excitation)

    # Pauses, so there is a floor to measure between the "words".
    gate = np.ones(n)
    for start in range(0, n, int(1.5 * rate)):
        gate[start : start + int(0.5 * rate)] = 0.0
    ramp = int(0.02 * rate)
    gate = np.convolve(gate, np.ones(ramp) / ramp, mode="same")

    out *= gate
    out /= np.abs(out).max() + 1e-9
    out *= 0.3
    out += 10 ** (-60 / 20) * rng.normal(0, 1, n)  # a real recording has a floor
    return out.astype(np.float32)
