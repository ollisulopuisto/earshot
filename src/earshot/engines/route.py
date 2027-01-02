"""Choose the engine by the damage: first the repairs that leave the voice alone, then
one model for what is still wrong, or nothing at all.

    earshot restore mic.wav --engine route          # the measured defaults
    earshot restore mic.wav --engine route:band=sidon,sig=unipase

The damage is found by the detectors of ``gate``. ``process`` decides for the input it is
given. For a file, ``settle`` first listens to samples of the whole track and settles on
one model, so a speaker does not change sound between one minute and the next. That
assumes one microphone per file; a file with several voices in it gets the model most of
it needs.
"""

from __future__ import annotations

import re
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from .. import speech as speech_times
from . import (
    EngineError,
    Loaded,
    comb,
    cpu_thread_budget,
    gate,
    keepvoice,
    mlx_gpu,
    register,
)
from .declip import clipped
from .fillgaps import gaps

# In the order they choose a model. Zeros last: any engine that treats
# something worse is preferred to one that only guards silence.
KINDS = ("band", "clip", "gap", "hum", "sig", "bak", "zero")

HUM_AT = re.compile(r"mains hum: (\d+) Hz")

# These rebuild only the samples that are damaged and return the rest exactly,
# so the route may run them on audio with no other finding, however little
# there is to repair, and may run both. Clipping first: a filled gap may peak above the
# rail and hide it.
EXACT = {"clip": "declip", "gap": "fillgaps"}
# These leave the voice as it was, so a model may still follow them.
REPAIRS = {**EXACT, "hum": "dehum"}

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
# RE-USE that keeps laughter, where MossFormer2 removed some. keepvoice since 2026-12-27:
# Sidon left out a reply that RE-USE had kept, the worst of three in the owner's ears.
# RE-USE at 24 kHz on calls since 2026-12-28: it was 90 % of the GPU's work there and takes
# half the time of 48 kHz. Sidon after it hears 16 kHz, and a call ends below 12.
PICKED_ROUTE = {
    **DEFAULT_ROUTE,
    "band": "chain:reuse:laughter:24000+keepvoice:sidon:cpp",
    "sig": "chain:wpe+reuse:laughter",
    "bak": "reuse:laughter",
}


def default_route() -> dict[str, str]:
    from . import audiocpp

    return dict(PICKED_ROUTE if audiocpp.offered() else DEFAULT_ROUTE)


class Choice(NamedTuple):
    repaired: np.ndarray  # the input after the repairs
    repairs: list[str]
    model: str | None
    why: str  # it needs that model
    reasons: list[str]
    hum_db: float = -np.inf  # level of the hum that was taken out


class RouteEngine:
    # The one engine that listens for the owner's turns; ``--speech`` is refused
    # for anything else rather than silently ignored.
    takes_speech = True

    def __init__(self, rules: dict[str, str]):
        self.rules = dict(rules)
        self.models = {k: spec for k, spec in self.rules.items() if REPAIRS.get(k) != spec}
        self.name = "route(" + ",".join(f"{k}={v}" for k, v in self.rules.items()) + ")"
        self._loaded: dict[str, object] = {}
        self.last_choice: str | None = None
        self.last_reasons: list[str] = []

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        choice = self.choose(np.asarray(audio, dtype=np.float32).reshape(-1), rate)
        steps = [*choice.repairs, *([choice.model] if choice.model else [])]
        self.last_choice, self.last_reasons = _joined(steps), choice.reasons
        return self.run(choice.model, choice.repaired, rate) if choice.model else choice.repaired

    def choose(self, x: np.ndarray, rate: int) -> Choice:
        found = gate.measured(x, rate)
        repairs, notes = self.repairs(x, rate, {kind for kind, _ in found})
        reasons = [why for _, why in found] + notes
        out, hum_db = x.copy(), -np.inf
        for spec in repairs:
            before, out = out, self.run(spec, out, rate)
            if spec == REPAIRS["hum"]:
                hum_db = _db(before - out)
        if repairs:  # they may have been all it needed
            found = gate.measured(out, rate)
        kinds = {kind for kind, _ in found}
        first = next((k for k in KINDS if k in kinds and k in self.models), None)
        if "bak" in self.models and first in (None, "zero"):
            noise = gate.isolated(out, rate)
            if noise:
                first, found, reasons = "bak", noise, reasons + [why for _, why in noise]
        why = next((why for kind, why in found if kind == first), "")
        return Choice(out, repairs, self.models.get(first), why, reasons, hum_db)

    def run(self, spec: str, x: np.ndarray, rate: int) -> np.ndarray:
        return self.run_all(spec, [x], rate)[0]

    def run_all(self, spec: str, xs: list[np.ndarray], rate: int) -> list[np.ndarray]:
        from . import load as load_engine
        from . import process_all

        if spec not in self._loaded:
            self._loaded[spec] = load_engine(spec).engine
        return [np.asarray(y, dtype=np.float32)
                for y in process_all(self._loaded[spec], xs, rate)]

    def repairs(self, x: np.ndarray, rate: int, kinds: set[str]) -> tuple[list[str], list[str]]:
        """The repairs that are due, the exact ones however little there is to repair,
        and what was found by looking for that little."""
        present = {"clip": int(np.count_nonzero(np.logical_or(*clipped(x, rate)))),
                   "gap": len(gaps(x, rate))}
        # Only where the rule still names the exact engine: a model in its
        # place would touch the whole file for one sample.
        due = [kind for kind, engine in REPAIRS.items()
               if self.rules.get(kind) == engine and (present.get(kind) or kind in kinds)]
        unit = {"clip": "clipped samples", "gap": "gaps inside speech"}
        return ([REPAIRS[kind] for kind in due],
                [f"{present[kind]} {unit[kind]}" for kind in due if kind not in kinds])

    def settle(self, path, speech: list[tuple[float, float]] | None = None) -> SettledRoute:
        """Choose once for a whole file: one microphone, one speaker.

        Listens to the stretches where the owner of the microphone is loudest, spread
        over the track, and takes the model that most of that speech needs. Reading
        everything would run a voice isolator over the hour just to choose.

        ``speech``, from ``earshot.speech.read``, says when the owner speaks. Then nothing
        else is listened to, and the model gets nothing else.
        """
        import soundfile as sf

        with sf.SoundFile(str(path)) as file:
            rate = file.samplerate
            levels = _levels(file)
            stretches = _samples(levels, speech)

            def listen(start: int) -> Choice:
                with sf.SoundFile(str(path)) as own:
                    own.seek(start * rate)
                    x = own.read(SAMPLE_S * rate, dtype="float32", always_2d=True).mean(axis=1)
                return self.choose(x, rate)

            gate.warm_up()  # its models load once, before the threads ask for them
            votes: Counter[str | None] = Counter()
            why: dict[str | None, str] = {}  # the first sample that said so
            mains, hum_db = set(), -np.inf
            left = sum(seconds for _, seconds in stretches)
            listeners = min(cpu_thread_budget(), LISTENERS)
            with ThreadPoolExecutor(listeners) as pool:
                coming = deque(pool.submit(listen, start) for start, _ in stretches[:listeners])
                for i, (_, seconds) in enumerate(stretches):
                    said = coming.popleft().result()
                    votes[said.model] += seconds
                    why.setdefault(said.model, said.why)
                    mains.update(HUM_AT.findall(" ".join(said.reasons)))
                    hum_db = max(hum_db, said.hum_db)
                    left -= seconds
                    if self._decided(votes, left):
                        break
                    if i + listeners < len(stretches):
                        coming.append(pool.submit(listen, stretches[i + listeners][0]))
        model = self._most_needed(votes)
        unheard = np.percentile(levels, 95) - UNHEARD_DB if votes else -np.inf
        settled = SettledRoute(self, model, why.get(model, ""),
                               votes[model] / votes.total() if votes else 0.0,
                               mains.pop() if len(mains) == 1 else None,
                               unheard if hum_db < unheard else -np.inf, speech,
                               _loud(levels, speech))
        # ``PAUSE_S`` without a sound has at least two whole seconds of it.
        silent = levels < speech_times.SILENCE_DB
        settled.closed = bool((silent[1:] & silent[:-1]).any())
        return settled

    def _most_needed(self, votes: Counter[str | None]) -> str | None:
        # Untouched unless at least half of the speech needs something: a model
        # that was not needed costs more of the voice than one that was missed.
        needed = {model: seconds for model, seconds in votes.items() if model}
        if not needed or sum(needed.values()) < 0.5 * votes.total():
            return None
        # Zeros last here too: they are pauses, not a fault in the voice.
        silence = self.models.get("zero")
        return max(needed, key=lambda spec: (spec != silence, needed[spec]))

    def _decided(self, votes: Counter[str | None], left: float) -> bool:
        """Whether ``left`` more seconds of speech can no longer change the choice."""
        half = 0.5 * (votes.total() + left)
        needed = {model: seconds for model, seconds in votes.items() if model}
        so_far = sum(needed.values())
        if so_far + left < half:
            return True
        leader = self._most_needed(votes)
        if so_far < half or leader in (None, self.models.get("zero")):
            return False
        others = [v for m, v in needed.items() if m not in (leader, self.models.get("zero"))]
        return needed[leader] > max(others, default=0) + left or left == 0


# Ten seconds is what the detectors' limits were measured on. A longer sample more
# often straddles a good and a bad stretch; sixteen make under three minutes to
# listen to, whatever the track's length.
SAMPLE_S, SAMPLES = 10, 16
# Samples heard at once. On a 56-minute call four took as long as nine, 19 s, for 37 % less
# CPU, as they can stop early; on five minutes they took 3 s more (2026-12-28, M1 Max).
LISTENERS = 4
# A second belongs to the owner of the microphone when it is this close to the
# track's loud seconds. Bleed in real sessions sat 14 to 16 dB under the owner's
# voice (docs/handover.md, 2026-12-24).
OWN_WITHIN_DB = 12.0
# Hum this far under the loud seconds is not heard: with speech at 70 dB SPL, a loud
# conversation, it is at 0. Where the pauses leave no room for more, the search for it is
# skipped: most of the CPU work on 45 of the 57 pieces of a real call (2026-12-29), where it
# also "found" -86 dB of hum in a minute whose quietest moment was at -132. A gate can hide
# hum in the pauses, so listening must not have found any in the speech either.
UNHEARD_DB = 70.0
STEADY_S = 30  # hum may start in the middle of a minute, so each of these needs its pause
# Below this no one spoke into the microphone; `reuse` draws the same line.
UNUSED_DB = -65.0
LEARN_S = 5


def _db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


def _levels(file) -> np.ndarray:
    """The level of every second of an open file, dB."""
    return np.array([_db(block.mean(axis=1))
                     for block in file.blocks(file.samplerate, dtype="float32", always_2d=True)])


def _told(level: np.ndarray, speech) -> np.ndarray:
    """Which seconds are the owner's, by at least half; all of them when nobody told."""
    if speech is None:
        return np.ones(len(level), dtype=bool)
    share = np.zeros(len(level))
    for a, b in speech:
        for i in range(int(a), min(len(level), int(np.ceil(b)))):
            share[i] += min(b, i + 1) - max(a, i)
    return share >= 0.5


def _loud(level: np.ndarray, speech) -> float:
    """dB above which a sound is as loud as the owner's own speech."""
    told = _told(level, speech)
    if speech is None or not told.any():
        return np.inf
    return float(np.percentile(level[told], 95)) - speech_times.MISSED_WITHIN_DB


def _samples(level: np.ndarray, speech=None) -> list[tuple[int, float]]:
    """``(start, seconds of the owner's speech)``: the best stretch of each part of the track."""
    told = _told(level, speech)
    if not told.any() or np.percentile(level[told], 95) < UNUSED_DB:
        return []
    own = told & (level > np.percentile(level[told], 95) - OWN_WITHIN_DB)
    total = np.concatenate([[0], np.cumsum(own)])
    starts = np.arange(0, max(1, len(level) - SAMPLE_S + 1), SAMPLE_S)
    speech = total[np.minimum(starts + SAMPLE_S, len(level))] - total[starts]
    best = [max(part, key=lambda i: speech[i])
            for part in np.array_split(np.arange(len(starts)), min(SAMPLES, len(starts)))]
    return [(int(starts[i]), float(speech[i])) for i in best if speech[i]]


class SettledRoute:
    """What ``route`` chose for one file: the same model from start to end.

    Clipping, gaps and hum are still found where they are: their repairs touch only what
    they find. Hum above all, which ten seconds are often too short to hear."""

    def __init__(self, route: RouteEngine, model: str | None, reason: str, share: float,
                 mains: str | None = None, unheard: float = -np.inf,
                 speech: list[tuple[float, float]] | None = None, loud_db: float = np.inf):
        self.route, self.model, self.reason, self.share = route, model, reason, share
        self.mains = mains  # hertz, where every sample with a hum had the same
        self.unheard = unheard  # dB; hum under this may stay
        self.speech, self.loud_db = speech, loud_db  # None: the model gets everything
        self.background_db: float | None = None  # what the model last did to it
        self.closed = False  # by a gate or an editor, for some of the time
        # Two minutes are repaired side by side, and go to a model in one start.
        self.ahead, self.at_once = 2, 2 if model else 1
        self.name = route.name
        self.parts = 0
        self.repaired: Counter[str] = Counter()  # in how many of the parts each did something

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        return self.finish(audio, self.prepare(audio, rate), rate)

    def prepare(self, audio: np.ndarray, rate: int,
                start: int = 0) -> tuple[np.ndarray, list[str], list[tuple[int, int]]] | None:
        """The repairs, which need only the CPU: hum took 15 to 25 CPU seconds for a minute
        of a call (2026-12-28, busy M1 Max). None where there is nothing to restore."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not len(x) or max(_db(x[at : at + rate]) for at in range(0, len(x), rate)) < UNUSED_DB:
            return None  # a model may invent a voice here
        out, did = x.copy(), []
        for spec in self.route.repairs(x, rate, {"hum"} if self._may_hum(x, rate) else set())[0]:
            here = f"{spec}:{self.mains}" if spec == "dehum" and self.mains else spec
            with mlx_gpu.left_alone(bool(self.model)):  # the model before needs the GPU
                before, out = out, self.route.run(here, out, rate)
            if not np.array_equal(before, out):
                did.append(spec)
        spans = speech_times.sounding(x, rate)
        if self.speech is not None:
            spans = speech_times.both(
                spans, speech_times.within(self.speech, start, out, rate, self.loud_db))
        return out, did, spans

    def _may_hum(self, x: np.ndarray, rate: int) -> bool:
        parts = np.array_split(x, max(1, len(x) // (STEADY_S * rate)))
        return any(comb.at_most(part, rate) >= self.unheard for part in parts)

    def finish(self, audio: np.ndarray, prepared, rate: int) -> np.ndarray:
        return self.finish_all([audio], [prepared], rate)[0]

    def finish_all(self, chunks, prepared, rate: int) -> list[np.ndarray]:
        """``finish`` for several chunks, in the order of the recording."""
        self.parts += len(chunks)
        out = []
        for audio, one in zip(chunks, prepared, strict=True):
            if one is None:
                out.append(np.asarray(audio, dtype=np.float32).reshape(-1).copy())
            else:
                out.append(one[0])
                self.repaired.update(one[1])
        sent = [i for i, one in enumerate(prepared) if one is not None] if self.model else []
        pieces = [out[i][a:b] for i in sent for a, b in prepared[i][2]]
        made = iter(self.route.run_all(self.model, pieces, rate) if pieces else [])
        for i in sent:
            spans = prepared[i][2]
            here = [next(made) for _ in spans]
            if self.speech is not None or self.closed:
                most = speech_times.PIECE_DB if self.speech is None else speech_times.TURN_DB
                here = [speech_times.as_loud(out[i][a:b], y, rate, most)
                        for (a, b), y in zip(spans, here, strict=True)]
            heard = speech_times.sounding(out[i], rate)
            if self.speech is not None and self.background_db is None and not spans and heard:
                # Before the first turn: a few seconds are enough to hear what it will do.
                part = out[i][heard[0][0] : heard[0][1]][: LEARN_S * rate]
                self.background_db = speech_times.quieter_db(
                    [part], self.route.run_all(self.model, [part], rate), rate)
            if spans == [(0, len(out[i]))]:
                out[i] = here[0]
                continue
            if self.speech is not None:
                quieter = speech_times.quieter_db([out[i][a:b] for a, b in spans], here, rate)
                if quieter is not None:
                    self.background_db = quieter
            # Without anyone's times, what the model did not get is digital silence.
            out[i] = speech_times.placed(out[i], spans, here, self.background_db or 0.0, rate)
        return out

    def __str__(self) -> str:
        if not self.model:
            return "no model"
        return f"{self.model} ({self.reason}; {self.share:.0%} of the speech heard)"


def _joined(steps: list[str]) -> str | None:
    if len(steps) < 2:
        return steps[0] if steps else None
    return "chain:" + "+".join(spec.removeprefix("chain:") for spec in steps)


def parse(argument: str) -> dict[str, str]:
    """``route`` (the measured defaults) or ``route:band=sidon,sig=unipase``.

    Of the sounds a model left out, those that may be a voice are put back; ``keep=all``
    puts back every one the recording had, ``keep=none`` nothing.
    """
    rules, keep = {}, None
    for part in filter(None, argument.split(",")):
        kind, _, spec = part.partition("=")
        if kind == "keep":
            if spec not in keepvoice.KEEP:
                raise EngineError(f"keep is voices, all or none; got {spec!r}")
            keep = spec
            continue
        if kind not in KINDS or not spec:
            raise EngineError(
                f"route takes kind=engine pairs with kinds {', '.join(KINDS)}; got {part!r}")
        rules[kind] = spec
    rules = rules or default_route()
    if keep is None:
        return rules
    if not any("keepvoice:" in spec for spec in rules.values()):
        raise EngineError("nothing in this route puts sounds back, so keep would do nothing")
    if keep == keepvoice.KEEP[0]:
        return rules
    return {kind: spec.replace("keepvoice:", f"keepvoice:{keep}:") for kind, spec in rules.items()}


@register("route")
def _load_route(argument: str) -> Loaded:
    rules = parse(argument)
    started = time.perf_counter()
    return Loaded(RouteEngine(rules), load_seconds=time.perf_counter() - started,
                  notes={"rules": rules})
