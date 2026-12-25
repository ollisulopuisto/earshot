"""A microphone's colour, pulled part of the way towards an average voice.

    earshot bench --engine voicetone
    earshot bench --engine chain:dpdfnet+voicetone
    earshot bench --engine voicetone:moving
    earshot bench --engine voicetone:whole-take.wav   # measured there, applied here

Why it exists: the owner, listening blind (2026-12-23), preferred dxRevive on
his own microphone. dxRevive had moved its tone by up to 10 dB; every engine
here had moved it by under 1. Nothing in this file is fitted to dxRevive's
output. The target is open speech: 108 VCTK speakers (CC BY 4.0, University of
Edinburgh), recorded with a studio microphone in a hemi-anechoic chamber.
``scripts/build_voice_tone.py`` makes ``voice_tone.json`` from them.

The input's long-term spectrum differs from the average for two reasons, the
microphone and the speaker, and one recording cannot say which. Correcting all
of the difference would flatten the speaker: on a neutral microphone it leaves
4.6 dB of error where there was none. So each band is corrected only as far as
the spread between speakers makes the microphone the likelier cause (a Wiener
estimate, with the covariance of the 108 as the speaker part). On VCTK speakers
left out of the target, with random colour added, the error went from 3.0 to
2.1 dB and from 4.5 to 2.8; with no colour added it rose from 0 to 1.5
(``build_voice_tone.py --check``).

``voicetone`` is one gain for the whole take. ``voicetone:moving`` follows a
speaker who leans away: over one 16-minute take (2026-12-23) the owner's 4.5-11 kHz
moved by 12 dB between the 10th and 90th percentile of 8 s windows, which no fixed
gain can mend. Zero phase either way, so nothing moves in time. A band the
input does not hold is left alone, and a band is turned up only as far as the
voice stands above the quietest moments there: the rest would be noise. Below
150 Hz the spectrum says how high the voice is, not what the microphone does, so
nothing is fitted there and the lowest fitted band's gain is held.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import EngineError, Loaded, register

CENTRES = 1000 * 2.0 ** (np.arange(-11, 14) / 3)  # third octaves, 79 Hz to 20 kHz
SPEECH = (CENTRES >= 300) & (CENTRES <= 3000)
_DATA = json.loads((Path(__file__).parent / "voice_tone.json").read_text())
TARGET_DB = np.array(_DATA["target_db"])
SPEAKER_COVARIANCE = np.array(_DATA["covariance"])

LIMIT_DB = 6.0
FIT_FROM_HZ = 150.0
# Further than this under the average, a band is cut off rather than coloured, and
# so is everything above it. A dull microphone here read 15 dB under at 12.7 kHz and
# 37 at 16 kHz.
MISSING_DB = 25.0
# How strong a colour to expect, as the spread in dB of a smooth random curve
# with a knot about every octave. Of 2, 3, 4 and 6, 3 lost least on the held-out
# speakers over added colours of 0 to 6 dB.
COLOUR_DB = 3.0
KNOTS = 8
# A band is turned up in full when its speech is 15 dB over its floor, not at all at 6.
SNR_NONE_DB, SNR_FULL_DB = 6.0, 15.0
FRAME_SECONDS = 4096 / 48000
PIECE_SECONDS = 60
TAPS_SECONDS = 0.17
WINDOW_SECONDS, HOP_SECONDS = 12.0, 4.0
# A window this far under the take's loud ones holds someone else's voice leaking in.
OWN_VOICE_DB = 12.0


def _colour_covariance() -> np.ndarray:
    position = np.linspace(0, 1, len(CENTRES))
    basis = np.array([np.interp(position, np.linspace(0, 1, KNOTS), row) for row in np.eye(KNOTS)])
    basis -= basis[:, SPEECH].mean(axis=1, keepdims=True)
    return COLOUR_DB**2 * basis.T @ basis


def band_powers(x: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean power per third octave for every frame, and each frame's speech-band
    power. In pieces, so an hour does not need its spectrogram in memory."""
    from scipy import signal

    x = np.asarray(x, dtype=np.float32)
    n = int(round(FRAME_SECONDS * rate))
    freqs = np.fft.rfftfreq(n, 1 / rate)
    ratio = 2 ** (1 / 6)
    masks = [(freqs >= c / ratio) & (freqs < c * ratio) for c in CENTRES]
    weights = np.array([m / max(m.sum(), 1) for m in masks])
    loud = (freqs >= 200) & (freqs < 8000)
    bands, energy = [], []
    step = int(PIECE_SECONDS * rate)
    for start in range(0, len(x), step):
        piece = x[start : start + step]
        if len(piece) < n:
            break
        _, _, z = signal.stft(piece, rate, nperseg=n, noverlap=n // 2, boundary=None, padded=False)
        power = np.abs(z) ** 2
        bands.append(weights @ power)
        energy.append(power[loud].sum(axis=0))
    if not bands:
        return np.empty((len(CENTRES), 0)), np.empty(0)
    return np.concatenate(bands, axis=1), np.concatenate(energy)


def speech_and_floor(x: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Band levels in dB of the speech, and each band's own quietest tenth; None
    when there is nothing to measure. The floor is taken band by band because a
    gated take has no pauses to measure noise in: a vowel leaves the top quiet
    and shows it there."""
    bands, energy = band_powers(x, rate)
    heard = energy > 1e-14  # digital silence says nothing about either
    if heard.sum() < 10:
        return None
    bands, level = bands[:, heard], 10 * np.log10(energy[heard])
    speech = level > np.percentile(level, 95) - 20
    return (10 * np.log10(bands[:, speech].mean(axis=1) + 1e-20),
            10 * np.log10(np.percentile(bands, 10, axis=1) + 1e-20))


def gain_db(audio: np.ndarray, rate: int) -> np.ndarray:
    """The correction for each of ``CENTRES``, in dB."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    gain = np.zeros(len(CENTRES))
    measured = speech_and_floor(x, rate)
    if measured is None:
        return gain
    speech, floor = measured
    difference = TARGET_DB - (speech - speech[SPEECH].mean())
    held = (CENTRES >= FIT_FROM_HZ) & (CENTRES * 2 ** (1 / 6) <= rate / 2)
    missing = np.flatnonzero((difference > MISSING_DB) & (CENTRES > 3000))
    if len(missing):
        held[missing[0] :] = False
    if (held & SPEECH).sum() < SPEECH.sum():
        return gain
    colour = _colour_covariance()[np.ix_(held, held)]
    speaker = SPEAKER_COVARIANCE[np.ix_(held, held)]
    gain[held] = colour @ np.linalg.solve(colour + speaker, difference[held])
    gain[held] -= gain[SPEECH].mean()
    gain[CENTRES < FIT_FROM_HZ] = gain[held][0]
    trust = np.clip((speech - floor - SNR_NONE_DB) / (SNR_FULL_DB - SNR_NONE_DB), 0, 1)
    gain = np.where(gain > 0, gain * trust, gain)
    return np.clip(gain, -LIMIT_DB, LIMIT_DB)


def moving_gains(x: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Times in samples and a gain for each: measured over ``WINDOW_SECONDS``
    around it, or held from the neighbours where the speaker is silent."""
    hop, half = int(HOP_SECONDS * rate), int(WINDOW_SECONDS * rate / 2)
    times = np.arange(hop // 2, max(len(x), hop // 2 + 1), hop)
    pieces = [x[max(0, t - half) : t + half] for t in times]
    level = np.array([10 * np.log10(np.mean(np.square(p, dtype=np.float64)) + 1e-20) for p in pieces])
    own = level > np.percentile(level, 90) - OWN_VOICE_DB
    measured = np.array([gain_db(p, rate) if ok else np.zeros(len(CENTRES)) for p, ok in zip(pieces, own, strict=True)])
    index = np.arange(len(times))
    gains = np.stack([np.interp(index, index[own], band[own]) for band in measured.T], axis=1)
    return times, gains


def _filter(x: np.ndarray, rate: int, gain: np.ndarray) -> np.ndarray:
    from scipy import signal

    half = int(TAPS_SECONDS * rate / 2)
    freqs = np.fft.rfftfreq(2 * half, 1 / rate)
    curve = np.interp(np.log2(np.maximum(freqs, 1.0)), np.log2(CENTRES), gain)
    taps = np.fft.fftshift(np.fft.irfft(10 ** (curve / 20), 2 * half))
    taps = np.append(taps, taps[0]) * np.hanning(2 * half + 1)
    return signal.oaconvolve(x.astype(np.float64), taps, mode="full")[half : half + len(x)]


class VoiceToneEngine:
    def __init__(self, gain: np.ndarray | None = None, name: str = "voicetone", moving: bool = False):
        """``gain`` in dB per ``CENTRES``; None measures each input for itself."""
        self.gain, self.name, self.moving = gain, name, moving

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if self.moving and len(x) > HOP_SECONDS * rate:
            return self._move(x, rate)
        gain = gain_db(x, rate) if self.gain is None else self.gain
        return _filter(x, rate, gain).astype(np.float32) if np.any(gain) else x.copy()

    def _move(self, x: np.ndarray, rate: int) -> np.ndarray:
        """Each gain filters its own stretch, crossfaded into the next one's."""
        times, gains = moving_gains(x, rate)
        out, hop = np.zeros(len(x)), int(HOP_SECONDS * rate)
        reach = int(TAPS_SECONDS * rate)
        for i, (centre, gain) in enumerate(zip(times, gains, strict=True)):
            start = 0 if i == 0 else centre - hop
            stop = len(x) if i == len(times) - 1 else min(len(x), centre + hop)
            a, b = max(0, start - reach), min(len(x), stop + reach)
            y = _filter(x[a:b], rate, gain)[start - a : stop - a]
            distance = (np.arange(start, stop) - centre) / hop
            weight = 1 - np.abs(distance)
            if i == 0:
                weight[distance < 0] = 1
            if i == len(times) - 1:
                weight[distance > 0] = 1
            out[start:stop] += y * weight
        return out.astype(np.float32)


@register("voicetone")
def _load(argument: str) -> Loaded:
    """``voicetone``, ``voicetone:moving``, or ``voicetone:FILE`` to measure FILE once and give every
    input that correction: a few seconds say little about a voice."""
    started = time.perf_counter()
    engine = VoiceToneEngine()
    if argument == "moving":
        engine = VoiceToneEngine(name="voicetone(moving)", moving=True)
    elif argument:
        from .. import audio

        if not Path(argument).is_file():
            raise EngineError(f"no recording at {argument}")
        engine = VoiceToneEngine(gain_db(*audio.read(Path(argument))), "voicetone(measured)")
    return Loaded(engine, load_seconds=time.perf_counter() - started,
                  notes={"limit_db": LIMIT_DB, "colour_db": COLOUR_DB})
