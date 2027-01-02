"""Mains hum and buzz, removed by subtraction rather than by filtering.

    earshot bench --engine dehum          # finds 50 or 60 Hz itself
    earshot bench --engine dehum:50       # European mains only
    earshot bench --engine dehum:50@1     # the first version, 1 Hz wide

Since 2026-12-23 ``dehum`` fits the whole harmonic family at once
(``earshot.engines.comb``) and falls back on what is described below when it
does not find three harmonics, as with a lone 50 Hz tone. With a bandwidth
given, only the first version runs; results stored as ``dehum(50)`` are its.

Hum is the one damage here that needs no model at all: it is a sum of
sinusoids whose frequencies are known to within a hertz before the file is
opened. What it needs is care, because the obvious tool — a comb of fixed
notches — fails in two ways. The mains frequency drifts by tenths of a hertz,
so a notch narrow enough to spare the voice misses the twentieth harmonic;
and a notch wide enough to catch it takes a slice out of every voice whose
pitch passes through.

**How.** The fundamental is tracked, block by block, by fitting the
harmonics' combined energy over a fine grid around the nominal frequency.
Each harmonic is then *demodulated*: multiplied down to 0 Hz by the tracked
phase, averaged over about a second, and multiplied back up. What survives
the averaging is whatever sat still at that frequency for a second — hum —
while a voice passing through the same frequency moves on long before the
average notices it. The estimate is subtracted. Nothing below, between or
above the harmonics is touched, and the phase of the voice is untouched
everywhere.

**Which harmonics.** Only those that stand clear of their neighbourhood.
A harmonic is treated if its steady level beats the level measured the same
way a few hertz either side by ``PROMINENCE_DB``. That is what keeps the
engine from subtracting anything from a recording that has no hum — the
first thing the `clean` recipe will check.

A guess at the right defaults, not a measured optimum: no hum has yet been
found in this project's own material, so the recipe it is tested against is
the textbook one.
"""

from __future__ import annotations

import functools

import numpy as np

from . import EngineError, Loaded, comb, cpu_thread_budget, register

# Tracking and averaging happen on a decimated baseband. 10 ms blocks are far
# shorter than the averaging window, so the decimation costs nothing audible.
BLOCK_S = 0.01

# Bandwidth of the averaging, in Hz: the width of each notch. One hertz
# spares everything a voice does and follows a drift of half a hertz a
# second at the fundamental.
DEFAULT_BANDWIDTH_HZ = 1.0

# How far a harmonic must stand above its neighbourhood to be treated.
# Swept on six 10 s EARS excerpts (three speakers), survey/local threshold
# against false harmonics found on the clean excerpts and the mean `tonal`
# residue removed on `hum` and `buzz`:
#
#     6/6 dB:  0 false,  6.3 dB hum,  1.6 dB buzz
#     4/4 dB:  7 false,  6.0 dB,      1.4 dB
#     3/3 dB: 25 false,  4.7 dB,      0.2 dB
#     4/2 dB: 47 false,  3.7 dB,     -0.1 dB
#
# Looser thresholds do not even buy more removal: the extra "harmonics" are
# the voice, and subtracting them adds error at the lines being measured.
PROMINENCE_DB = 6.0

# The second test, per harmonic on the tracked baseband, after the survey.
# Lowered to 1 dB it let four harmonics through on a recording with no hum.
LOCAL_PROMINENCE_DB = 6.0

# Harmonics are sought up to here. Buzz reaches several kHz; beyond this
# the voice dominates and a mistake costs more than a residue.
TOP_HZ = 6000.0

# The fundamental is re-estimated over windows this long.
TRACK_S = 2.0

# Harmonics worked on at once.
WORKERS = 4

# Blocks demodulated or put back at a time: a second, which stays in the cache.
PIECE_BLOCKS = 100

# Search range around the nominal mains frequency.
SEARCH_HZ = 1.0


def _moving_average(z: np.ndarray, length: int) -> np.ndarray:
    """Centred boxcar of odd length, edges averaged over what exists."""
    n, half = len(z), length // 2
    c = np.concatenate(([0], np.cumsum(z)))
    if n < length:
        idx = np.arange(n)
        lo = np.maximum(0, idx - half)
        hi = np.minimum(n, idx + half + 1)
        return (c[hi] - c[lo]) / (hi - lo)
    rising = np.arange(half + 1, length)
    return np.concatenate([
        c[half + 1 : length] / rising,
        (c[length:] - c[:-length]) / length,
        (c[n] - c[n - 2 * half : n - half]) / rising[::-1]])


def _baseband(x: np.ndarray, phase: np.ndarray, k: int, block: int) -> np.ndarray:
    """Harmonic ``k`` of ``x`` moved to 0 Hz, lowpassed and averaged into blocks.

    A piece at a time, with what the averages reach beside it: the same values as at
    once, where each worker held 1/3 GB for a minute at 48 kHz (2026-12-29).

    A single block average is not enough, and measured to matter: its
    response has sidelobes, and decimating to 100 Hz folds a voice's
    harmonic lying a hertz or two from 150, 250, 350 Hz onto the 50 Hz
    estimate. On a low male voice that folded speech was as loud as the hum,
    and subtracting the estimate *added* 2.7 dB of error rather than taking
    the hum out. Three boxcars in cascade (a CIC filter) push the folded
    region down by the cube of one sidelobe instead.
    """
    odd = block | 1
    # Reflected at the ends, so the first and last blocks are averaged over
    # a full window too. Truncated windows reject a voice far less well, and
    # the smoothing after this extends the ends by odd reflection, so one
    # contaminated edge block was amplified into -49 dB of error in the first
    # half-second of every excerpt, louder than the hum it was removing.
    n, out = len(x), []
    edge = min(2 * odd, n - 1)
    for a in range(0, n, PIECE_BLOCKS * block):
        b = min(n, a + PIECE_BLOCKS * block)
        near = slice(max(0, a - edge), min(n, b + edge))
        shifted = x[near] * np.exp(-1j * k * phase[near])
        beyond = (near.start - (a - edge), b + edge - near.stop)
        if any(beyond):
            shifted = np.pad(shifted, beyond, mode="reflect")
        level = _moving_average(_moving_average(shifted, odd), odd)[edge : edge + b - a]
        whole = len(level) // block * block
        out.append(level[:whole].reshape(-1, block).mean(axis=1))
        if whole < len(level):
            out.append(level[whole:].mean(keepdims=True))
    return np.concatenate(out)


@functools.lru_cache(maxsize=32)
def _smoothing_sos(bandwidth_hz: float, block_rate: float) -> np.ndarray:
    """Cached SOS filter coefficients for baseband smoothing.

    Calculating butterworth SOS sections repeatedly per harmonic and neighbour
    involves significant overhead (designing analog filter, bilinear transform,
    pairing poles/zeros into SOS). Caching by (bandwidth_hz, block_rate) avoids
    thousands of redundant filter designs per file.
    """
    from scipy import signal

    cutoff = bandwidth_hz / 2
    return signal.butter(2, cutoff / (block_rate / 2), output="sos")


def _smooth(z: np.ndarray, bandwidth_hz: float, block_rate: float) -> np.ndarray:
    """Zero-phase lowpass of a complex baseband, so the estimate has no lag.

    Filters real and imaginary parts concurrently in a single 2D pass along
    the last axis instead of two separate `sosfiltfilt` invocations.
    """
    from scipy import signal

    cutoff = bandwidth_hz / 2
    if len(z) < 16 or cutoff >= block_rate / 2:
        return np.full_like(z, z.mean())
    sos = _smoothing_sos(bandwidth_hz, block_rate)
    pad = min(len(z) - 1, int(3 * block_rate / cutoff))
    # Stack real and imag components into shape (2, N) to run sosfiltfilt once
    stacked = np.stack((z.real, z.imag), axis=0)
    filtered = signal.sosfiltfilt(sos, stacked, axis=-1, padlen=pad, padtype="even")
    return filtered[0] + 1j * filtered[1]


class DehumEngine:
    def __init__(self, nominal: float | None = None,
                 bandwidth_hz: float = DEFAULT_BANDWIDTH_HZ):
        self.nominal = nominal
        self.bandwidth_hz = bandwidth_hz
        label = f"{nominal:g}" if nominal else "auto"
        self.name = (f"dehum({label})" if bandwidth_hz == DEFAULT_BANDWIDTH_HZ
                     else f"dehum({label}@{bandwidth_hz:g}Hz)")
        self.found: dict = {}

    # --------------------------------------------------------------- survey

    def _survey(self, x: np.ndarray, rate: int, nominals) -> dict[float, list[int]]:
        """Per mains frequency, the harmonics that stand out of the long-term spectrum.

        Done first, and cheaply, because everything after depends on it. The
        first version tracked the mains frequency on the first eight
        harmonics regardless, and on a low male voice harmonics three to
        eight sit *under* the speech: measured on one, the hum there was
        0.5 to 1.5 dB above the voice's own spectrum. Their contribution to
        the fit was the voice, the track wandered 0.16 Hz off the true
        frequency, and subtracting at the wrong phase added more than it
        removed.
        """
        from scipy import signal

        # Surveyed over the whole file, not only in the pauses. The pauses
        # were tried: hum is there whether anyone speaks or not, and on a low
        # male voice buzz harmonics above the fundamental sat only 0.5 to
        # 1.5 dB over the speech's long-term spectrum. But the quietest third
        # of a 12 s excerpt is four seconds, two Welch segments, and random
        # peaks cleared six decibels: six "harmonics" were subtracted from a
        # recording with no hum at all (-62.8 dB of change on `clean`). The
        # whole file misses buried buzz harmonics and touches nothing that
        # is not there, which is the right way round to be wrong.
        quiet = x
        segment = min(len(quiet), int(2 * rate))
        f, p = signal.welch(quiet, rate, nperseg=segment)
        level = 10 * np.log10(p + 1e-30)
        return {nominal: self._standing_out(f, level, rate, nominal) for nominal in nominals}

    @staticmethod
    def _standing_out(f: np.ndarray, level: np.ndarray, rate: int, nominal: float) -> list[int]:
        resolution = f[1] - f[0]
        found = []
        top = min(TOP_HZ, rate / 2 * 0.9)
        k = 1
        while k * nominal < top:
            centre = k * nominal
            # The peak may sit anywhere the drift can take the k-th harmonic.
            reach = max(2 * resolution, k * 0.3)
            around = slice(*np.searchsorted(f, (centre - reach - 13.0, centre + reach + 13.0)))
            away, here = np.abs(f[around] - centre), level[around]
            near = away <= reach
            ring = (away > reach + resolution) & (away <= reach + 12.0)
            if (near.any() and ring.sum() >= 4
                    and here[near].max() - np.median(here[ring]) >= PROMINENCE_DB):
                found.append(k)
            k += 1
        return found

    # ---------------------------------------------------------------- track

    def _score_grid(self, piece: np.ndarray, rate: float,
                    grid: np.ndarray, harmonics: list[int]) -> np.ndarray:
        """Sum of squared harmonic magnitudes across frequency grid via ZoomFFT.

        Evaluating the DTFT via ZoomFFT (Chirp Z-transform) computes the exact
        discrete frequency response over the narrowband grid in O(N log N)
        instead of evaluating explicit complex exponential loops O(N * F * K),
        speeding up tracking by ~20x while matching the discrete sum exactly.
        """
        from scipy.signal import ZoomFFT

        n = len(piece)
        scores = np.zeros(len(grid))
        for k in harmonics:
            f_min = k * grid[0]
            f_max = k * grid[-1]
            z = ZoomFFT(n, (f_min, f_max), len(grid), fs=rate, endpoint=True)
            vals = z(piece) / n
            scores += vals.real**2 + vals.imag**2
        return scores

    def _track(self, x: np.ndarray, rate: int, nominal: float,
               harmonics: list[int]) -> np.ndarray:
        """The mains frequency per sample, estimated block by block.

        Only on harmonics the survey found, and only on the lowest few of
        them: a higher harmonic moves further for the same drift, which
        sharpens the estimate, but it is also where speech crowds in.
        """
        use = [k for k in harmonics if k * nominal < 1000.0][:6] or harmonics[:1]
        span = int(TRACK_S * rate)
        # Decimated for the search, after a lowpass: aliasing would fold the
        # whole voice onto the harmonics being fitted.
        from scipy import signal

        step = max(1, rate // 2400)
        small = signal.decimate(x, step, ftype="fir") if step > 1 else x
        small_rate = rate / step
        span_small = max(1, span // step)
        grid = np.arange(nominal - SEARCH_HZ, nominal + SEARCH_HZ + 1e-9, 0.02)
        centres, estimates = [], []
        for start in range(0, len(small), span_small):
            piece = small[start : start + span_small]
            if len(piece) < span_small // 2 and estimates:
                break
            scores = self._score_grid(piece, small_rate, grid, use)
            best = grid[int(np.argmax(scores))]
            fine = np.arange(best - 0.02, best + 0.02 + 1e-9, 0.002)
            scores = self._score_grid(piece, small_rate, fine, use)
            estimates.append(fine[int(np.argmax(scores))])
            centres.append((start + len(piece) / 2) * step)
        if len(estimates) > 2:
            # A median over three blocks: one bad block must not drag the
            # track off the mains.
            padded = np.pad(estimates, 1, mode="edge")
            estimates = [float(np.median(padded[i : i + 3]))
                         for i in range(len(estimates))]
        if len(estimates) == 1:
            return np.full(len(x), estimates[0])
        return np.interp(np.arange(len(x)), centres, estimates)

    # ------------------------------------------------------------- process

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        out, self.found = self.treat(audio, rate)
        return out

    def treat(self, audio: np.ndarray, rate: int, first: int = 0) -> tuple[np.ndarray, dict]:
        """The result and what was found. ``found`` on the engine is for a reader of one
        recording; files restored side by side share the engine.

        A recording with none of its ``first`` harmonics, if any are asked for, is
        returned as it came, without the work of looking at the higher ones."""
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        n = len(x)
        if n < rate // 2 or not np.any(x):
            return x.astype(np.float32), {}

        # The analysis copy loses everything below 20 Hz. Infrasonic rumble
        # is common in real recordings — the studio corpus used to test this
        # holds -55 dB of it at 1 Hz — and shifted down with the fundamental
        # it lands at the edge of the decimated band, where the smoothing
        # filter turns it into a transient lasting a second at each end of
        # the file: measured as an estimate six times larger than the hum in
        # the first half-second. At 20 Hz a fourth-order filter costs the
        # 50 Hz fundamental 0.003 dB.
        from scipy import signal

        sos = signal.butter(4, 20.0 / (rate / 2), btype="high", output="sos")
        centred = signal.sosfiltfilt(sos, x - x.mean())
        surveys = self._survey(centred, rate, (self.nominal,) if self.nominal else (50.0, 60.0))
        nominal = max(surveys, key=lambda f: len(surveys[f]))
        harmonics = surveys[nominal]
        # Nothing stands out: a recording without hum is returned as it
        # came, not with a thousand tiny subtractions of the voice.
        nothing = x.astype(np.float32), {"nominal": nominal, "harmonics": []}
        lowest = [k for k in harmonics if k <= first]
        if not harmonics or (first and not lowest):
            return nothing

        frequency = self._track(centred, rate, nominal, harmonics)
        phase = 2 * np.pi * np.cumsum(frequency) / rate

        block = max(1, int(BLOCK_S * rate))
        block_rate = rate / block
        positions = np.arange((n + block - 1) // block) * block + block / 2
        # Neighbours for the second, local prominence test, in Hz either
        # side of a harmonic: beyond the notch, inside the same critical band.
        offsets = (-4.0, -2.5, 2.5, 4.0)
        # The neighbours are rotated on the decimated baseband rather than at
        # the full rate: four offsets of a few hertz sit far inside the
        # 100 Hz block rate, and doing it here made the engine four times
        # cheaper per harmonic, where it had run at 3x realtime on buzz.
        t_blocks = positions / rate
        sides = [np.exp(-2j * np.pi * offset * t_blocks) for offset in offsets]

        import concurrent.futures

        sides_matrix = np.array(sides)
        cutoff = self.bandwidth_hz / 2
        sos = _smoothing_sos(self.bandwidth_hz, block_rate)

        def eval_harmonic(k: int):
            blocks = _baseband(centred, phase, k, block)
            # Batch filter the steady block and its 4 side-neighbour offsets
            # in a single sosfiltfilt call along the last axis (shape (10, M)).
            if len(blocks) < 16 or cutoff >= block_rate / 2:
                steady = np.full_like(blocks, blocks.mean())
                around = [float(np.median(np.abs(blocks * side))) for side in sides]
            else:
                all_blocks = np.vstack([blocks[None, :], blocks[None, :] * sides_matrix])
                stacked = np.concatenate([all_blocks.real, all_blocks.imag], axis=0)
                pad = min(len(blocks) - 1, int(3 * block_rate / cutoff))
                filtered = signal.sosfiltfilt(sos, stacked, axis=-1, padlen=pad, padtype="even")
                all_smooth = filtered[:5] + 1j * filtered[5:]
                steady = all_smooth[0]
                around = [float(np.median(np.abs(all_smooth[i]))) for i in range(1, 5)]

            level = np.median(np.abs(steady))
            floor = float(np.median(around)) + 1e-12
            if 20 * np.log10(level / floor + 1e-12) < LOCAL_PROMINENCE_DB:
                return None
            return k, steady

        def without(a: int) -> np.ndarray:
            """A piece of the recording less its harmonics, added up in order."""
            at = np.arange(a, min(n, a + PIECE_BLOCKS * block))
            hum, turned = np.zeros(len(at)), phase[at[0] : at[-1] + 1]
            for k, steady in treated:
                hum += 2 * (np.interp(at, positions, steady.real) * np.cos(k * turned)
                            - np.interp(at, positions, steady.imag) * np.sin(k * turned))
            return (x[at[0] : at[-1] + 1] - hum).astype(np.float32)

        # What a harmonic did is kept as its blocks, and its wave only made a piece at a
        # time. A minute of a call took 4 GB with every wave whole (2026-12-28).
        with concurrent.futures.ThreadPoolExecutor(min(cpu_thread_budget(), WORKERS)) as pool:
            treated = [one for one in pool.map(eval_harmonic, lowest) if one]
            if first and not treated:
                return nothing
            treated += [one for one in pool.map(eval_harmonic, harmonics[len(lowest):]) if one]
            out = np.concatenate(list(pool.map(without, range(0, n, PIECE_BLOCKS * block))))

        return out, {
            "nominal": nominal, "harmonics": [k for k, _ in treated],
            "mean_frequency": float(frequency.mean())}


class LockedDehumEngine:
    """The joint fit first, the harmonic-by-harmonic version where it abstains.

    With ``share`` the track found on the first piece that hears hum is used for
    the rest of the file (``dehum:share``): the mains does not change mid-file,
    and searching for it again on every chunk is most of what the engine costs.
    """

    # How much of the file the track is found on, once, before any chunk is processed.
    SETTLE_S = 60.0

    def __init__(self, nominal: float | None = None, share: bool = False):
        self.nominal = nominal
        self.share = share
        self.track: tuple[float, float] | None = None  # (nominal, cycles per sample)
        self.name = f"dehum({f'{nominal:g}' if nominal else 'auto'}, locked)"
        if share:
            self.name += ", shared track"
        self._single = DehumEngine(nominal)
        self.found: dict = {}

    def settle(self, path, speech=None):
        """The mains track for the whole file, found once on its first piece.

        Found here rather than on whichever chunk runs first: with chunks
        processed side by side there is no first chunk, and a track that depends
        on the order the threads got there would make the file depend on
        ``--parallel``. ``speech`` is the route's, and means nothing here.
        """
        import soundfile as sf

        if not self.share:
            # Nothing to settle: this engine fits every piece on its own, and the
            # default path must not pay for a track it never uses.
            return self
        try:
            with sf.SoundFile(str(path)) as file:
                rate = file.samplerate
                piece = file.read(int(self.SETTLE_S * rate), dtype="float32", always_2d=True)
        except (OSError, RuntimeError):
            return self
        x = np.asarray(piece.mean(axis=1), dtype=np.float64)
        hum = comb.strongest(x, rate, (self.nominal,) if self.nominal else (50.0, 60.0))
        # A copy, one per file: a folder is restored by several workers through
        # one engine object, and a track kept on that object would be whichever
        # file settled last.
        settled = LockedDehumEngine(self.nominal, share=True)
        if hum is not None and hum.frequency:
            settled.track = (hum.nominal, hum.frequency)
            settled.found = {"nominal": hum.nominal, "harmonics": hum.harmonics,
                             "shared": True}
        return settled

    def _follow(self, x: np.ndarray, rate: int):
        """The hum at the track this file already settled on, if it still holds."""
        if self.track is None:
            return None
        from scipy import signal

        nominal, frequency = self.track
        if len(x) < comb.SHORTEST_S * rate or not np.any(x) or not frequency:
            return None
        pair = comb._pair(signal.sosfiltfilt(comb._highpass(rate), x - x.mean()), rate)
        return comb.follow(pair, nominal, frequency)

    def process(self, audio: np.ndarray, rate: int) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        self.found = {}
        if self.share:
            shared = self._follow(x, rate)
            if shared is not None:
                self.found = {"nominal": shared.nominal, "harmonics": shared.harmonics,
                              "shared": True}
                return (x - shared.wave).astype(np.float32)
        hum = comb.strongest(x, rate, (self.nominal,) if self.nominal else (50.0, 60.0))
        if hum is None:
            # Left for the first version: a tone or two at the bottom. When it
            # claims only higher harmonics it has mistaken a voice for them;
            # on the synthetic voice of ``probes`` it subtracted 9, 37, 67, 71.
            out, found = self._single.treat(audio, rate, 2)
            if found.get("harmonics"):
                self.found = found
            return out
        self.found = {"nominal": hum.nominal, "harmonics": hum.harmonics}
        return (x - hum.wave).astype(np.float32)


@register("dehum")
def _load(argument: str) -> Loaded:
    """``dehum``, ``dehum:50``, ``dehum:60``, ``dehum:50@2`` (bandwidth), and
    ``:share`` on any of them to follow one mains track through a whole file."""
    share = argument.endswith(":share") or argument == "share"
    if share:
        argument = argument[: -len(":share")] if argument != "share" else ""
        if "@" in argument:
            # The bandwidth form is the older engine, which fits each piece on its
            # own; reporting share in its notes while doing nothing would be a lie.
            raise EngineError(
                "dehum: a bandwidth (dehum:50@2) does not take :share; use dehum:50:share")
    nominal_text, _, bandwidth_text = argument.partition("@")
    try:
        nominal = float(nominal_text) if nominal_text else None
        bandwidth = float(bandwidth_text) if bandwidth_text else DEFAULT_BANDWIDTH_HZ
    except ValueError:
        raise EngineError(f"dehum takes a frequency and a bandwidth, got {argument!r}")
    if nominal is not None and not 40.0 <= nominal <= 70.0:
        raise EngineError(f"dehum: {nominal:g} Hz is not a mains frequency")
    engine = (DehumEngine(nominal, bandwidth) if bandwidth_text
              else LockedDehumEngine(nominal, share))
    return Loaded(engine,
                  notes={"nominal": nominal, "bandwidth_hz": bandwidth, "share": share})
