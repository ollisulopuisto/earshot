"""Score the declippers on overloaded speech, sample by sample.

    uv run --extra perceptual python scripts/measure_declip.py EARS_DIR --out results/NAME.json

EARS_DIR holds 48 kHz EARS files as SPEAKER/SPEAKER/NAME.wav. From each file
the loudest five seconds are damaged and repaired. Reported per excerpt:

* ``sdr``: error at the clipped samples only, dB, how much lower than before
  the repair. Everything else is returned exactly, so this is where a
  declipper is right or wrong.
* ``lsd``: log-spectral distance to the original, dB, how much lower.
* ``pesq``: wideband PESQ, how much higher. Needs the perceptual extra.
* ``seconds``: processing time per second of audio, one thread.

The reference is the undamaged signal at the level the damage left the
unclipped samples at. No audio is written.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # before numpy: one process per core instead

import numpy as np
from scipy.signal import resample_poly

from earshot import audio, degrade, engines, metrics

ENGINES = ("declip:cubic", "declip")
SECONDS = 5


def asymmetric(x, rate):
    """12 dB over on the positive side, 9 dB on the negative."""
    peak = np.abs(x).max()
    return np.clip(x * 10 ** (12 / 20), -peak * 10 ** (3 / 20), peak)


# Name: (sample rate, what the microphone heard, what the converter did).
CASES = {
    "clean": (48000, None, None),
    **{f"overload-{db}": (48000, None, lambda x, r, db=db: degrade.overload(x, r, db))
       for db in (3, 6, 12, 18)},
    "asymmetric": (48000, None, asymmetric),
    "hiss-then-overload-12": (48000, lambda x, r: degrade.noise(x, r, snr_db=20.0),
                              degrade.overload),
    "room-then-overload-12": (48000, lambda x, r: degrade.reverb(x, r, rt60=0.6, drr_db=0.0),
                              degrade.overload),
    "overload-12-at-44k": (44100, None, degrade.overload),
    "overload-12-at-16k": (16000, None, degrade.overload),
}


def _loudest(path):
    x, rate = audio.read(path)
    power = np.convolve(x[::480].astype(np.float64) ** 2, np.ones(SECONDS * rate // 480), "valid")
    start = int(power.argmax()) * 480
    return x[start : start + SECONDS * rate], rate


def _pesq(reference, x, rate):
    try:
        from pesq import pesq
    except ImportError:
        return None
    up, down = {48000: (1, 3), 44100: (160, 441), 16000: (1, 1)}[rate]
    return float(pesq(16000, resample_poly(reference, up, down), resample_poly(x, up, down), "wb"))


def measure(job):
    path, case = job
    rate, before, clip = CASES[case]
    x, file_rate = _loudest(path)
    if rate != file_rate:
        common = np.gcd(rate, file_rate)
        x = resample_poly(x, rate // common, file_rate // common).astype(np.float32)
    heard = np.asarray(before(x, rate) if before else x, dtype=np.float32)
    damaged = np.asarray(clip(heard, rate) if clip else heard, dtype=np.float32)
    rows = []
    hit = np.zeros(len(damaged), bool)
    if clip:
        hit = (damaged >= 0.999 * damaged.max()) | (damaged <= 0.999 * damaged.min())
    level = np.dot(heard[~hit], damaged[~hit]) / np.dot(heard[~hit], heard[~hit])
    reference = heard * level
    for spec in ENGINES:
        engine = engines.load(spec).engine
        started = time.perf_counter()
        out = engine.process(damaged, rate)
        row = {"excerpt": f"{path.parent.name}/{path.stem}", "case": case, "engine": engine.name,
               "seconds": (time.perf_counter() - started) / SECONDS,
               "clipped_percent": 100 * float(hit.mean()),
               "changed_elsewhere": int(np.count_nonzero(out[~hit] != damaged[~hit]))}
        if clip:
            def error(y):
                return 10 * np.log10(np.sum((y[hit] - reference[hit]) ** 2, dtype=np.float64))

            def distance(y):
                return metrics.log_spectral_distance(y, reference, rate)
            row["sdr"] = float(error(damaged) - error(out))
            row["lsd"] = float(distance(damaged) - distance(out))
            row["highest_over_true"] = float(np.abs(out).max() / np.abs(reference).max())
            scored = _pesq(reference, out, rate)
            row["pesq"] = None if scored is None else scored - _pesq(reference, damaged, rate)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ears", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    files = sorted(args.ears.glob("*/*/*.wav"))
    if not files:
        sys.exit(f"no SPEAKER/SPEAKER/NAME.wav under {args.ears}")
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for rs in pool.map(measure, [(f, c) for c in CASES for f in files]) for r in rs]
    print(f"{'case':24}{'engine':16}{'sdr':>8}{'lsd':>8}{'pesq':>8}{'s/s':>8}{'elsewhere':>11}")
    for case in CASES:
        for name in dict.fromkeys(r["engine"] for r in rows):
            of = [r for r in rows if r["case"] == case and r["engine"] == name]

            def mean(key):
                got = [r[key] for r in of if r.get(key) is not None]
                return float(np.mean(got)) if got else float("nan")
            print(f"{case:24}{name:16}{mean('sdr'):8.2f}{mean('lsd'):8.2f}{mean('pesq'):8.2f}"
                  f"{mean('seconds'):8.2f}{sum(r['changed_elsewhere'] for r in of):11d}")
    if args.out:
        args.out.write_text(json.dumps({
            "measured": "declip:cubic and declip on overloaded EARS speech; "
                        "improvements over the damaged input, see scripts/measure_declip.py",
            "tuned_on": ["p001", "p002", "p003"], "held_out": ["p004"],
            "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
