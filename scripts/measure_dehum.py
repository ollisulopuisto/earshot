"""Score hum removal against the hum that was actually added.

    uv run --extra perceptual python scripts/measure_dehum.py EARS_DIR --out results/NAME.json

EARS_DIR holds 48 kHz EARS files as SPEAKER/SPEAKER/NAME.wav; the first ten
seconds of each are used. ``removed`` is how much less of the hum is left, dB,
counting any damage to the voice as hum left. ``pesq`` is wideband, before and
after. ``false`` cases have no mains hum in them: there, an engine must return
its input bit for bit.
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
from measure_declip import _pesq
from scipy.signal import resample_poly

from earshot import audio, degrade, engines

ENGINES = ("dehum:{}@1", "dehum")  # the first version is told the frequency
SECONDS = 10
BUZZ = {"level_db": -36.0, "harmonics": 80, "slope_db": -3.0, "odd_only": True}


def _ride(x, rate):
    """Buzz whose level swings 6 dB either way over 15 seconds."""
    added = degrade.mains(x, rate, **BUZZ) - x
    t = np.arange(len(x)) / rate
    return x + added * (10 ** (6 * np.sin(2 * np.pi * t / 15) / 20)).astype(np.float32)


def _recipe(name):
    return 48000, 50, degrade.by_name(name).apply


CASES = {
    "hum": _recipe("hum"),
    "ground-loop": _recipe("ground-loop"),
    "buzz": _recipe("buzz"),
    "buzz-60hz": (48000, 60, lambda x, r: degrade.mains(x, r, mains_hz=60.0, **BUZZ)),
    "buzz-loud-to-8k": (48000, 50, lambda x, r: degrade.mains(
        x, r, level_db=-26.0, harmonics=160, slope_db=-3.0)),
    "buzz-10-db-quieter": (48000, 50, lambda x, r: degrade.mains(
        x, r, **{**BUZZ, "level_db": -46.0})),
    "buzz-fast-drift": (48000, 50, lambda x, r: degrade.mains(x, r, drift_hz=0.3, seed=2, **BUZZ)),
    "buzz-gain-ride": (48000, 50, _ride),
    "buzz-44k": (44100, 50, lambda x, r: degrade.mains(x, r, **BUZZ)),
    "buzz-16k": (16000, 50, lambda x, r: degrade.mains(x, r, **BUZZ)),
    "false-clean": _recipe("clean"),
    "false-hiss": _recipe("hiss"),
    "false-voip": _recipe("wideband-voip"),
}


def measure(job):
    path, case = job
    rate, mains, damage = CASES[case]
    x, file_rate = audio.read(path)
    x = x[: SECONDS * file_rate]
    if rate != file_rate:
        common = np.gcd(rate, file_rate)
        x = resample_poly(x, rate // common, file_rate // common).astype(np.float32)
    damaged = np.asarray(damage(x, rate), dtype=np.float32)
    rows = []
    for spec in ENGINES:
        engine = engines.load(spec.format(mains)).engine
        started = time.perf_counter()
        out = engine.process(damaged, rate)
        row = {"excerpt": f"{path.parent.name}/{path.stem}", "case": case,
               "engine": "first" if "@" in spec else "locked",
               "seconds": (time.perf_counter() - started) / SECONDS}
        if case.startswith("false"):
            row["untouched"] = bool(np.array_equal(out, damaged))
        else:
            clean = x.astype(np.float64)
            row["removed"] = float(10 * np.log10(
                np.sum((damaged - clean) ** 2) / np.sum((out - clean) ** 2)))
            row["pesq_before"], row["pesq_after"] = (_pesq(x, y, rate) for y in (damaged, out))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ears", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    files = sorted(args.ears.glob("*/*/*.wav"))
    if not files:
        sys.exit(f"no SPEAKER/SPEAKER/NAME.wav under {args.ears}")
    with ProcessPoolExecutor() as pool:
        jobs = [(f, c) for c in CASES for f in files]
        rows = [r for rs in pool.map(measure, jobs, chunksize=2) for r in rs]
    for case in CASES:
        for engine in ("first", "locked"):
            of = [r for r in rows if (r["case"], r["engine"]) == (case, engine)]
            speed = np.mean([r["seconds"] for r in of])
            if case.startswith("false"):
                said = f"untouched {sum(r['untouched'] for r in of)} of {len(of)}"
            else:
                removed = [r["removed"] for r in of]
                said = f"removed {np.mean(removed):5.1f} dB, worst {min(removed):5.1f}"
                if of[0]["pesq_after"] is not None:
                    said += (f"   pesq {np.mean([r['pesq_before'] for r in of]):.2f} -> "
                             f"{np.mean([r['pesq_after'] for r in of]):.2f}")
            print(f"{case:20}{engine:8}{said:58}{speed:.2f} s/s")
    if args.out:
        args.out.write_text(json.dumps({
            "measured": "dehum:50@1 (first) and dehum (locked) on EARS speech with added "
                        "mains hum; see scripts/measure_dehum.py",
            "tuned_on": ["p001", "p002", "p003"], "held_out": ["p004"], "rows": rows},
            indent=1) + "\n")


if __name__ == "__main__":
    main()
