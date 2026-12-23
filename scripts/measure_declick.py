"""Score tick removal, and what it costs a recording without added ticks.

    uv run --extra perceptual python scripts/measure_declick.py EARS_DIR --out results/NAME.json

EARS_DIR as in measure_dehum.py, first ten seconds of each file. ``error`` is
the difference from the clean file relative to it, dB, before and after.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
from measure_declip import _pesq

from earshot import audio, degrade, engines

SECONDS = 10
CASES = {"clean": None, "ticks": {}, "ticks-15-db-quieter": {"level_db": -15.0},
         "ticks-2-ms": {"longest_ms": 2.0}, "ticks-20-a-second": {"per_minute": 1200.0}}


def measure(job):
    path, case = job
    x, rate = audio.read(path)
    x = x[: SECONDS * rate]
    damaged = x if CASES[case] is None else degrade.tick(x, rate, seed=1, **CASES[case])
    engine = engines.load("declick").engine
    started = time.perf_counter()
    out = engine.process(damaged, rate)
    seconds = (time.perf_counter() - started) / SECONDS
    clean = x.astype(np.float64)
    before, after = (float(10 * np.log10(np.sum((y - clean) ** 2) / np.sum(clean**2) + 1e-12))
                     for y in (damaged, out))
    return {"excerpt": f"{path.parent.name}/{path.stem}", "case": case,
            "error_before": before, "error_after": after,
            "pesq_before": _pesq(x, damaged, rate), "pesq_after": _pesq(x, out, rate),
            "repaired": engine.repaired, "seconds": seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ears", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    files = sorted(args.ears.glob("*/*/*.wav"))
    if not files:
        sys.exit(f"no SPEAKER/SPEAKER/NAME.wav under {args.ears}")
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(measure, [(f, c) for c in CASES for f in files]))
    for label, held in (("all", ""), ("held out", "p004")):
        for case in CASES:
            of = [r for r in rows if r["case"] == case and r["excerpt"].startswith(held)]
            mean = {k: np.mean([r[k] for r in of]) for k in of[0]
                    if k not in ("excerpt", "case") and of[0][k] is not None}
            print(f"{label:9}{case:20}" + "  ".join(f"{k} {v:.2f}" for k, v in mean.items()))
    if args.out:
        args.out.write_text(json.dumps({
            "measured": "declick on EARS speech; see scripts/measure_declick.py",
            "tuned_on": ["p001", "p002", "p003"], "held_out": ["p004"], "rows": rows},
            indent=1) + "\n")


if __name__ == "__main__":
    main()
