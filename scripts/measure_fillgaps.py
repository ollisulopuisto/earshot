"""Score fillgaps on speech with lost packets, gap by gap.

    uv run --extra perceptual python scripts/measure_fillgaps.py EARS_DIR --out results/NAME.json

EARS_DIR holds 48 kHz EARS files as SPEAKER/SPEAKER/NAME.wav. From the loudest
five seconds of each, a gap is cut about every third of a second wherever
there is speech, so losses are far denser than on a real call and PESQ says
which repair is better, not how a real call would score.

Reported per excerpt: ``sdr``, the error inside the gaps relative to what was
there, dB, how much lower than leaving zeros; ``lsd``, log-spectral distance
to the original within 10 ms of the gaps, before and after; ``pesq``, wideband,
before and after. No audio is written.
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
from measure_declip import SECONDS, _loudest, _pesq

from earshot import metrics
from earshot.engines.fillgaps import FillGapsEngine

LENGTHS_MS = (5, 10, 20, 40, 60, 80)


def cut(x, rate, length_ms, fade_ms=0.0, seed=1):
    """Zero one gap in every 0.3 s that holds speech; returns audio and gaps."""
    rng = np.random.default_rng(seed)
    n, edge, step = int(length_ms * rate / 1000), int(0.1 * rate), int(0.3 * rate)
    level = np.sqrt(np.mean(x**2))
    y, where = x.copy(), []
    for slot in range(edge, len(x) - n - 2 * edge, step):
        start = slot + int(rng.integers(0, edge))
        if np.sqrt(np.mean(x[start - edge // 4 : start + n + edge // 4] ** 2)) > 0.4 * level:
            fade = int(fade_ms * rate / 1000)
            y[start : start + n] = 0.0
            if fade:
                ramp = np.linspace(1, 0, fade, endpoint=False)
                y[start - fade : start] *= ramp
                y[start + n : start + n + fade] *= ramp[::-1]
            where.append((start - fade, start + n + fade))
    return y, where


def measure(job):
    path, length, fade = job
    x, rate = _loudest(path)
    damaged, where = cut(x, rate, length, fade)
    engine = FillGapsEngine()
    started = time.perf_counter()
    out = engine.process(damaged, rate)
    took = time.perf_counter() - started
    lost = np.zeros(len(x), bool)
    for start, stop in where:
        lost[start:stop] = True

    def distance(y):
        near = int(0.01 * rate)
        return float(np.mean([
            metrics.log_spectral_distance(y[a - near : b + near], x[a - near : b + near], rate,
                                          match_level=False) for a, b in where]))

    def error(y):
        return 10 * np.log10(np.sum((y[lost] - x[lost]) ** 2, dtype=np.float64))
    return {"excerpt": f"{path.parent.name}/{path.stem}", "gap_ms": length, "fade_ms": fade,
            "gaps": len(where), "filled": engine.filled,
            "sdr": float(error(damaged) - error(out)),
            "lsd_before": distance(damaged), "lsd_after": distance(out),
            "pesq_before": _pesq(x, damaged, rate), "pesq_after": _pesq(x, out, rate),
            "changed_elsewhere": int(np.count_nonzero(out[~lost] != damaged[~lost])),
            "seconds": took / SECONDS}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ears", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    files = sorted(args.ears.glob("*/*/*.wav"))
    if not files:
        sys.exit(f"no SPEAKER/SPEAKER/NAME.wav under {args.ears}")
    cases = [(ms, 0.0) for ms in LENGTHS_MS] + [(20, 2.0), (56, 2.0)]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(measure, [(f, *c) for c in cases for f in files]))
        untouched = list(pool.map(_untouched, files))
    print("gap ms  fade  found      sdr   lsd before/after  pesq before/after  elsewhere  s/s")
    for ms, fade in cases:
        of = [r for r in rows if (r["gap_ms"], r["fade_ms"]) == (ms, fade)]

        def mean(key):
            return float(np.mean([np.nan if r[key] is None else r[key] for r in of]))
        print(f"{ms:6} {fade:5} {sum(r['filled'] for r in of):4}/{sum(r['gaps'] for r in of):<4}"
              f"{mean('sdr'):8.2f}{mean('lsd_before'):9.2f} {mean('lsd_after'):7.2f}"
              f"{mean('pesq_before'):11.2f} {mean('pesq_after'):7.2f}"
              f"{sum(r['changed_elsewhere'] for r in of):11}{mean('seconds'):8.2f}")
    print("undamaged files returned bit for bit:", sum(untouched), "of", len(untouched))
    if args.out:
        args.out.write_text(json.dumps({
            "measured": "fillgaps on EARS speech with gaps cut every 0.3 s; "
                        "see scripts/measure_fillgaps.py",
            "tuned_on": ["p001", "p002", "p003"], "held_out": ["p004"],
            "undamaged_bit_exact": f"{sum(untouched)} of {len(untouched)}",
            "rows": rows}, indent=1) + "\n")


def _untouched(path):
    from earshot import audio

    x, rate = audio.read(path)
    return bool(np.array_equal(FillGapsEngine().process(x, rate), x))


if __name__ == "__main__":
    main()
