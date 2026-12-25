"""Score denoisers on EARS speech with real recorded noise behind it.

    uv run --extra dpdfnet --extra mossformer2 --extra perceptual --extra speaker \\
        python scripts/measure_denoise.py EARS_DIR --engine dpdfnet --out results/NAME.json

EARS_DIR as in measure_dehum.py, first ten seconds of each file. The noises
are DEMAND's office, kitchen and cafeteria and white hiss, at 5 and 20 dB under
the speech, plus the speech with nothing added and a room (reverberation
followed by ``wpe``, then the engine). An existing OUT is added to, so engines
that need separate installations can share a file.

``speaker`` is the cosine of the speaker embeddings of the clean file and the
output; ``seconds`` is per second of audio on one core with the others busy; ``sig``, ``bak`` and ``ovrl`` are DNSMOS.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

# One process per core already; torch must not start its own threads on top.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "EARSHOT_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
from measure_declip import _pesq

from earshot import audio, degrade, engines, quality, speaker

SECONDS = 10
CASES = {"clean": None, "room-near": None, "room-laptop": None}
for _place in ("OOFFICE", "DKITCHEN", "PCAFETER", "white"):
    for _snr in (20.0, 5.0):
        CASES[f"{_place.lower()}-{_snr:g}db"] = (_place, _snr)


@lru_cache(maxsize=None)
def _engine(spec):
    engine = engines.load(spec).engine
    engine.process(np.random.default_rng(0).standard_normal(48000).astype(np.float32) / 50, 48000)
    return engine


def _damaged(x, rate, case):
    if case == "clean":
        return x
    if case.startswith("room"):
        return engines.load("wpe").engine.process(degrade.by_name(case).apply(x, rate), rate)
    place, snr = CASES[case]
    if place == "white":
        return degrade.noise(x, rate, snr_db=snr)
    return degrade.background(x, rate, environment=place, snr_db=snr)


def measure(job):
    path, case, specs = job
    x, rate = audio.read(path)
    x = x[: SECONDS * rate]
    y = np.asarray(_damaged(x, rate, case), dtype=np.float32)
    voice = speaker.embed(x, rate)
    rows = []
    for spec in specs:
        engine = _engine(spec)
        started = time.perf_counter()
        out = engine.process(y, rate)
        rows.append({"excerpt": f"{path.parent.name}/{path.stem}", "case": case, "engine": spec,
                     "seconds": (time.perf_counter() - started) / SECONDS,
                     "pesq": _pesq(x, out, rate), "speaker": float(voice @ speaker.embed(out, rate)),
                     **quality.dnsmos(out, rate)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ears", type=Path)
    parser.add_argument("--engine", action="append", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    files = sorted(args.ears.glob("*/*/*.wav"))
    if not files:
        sys.exit(f"no SPEAKER/SPEAKER/NAME.wav under {args.ears}")
    old = json.loads(args.out.read_text())["rows"] if args.out and args.out.exists() else []
    rows = [r for r in old if r["engine"] not in args.engine]
    def save():
        if args.out:
            args.out.write_text(json.dumps({
                "measured": "denoisers on EARS speech; see scripts/measure_denoise.py",
                "rows": rows}, indent=1) + "\n")

    jobs = [(f, c, args.engine) for c in CASES for f in files]
    with ProcessPoolExecutor(args.jobs) as pool:
        for done, part in enumerate(pool.map(measure, jobs), 1):
            rows += part
            save()
            print(f"{done}/{len(jobs)}", file=sys.stderr, flush=True)
    keys = ("pesq", "sig", "bak", "ovrl", "speaker", "seconds")
    print(f"{'':16}{'':16}" + "".join(f"{key:>9}" for key in keys))
    for case in CASES:
        for engine in dict.fromkeys(r["engine"] for r in rows):
            of = [r for r in rows if (r["case"], r["engine"]) == (case, engine)]
            print(f"{case:16}{engine:16}" + "".join(
                f"{np.mean([r[key] for r in of]):9.3f}" for key in keys))


if __name__ == "__main__":
    main()
