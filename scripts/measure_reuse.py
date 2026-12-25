"""Score RE-USE on the damage the other engines were scored on.

    uv run python scripts/measure_reuse.py WORK_DIR --out results/NAME.json

WORK_DIR as in measure_synthetic.py, whose cases and clips these are, so the rows
compare with results/2026-12-23-synthetic-damage-ears.json. Real noise and clean
speech are added, with two denoisers run beside it. One clip at a time: RE-USE
takes the GPU and over 4 GB. A rerun carries on from OUT. The stored
``reuse:laughter`` rows are from before the engine turned the bass back.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import measure_synthetic as bench  # caps the threads, so before numpy
import numpy as np

from earshot import audio, degrade, engines, quality, speaker


def _noise(place, snr):
    if place == "white":
        return lambda x, r: (degrade.noise(x, r, snr_db=snr), None)
    return lambda x, r: (degrade.background(x, r, environment=place, snr_db=snr), None)


ADDED = {"clean": lambda x, r: (x, None),
         "office 5 dB": _noise("OOFFICE", 5.0),
         "cafeteria 5 dB": _noise("PCAFETER", 5.0),
         "white 5 dB": _noise("white", 5.0)}
SETS = {"added": ADDED, "glitch": bench.GL, "stack": bench.RO, "distortion": bench.DI}


def score(row, x, out, rate):
    return {**row, "pesq": bench._pesq(x, out, rate),
            "voice": float(speaker.embed(x, rate) @ speaker.embed(out, rate)),
            "ovrl": quality.dnsmos(out, rate)["ovrl"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", action="append")
    args = parser.parse_args()
    rows = json.loads(args.out.read_text())["rows"] if args.out.exists() else []
    done = {(r["set"], r["case"], r["excerpt"], r["engine"]) for r in rows}
    loaded = {}

    def keep(futures):
        rows.extend(f.result() for f in futures)
        args.out.write_text(json.dumps({
            "measured": "RE-USE through audio.cpp on EARS p001-p004, first 8 s of "
                        "emo_neutral_sentences; seconds are per second of audio",
            "rows": rows}, indent=1) + "\n")

    # Every case for one speaker before the next, so that a run cut short is still a run.
    with ProcessPoolExecutor(3) as pool:
        for path in sorted((args.work / "ears").glob("*/*/*.wav")):
            x, rate = audio.read(path)
            x = x[: 8 * rate]
            waiting = []
            for kind, cases in SETS.items():
                beside = ("passthrough", "dpdfnet", "mossformer2") if kind == "added" else ()
                for case in cases:
                    want = [s for s in dict.fromkeys((*beside, *(args.engine or ("reuse", "reuse:laughter"))))
                            if (kind, case, path.parent.name, s) not in done]
                    if not want:
                        continue
                    y = np.asarray(cases[case](x, rate)[0], dtype=np.float32)
                    for spec in want:
                        if spec not in loaded:
                            loaded[spec] = engines.load(spec).engine
                        started = time.perf_counter()
                        out = loaded[spec].process(y, rate)
                        row = {"set": kind, "case": case, "excerpt": path.parent.name,
                               "engine": spec,
                               "seconds": (time.perf_counter() - started) / (len(x) / rate)}
                        waiting.append(pool.submit(score, row, x, out, rate))
                    print(time.strftime("%H:%M:%S"), path.parent.name, case, flush=True)
            keep(waiting)


if __name__ == "__main__":
    main()
