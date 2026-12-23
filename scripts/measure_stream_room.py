"""Score repairs of stuttering buffers, skipped samples and rooms, and what
an equaliser that knew the original would do for a low bitrate.

    uv run --extra perceptual --extra wpe python scripts/measure_stream_room.py EARS_DIR --out F

EARS_DIR as in measure_dehum.py, the first eight seconds of each file.
``skips`` drops 5 to 40 ms every 0.1 to 0.3 s. Later speech then comes early
for good, so there is no aligned original to score against: it counts the
joints that ``declick`` finds and the places it calls a tick that are none.
``eq-ceiling`` is told the clean spectrum and sets each frequency's average
level right, which no real equaliser could know: a guide to what one is worth.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
from measure_declip import _pesq
from scipy import signal

from earshot import audio, degrade, engines
from earshot.engines.declick import ticks

SECONDS = 8
ROOMS = {"dry": None, "near-0.6s": (0.6, 10.0), "near-0.3s": (0.3, 10.0),
         "laptop-0.6s": (0.6, 0.0), "laptop-0.3s": (0.3, 0.0)}


def _skips(x, rate):
    rng = np.random.default_rng(1)
    parts, joints, at, length = [], [], 0, 0
    while at < len(x) - rate:
        keep = int(rng.uniform(0.1, 0.3) * rate)
        parts.append(x[at : at + keep])
        length += keep
        joints.append(length)
        at += keep + int(rng.uniform(0.005, 0.040) * rate)
    return np.concatenate([*parts, x[at:]]), joints


def _eq_ceiling(x, y, rate):
    shape = {"fs": rate, "nperseg": 1536}
    clean, coded = (signal.stft(z, **shape)[2] for z in (x, y))
    gain = np.sqrt(np.mean(np.abs(clean) ** 2, 1) / (np.mean(np.abs(coded) ** 2, 1) + 1e-14))
    return signal.istft(coded * np.minimum(gain, 10)[:, None], **shape)[1][: len(x)]


def measure(job):
    path, case = job
    x, rate = audio.read(path)
    x = x[: SECONDS * rate]
    row = {"excerpt": f"{path.parent.name}/{path.stem}", "case": case}
    if case == "skips":
        y, joints = _skips(x, rate)
        found = ticks(y.astype(np.float64), rate)
        hit = sum(any(a - 20 < joint < b + 20 for a, b in found) for joint in joints)
        real = sum(any(a - 20 < joint < b + 20 for joint in joints) for a, b in found)
        return {**row, "joints": len(joints), "found": hit, "elsewhere": len(found) - real}
    if case == "stutter":
        y = degrade.stutter(x, rate, seed=3)
        out = {"fillgaps": engines.load("fillgaps").engine.process(y, rate)}
    elif case.startswith("opus"):
        y = degrade.codec(x, rate, int(case[5:]))
        out = {"eq-ceiling": _eq_ceiling(x, y, rate)}
    else:
        rt60, drr = ROOMS[case] or (None, None)
        y = x if rt60 is None else degrade.reverb(x, rate, rt60=rt60, drr_db=drr, seed=5)
        wpe = engines.load("wpe").engine.process(y, rate)
        out = {"wpe": wpe, "wpe+late": engines.load("late").engine.process(wpe, rate)}
    pesq = {name: _pesq(x, np.asarray(z, dtype=np.float32), rate)
            for name, z in {"damaged": y, **out}.items()}
    return {**row, "pesq": pesq}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ears", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    files = sorted(args.ears.glob("*/*/*.wav"))
    if not files:
        sys.exit(f"no SPEAKER/SPEAKER/NAME.wav under {args.ears}")
    cases = ["stutter", "skips", "opus-6", "opus-12", "opus-16", "opus-24", *ROOMS]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(measure, [(f, c) for c in cases for f in files]))
    for case in cases:
        for label, held in (("all", ""), ("held out", "p004")):
            of = [r for r in rows if r["case"] == case and r["excerpt"].startswith(held)]
            said = {k: sum(r[k] for r in of) for k in ("joints", "found", "elsewhere")} \
                if case == "skips" else \
                {k: round(float(np.mean([r["pesq"][k] for r in of])), 2) for k in of[0]["pesq"]}
            print(f"{case:13}{label:9}{said}")
    if args.out:
        args.out.write_text(json.dumps({
            "measured": "wideband PESQ on EARS speech; see scripts/measure_stream_room.py",
            "tuned_on": ["p001", "p002", "p003"], "held_out": ["p004"], "rows": rows},
            indent=1) + "\n")


if __name__ == "__main__":
    main()
