"""Score the repairs that need no model as one chain, in two orders.

    uv run python scripts/measure_repair_chain.py WORK_DIR --out results/NAME.json

WORK_DIR as in measure_synthetic.py. Each repair should do nothing until its own
damage is there; this says whether that holds when they follow each other, and
what happens when a file has two kinds of damage.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import measure_synthetic as bench  # caps the threads, so before numpy
import numpy as np
import soundfile as sf

GAPS = "fillgaps:long+fillgaps:hidden"
CHAINS = {
    "untreated": "passthrough",
    "desaturate first": f"chain:desaturate+declip:hidden+{GAPS}",
    "desaturate last": f"chain:declip:hidden+{GAPS}+desaturate",
}


def _bent(shape, db):
    def damage(x, rate):
        y = np.asarray(shape(x, db), dtype=np.float64)
        return (0.5 * y / np.max(np.abs(y))).astype(np.float32)
    return damage


def _lost(ms, per_minute, first=lambda x, rate: x):
    return lambda x, rate: bench.drops(first(x, rate), rate, ms, per_minute)[0]


def _mp3(first):
    return lambda x, rate: bench.coded(first(x, rate), rate)


SOFT, HARD = _bent(bench.soft, 14), _bent(bench.hard, 14)
CASES = {
    "clean": lambda x, rate: x,
    "overdrive 14 dB": SOFT,
    "overdrive 6 dB, mp3": _mp3(_bent(bench.soft, 6)),
    "clip 14 dB": HARD,
    "clip 14 dB, mp3": _mp3(HARD),
    "clip 6 dB, mp3": _mp3(_bent(bench.hard, 6)),
    "gaps 60 ms": _lost(60, 40),
    "gaps 120 ms": _lost(120, 20),
    "gaps 60 ms, mp3": _mp3(_lost(60, 40)),
    "overdrive 14 dB and gaps": _lost(60, 40, SOFT),
    "clip 14 dB and gaps": _lost(60, 40, HARD),
}


def score(job):
    case, path = job
    x, rate = sf.read(path, dtype="float32")
    x = x[: 8 * rate]
    y = np.asarray(CASES[case](x, rate), dtype=np.float32)
    out = {name: bench.run(spec, y, rate, {}) for name, spec in CHAINS.items()}
    return {"case": case, "excerpt": path.parent.name,
            "changed": bool(np.any(out["desaturate first"] != y)),
            "pesq": {name: bench._pesq(x, z, rate) for name, z in out.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    files = sorted((args.work / "ears").glob("*/*/*.wav"))
    with ProcessPoolExecutor(7) as pool:
        rows = list(pool.map(score, [(c, f) for c in CASES for f in files]))
    for case in CASES:
        of = [r for r in rows if r["case"] == case]
        print(f"{case:26}" + "  ".join(
            f"{name} {np.mean([r['pesq'][name] for r in of]):.2f}" for name in CHAINS)
            + f"  changed {sum(r['changed'] for r in of)}/{len(of)}")
    if args.out:
        args.out.write_text(json.dumps({
            "measured": "wideband PESQ, EARS p001-p004, first 8 s of emo_neutral_sentences, the "
                        "speakers every limit was set on", "chains": CHAINS, "rows": rows},
            indent=1) + "\n")
