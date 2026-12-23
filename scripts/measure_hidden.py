"""Score ``fillgaps:hidden`` and ``declip:hidden`` on damage a codec has blurred.

    uv run python scripts/measure_hidden.py WORK_DIR --out results/NAME.json [--real DIR]

WORK_DIR as in measure_synthetic.py. ``--real`` also counts how often each
fires on the first 15 minutes of every WAV in DIR, which hold no known damage:
gaps over the whole piece, clipping over the whole piece and in every ten
seconds of it. Only counts are stored, never audio.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import measure_synthetic as bench  # caps the threads, so before numpy
import numpy as np
import soundfile as sf

from earshot.engines.declip import SparseDeclipEngine, hidden_clipped
from earshot.engines.fillgaps import FillGapsEngine, hidden_gaps


def _gaps(ms, per_minute, fill=None):
    return lambda x, r: bench.drops(x, r, ms, per_minute, fill)


def _clip(db):
    return lambda x, r: (bench.coded(0.5 * bench.hard(x, db), r), None)


CASES = {
    "gap 20 ms, mp3": bench.mp3(_gaps(20, 60)),
    "gap 60 ms, mp3": bench.mp3(_gaps(60, 40)),
    "gap 20 ms, noise -45 dB": _gaps(20, 60, -45),
    "gap 60 ms, noise -45 dB": _gaps(60, 40, -45),
    "gap 60 ms, noise -30 dB": _gaps(60, 40, -30),
    "gap 60 ms, noise -20 dB": _gaps(60, 40, -20),
    "replays, mp3": bench.mp3(bench.repeats),
    "clip 3 dB, mp3": _clip(3),
    "clip 6 dB, mp3": _clip(6),
    "clip 14 dB, mp3": _clip(14),
    "clean": lambda x, r: (x, None),
}


def score(job):
    case, path = job
    x, rate = sf.read(path, dtype="float32")
    x = x[: 8 * rate]
    y, where = CASES[case](x, rate)
    engine = SparseDeclipEngine(hidden=True) if "clip" in case else FillGapsEngine(hidden=True)
    out = engine.process(y, rate)
    row = {"case": case, "excerpt": path.parent.name, "engine": engine.name,
           "pesq_before": bench._pesq(x, y, rate), "pesq_after": bench._pesq(x, out, rate),
           "changed": bool(np.any(out != y))}
    if where:
        found = hidden_gaps(y, rate)
        row["gaps"] = len(where)
        row["found"] = sum(
            any(min(b, q) - max(a, p) > 0.5 * (b - a) for p, q in found) for a, b in where)
    if case == "clean":
        row["clipping_found"] = bool(any(m.any() for m in hidden_clipped(y, rate)[:2]))
    return row


def fires(path):
    info = sf.info(path)
    x, rate = sf.read(path, dtype="float32", frames=900 * info.samplerate)
    size = 10 * rate
    pieces = [x[i : i + size] for i in range(0, len(x) - size + 1, size)]

    def clipping(y):
        return bool(any(m.any() for m in hidden_clipped(y, rate)[:2]))

    return {"minutes": round(len(x) / rate / 60, 1), "gaps": len(hidden_gaps(x, rate)),
            "clipped_whole": clipping(x), "clipped_pieces": sum(map(clipping, pieces)),
            "pieces": len(pieces)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--real", type=Path)
    args = parser.parse_args()
    files = sorted((args.work / "ears").glob("*/*/*.wav"))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(score, [(c, f) for c in CASES for f in files]))
        real = list(pool.map(fires, sorted(args.real.glob("*.wav")))) if args.real else []
    for case in CASES:
        of = [r for r in rows if r["case"] == case]
        found = f"{sum(r['found'] for r in of)}/{sum(r['gaps'] for r in of)}" if "found" in of[0] else ""
        print(f"{case:26}{np.mean([r['pesq_before'] for r in of]):6.2f}"
              f"{np.mean([r['pesq_after'] for r in of]):6.2f}  changed {sum(r['changed'] for r in of)}/{len(of)}  {found}")
    print(f"real: {sum(r['minutes'] for r in real):.0f} min, gaps {sum(r['gaps'] for r in real)}, "
          f"clipping in {sum(r['clipped_whole'] for r in real)} of {len(real)} files and "
          f"{sum(r['clipped_pieces'] for r in real)} of {sum(r['pieces'] for r in real)} pieces")
    if args.out:
        args.out.write_text(json.dumps({
            "measured": "blurred gaps and clipping on EARS p001-p004, first 8 s of "
                        "emo_neutral_sentences; limits were set on the same speakers, none held "
                        "out; real = private podcast tracks, counts only",
            "rows": rows, "real": real}, indent=1) + "\n")
