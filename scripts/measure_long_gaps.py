"""Score ``fillgaps:long`` on lost packets of 60 to 250 ms.

    uv run python scripts/measure_long_gaps.py WORK_DIR --out results/NAME.json
        [--real DIR] [--model unipase]

WORK_DIR as in measure_synthetic.py. ``--model`` also cuts that engine's speech
into the holes alone, lined up with the voice on both sides, which is the fair
comparison: a model scored on its whole output loses for changing everything
else. ``--real`` adds losses to the loudest eight seconds of every WAV in DIR,
and counts what the engine finds to fill in the first 15 minutes as they are.
Only numbers are stored, never audio.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import measure_synthetic as bench  # caps the threads, so before numpy
import numpy as np
import soundfile as sf

from earshot import metrics, speaker
from earshot.engines.fillgaps import LONG_GAP_S, FillGapsEngine, gaps

CASES = {60: 40, 120: 20, 250: 12}  # milliseconds lost: how many a minute


def _lag(ref, other, at, n, reach):
    piece = ref[at : at + n]

    def fit(d):
        there = other[at + d : at + d + n]
        return piece @ there / (np.linalg.norm(there) + 1e-9)

    return max(range(-reach, reach + 1), key=fit)


def splice(y, holes, made, rate):
    """``y`` with the holes, and only those, taken from ``made``."""
    out = y.astype(np.float64)
    made = np.asarray(made, dtype=np.float64)
    n, reach, fade = int(0.02 * rate), int(0.006 * rate), int(0.005 * rate)
    for a, b in holes:
        lags = _lag(out, made, a - n, n, reach), _lag(out, made, b, n, reach)
        i = np.arange(a - fade, b + fade)
        filled = np.interp(i + np.interp(i, [a, b], lags), np.arange(len(made)), made)
        level = [np.std(out[p : p + n]) / (np.std(made[p + d : p + d + n]) + 1e-9)
                 for p, d in ((a - n, lags[0]), (b, lags[1]))]
        filled *= np.interp(i, [a, b], np.clip(level, 0.25, 4))
        blend = np.clip(np.minimum(i - (a - fade), (b + fade - 1) - i) / fade, 0, 1)
        out[i] = out[i] * (1 - blend) + filled * blend
    return out.astype(np.float32)


def _scores(x, z, holes, rate, whose):
    n = int(0.01 * rate)
    return {"pesq": bench._pesq(x, z, rate), "voice": float(whose @ speaker.embed(z, rate)),
            "hole_lsd": float(np.mean([metrics.log_spectral_distance(
                z[a - n : b + n], x[a - n : b + n], rate, match_level=False)
                for a, b in holes]))}


def _compare(x, rate, name, model):
    import torch

    torch.set_num_threads(1)
    whose = speaker.embed(x, rate)
    rows = []
    for ms, per_minute in CASES.items():
        y, holes = bench.drops(x, rate, ms, per_minute)
        takes = {"passthrough": y, "fillgaps": FillGapsEngine().process(y, rate),
                 "fillgaps:long": FillGapsEngine(long=True).process(y, rate)}
        if model:
            takes = {f"{model}, holes only": splice(
                y, holes, bench.engine(model).process(y, rate), rate)}
        rows += [{"ms": ms, "excerpt": name, "engine": k, **_scores(x, z, holes, rate, whose)}
                 for k, z in takes.items()]
    return rows


def ears(path, model=None):
    x, rate = sf.read(path, dtype="float32")
    return _compare(x[: 8 * rate], rate, path.parent.name, model)


def real(job):
    number, path = job
    x, rate = sf.read(path, dtype="float32", frames=900 * sf.info(path).samplerate)
    x = x if x.ndim == 1 else x[:, 0]
    found = [(b - a) / rate for a, b in gaps(x, rate, LONG_GAP_S)]
    size = 8 * rate
    start = max(range(0, len(x) - size, size), key=lambda i: np.mean(x[i : i + size] ** 2))
    return {"minutes": round(len(x) / rate / 60, 1), "found": len(found),
            "found_over_80_ms": sum(s > 0.08 for s in found),
            "rows": _compare(x[start : start + size], rate, f"real {number}", None)}


def show(title, rows):
    print(title)
    for ms in CASES:
        for engine in dict.fromkeys(r["engine"] for r in rows):
            of = [r for r in rows if r["ms"] == ms and r["engine"] == engine]
            print(f"  {ms:4} ms  {engine:22}" + "  ".join(
                f"{k} {np.mean([r[k] for r in of]):.2f}" for k in ("pesq", "hole_lsd", "voice")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--real", type=Path)
    parser.add_argument("--model")
    args = parser.parse_args()
    files = sorted((args.work / "ears").glob("*/*/*.wav"))
    tracks = []
    with ProcessPoolExecutor(5) as pool:
        first = pool.map(ears, files)
        if args.real:
            tracks = list(pool.map(real, enumerate(sorted(args.real.glob("*.wav")))))
        rows = [r for part in first for r in part]
    if args.model:  # two at most: each holds a whole model
        with ProcessPoolExecutor(2) as pool:
            rows += [r for part in pool.map(partial(ears, model=args.model), files) for r in part]
    show("EARS", rows)
    if tracks:
        show("added to real tracks", [r for t in tracks for r in t["rows"]])
        print(f"real, as they are: {sum(t['minutes'] for t in tracks):.0f} min, "
              f"{sum(t['found'] for t in tracks)} gaps, "
              f"{sum(t['found_over_80_ms'] for t in tracks)} over 80 ms")
    if args.out:
        args.out.write_text(json.dumps({
            "measured": "exact-zero losses in speech, EARS p001-p004, first 8 s of "
                        "emo_neutral_sentences; context and order were chosen on them; real = "
                        "private podcast tracks, numbers only, nothing chosen on them",
            "rows": rows, "real": tracks}, indent=1) + "\n")
