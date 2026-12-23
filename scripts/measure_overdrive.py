"""Score ``desaturate`` on analog overdrive, and count how often it fires.

    uv run python scripts/measure_overdrive.py WORK_DIR --out results/NAME.json [--real DIR]

WORK_DIR as in measure_synthetic.py. ``--real`` runs the detector alone on the
first 15 minutes of every WAV in DIR, whole and in one-minute pieces. Only the
counts and the curves found are stored, never audio.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import measure_synthetic as bench  # caps the threads, so before numpy
import numpy as np
import soundfile as sf

from earshot import speaker
from earshot.engines.desaturate import DesaturateEngine, find_curve


def _coded(make):
    return lambda x, r: bench.coded(0.5 * make(x), r)


def _noisy(make, db):
    def damaged(x, r):
        y = make(x)
        noise = np.random.default_rng(0).standard_normal(len(y))
        return y + noise * np.std(y) * 10 ** (db / 20)
    return damaged


CASES = {
    "clean": lambda x, r: x,
    "tanh 3 dB": lambda x, r: bench.soft(x, 3),
    "tanh 6 dB": lambda x, r: bench.soft(x, 6),
    "tanh 14 dB": lambda x, r: bench.soft(x, 14),
    "arctan 8 dB": lambda x, r: bench.analog(np.arctan)(x, 8),
    "tube 12 dB": lambda x, r: bench.tube(x, 12),
    "tanh 14 dB, noise -40 dB": _noisy(lambda x: bench.soft(x, 14), -40),
    "tanh 6 dB, mp3": _coded(lambda x: bench.soft(x, 6)),
    "tanh 14 dB, mp3": _coded(lambda x: bench.soft(x, 14)),
    "tube 12 dB, mp3": _coded(lambda x: bench.tube(x, 12)),
    "clean, noise -10 dB": _noisy(lambda x: x, -10),
    "hard clip 6 dB": lambda x, r: bench.hard(x, 6),
}

HELD_OUT = ("clean", "tanh 6 dB", "tanh 14 dB", "tanh 14 dB, mp3")


def score(job):
    import torch

    torch.set_num_threads(1)
    case, path = job
    x, rate = sf.read(path, dtype="float32")
    x = x[: 8 * rate]
    y = np.asarray(CASES[case](x, rate), dtype=np.float64)
    y = (y / np.max(np.abs(y)) * 0.5).astype(np.float32)
    out = DesaturateEngine().process(y, rate)
    whose = speaker.embed(x, rate)
    return {"case": case, "excerpt": path.parent.name, "changed": bool(np.any(out != y)),
            "pesq_before": bench._pesq(x, y, rate), "pesq_after": bench._pesq(x, out, rate),
            "voice_before": float(whose @ speaker.embed(y, rate)),
            "voice_after": float(whose @ speaker.embed(out, rate))}


def fires(path):
    info = sf.info(path)
    x, rate = sf.read(path, dtype="float64", frames=900 * info.samplerate)
    x = x if x.ndim == 1 else x[:, 0]
    pieces = [x] + [x[i : i + 60 * rate] for i in range(0, len(x) - 60 * rate + 1, 60 * rate)]
    curves = [find_curve(p / np.max(np.abs(p)), rate) if np.any(p) else None for p in pieces]
    found = [None if c is None else np.exp(c).round(3).tolist() for c in curves]
    # Voices no limit was set on: overdrive added to the loudest eight seconds.
    size = 8 * rate
    start = max(range(0, len(x) - size, size), key=lambda i: np.mean(x[i : i + size] ** 2))
    clean = x[start : start + size].astype(np.float32)
    added = {}
    for case in HELD_OUT:
        y = np.asarray(CASES[case](clean, rate), dtype=np.float64)
        y = (y / np.max(np.abs(y)) * 0.5).astype(np.float32)
        out = DesaturateEngine().process(y, rate)
        added[case] = [bench._pesq(clean, y, rate), bench._pesq(clean, out, rate)]
    return {"minutes": round(len(x) / rate / 60, 1), "whole": found[0], "pieces": found[1:],
            "added": added}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--real", type=Path)
    args = parser.parse_args()
    files = sorted((args.work / "ears").glob("*/*/*.wav"))
    with ProcessPoolExecutor(7) as pool:
        scored = pool.map(score, [(c, f) for c in CASES for f in files])
        real = pool.map(fires, sorted(args.real.glob("*.wav"))) if args.real else []
        rows, real = list(scored), list(real)
    for case in CASES:
        of = [r for r in rows if r["case"] == case]
        mean = [np.mean([r[k] for r in of]) for k in
                ("pesq_before", "pesq_after", "voice_before", "voice_after")]
        print(f"{case:26}pesq {mean[0]:.2f} -> {mean[1]:.2f}  voice {mean[2]:.3f} -> "
              f"{mean[3]:.3f}  changed {sum(r['changed'] for r in of)}/{len(of)}")
    for i, r in enumerate(real):
        hit = [c for c in r["pieces"] if c]
        print(f"real {i:2} whole {r['whole']}  pieces {len(hit)}/{len(r['pieces'])} {hit[:3]} "
              + "  ".join(f"{a:.2f}->{b:.2f}" for a, b in r["added"].values()))
    if real:
        print("held out", {c: np.mean([r["added"][c] for r in real], 0).round(2).tolist()
                           for c in HELD_OUT})
    if args.out:
        args.out.write_text(json.dumps({
            "measured": "desaturate on analog overdrive, EARS p001-p004, first 8 s of "
                        "emo_neutral_sentences; limits were set on the same speakers, none held "
                        "out; real = private podcast tracks, curves found and scores only; of the limits "
                        "only NOT_BENT was set after seeing them",
            "rows": rows, "real": real}, indent=1) + "\n")
