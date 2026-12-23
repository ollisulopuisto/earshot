"""Score engines on synthetic dropouts, distortion and rooms.

    uv run python scripts/measure_synthetic.py WORK_DIR

WORK_DIR/ears holds 48 kHz EARS files as SPEAKER/SPEAKER/NAME.wav; the first
eight seconds of each are damaged and scored against the original. Rows are
saved after every clip in WORK_DIR/rows.json, and a rerun carries on from it.

Two workers and a memory guard: twelve workers with a generative model each
took a 32 GB Mac down on 2026-12-23. The run stops itself above LIMIT_GB or
below MIN_FREE per cent free. UniPASE and Sidon run in separate pools so that
no worker holds both. Needs ffmpeg, dxRevive (scored only, never trained on)
and the extras vst3, dpdfnet, perceptual, speaker, wpe, sidon and unipase.
"""

import os
import sys

for k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "EARSHOT_NUM_THREADS",
):
    os.environ[k] = "1"
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import numpy as np

B = Path(os.environ.setdefault("EARSHOT_BENCH", sys.argv[1] if len(sys.argv) > 1 else "out/bench"))
import onnxruntime as ort

_plain = ort.InferenceSession


def _single(p, o=None, **k):
    if o is None:
        o = ort.SessionOptions()
        o.intra_op_num_threads = o.inter_op_num_threads = 1
    return _plain(p, o, **k)


ort.InferenceSession = _single
from scipy.signal import resample_poly
from measure_declip import _pesq
from earshot import audio, degrade, engines, metrics, quality, speaker

V = "vst3:/Library/Audio/Plug-Ins/VST3/Accentize-dxRevive.vst3?mix="
LIMIT_GB, MIN_FREE = 12, 25


@lru_cache(None)
def engine(s):
    return engines.load(s).engine


def run(spec, y, r, memo):
    steps = spec[6:].split("+") if spec.startswith("chain:") else [spec]
    key = ""
    for s in steps:
        key += "+" + s
        if key not in memo:
            memo[key] = engine(s).process(y, r)
        y = memo[key]
    return y


# --- glitches
def drops(x, r, ms, pm, fill=None):
    g = np.random.default_rng(0)
    n = int(ms * r / 1000)
    y = x.copy()
    w = []
    lev = np.sqrt(np.mean(x**2))
    want = max(1, round(pm * len(x) / r / 60))
    for _ in range(3000):
        if len(w) >= want:
            break
        a = int(g.integers(r // 5, len(x) - n - r // 5))
        if (
            any(abs(a - b) < n + r // 5 for b, _ in w)
            or np.sqrt(np.mean(x[a : a + n] ** 2)) < 0.5 * lev
        ):
            continue
        y[a : a + n] = 0 if fill is None else g.standard_normal(n) * lev * 10 ** (fill / 20)
        w.append((a, a + n))
    return y.astype(np.float32), w


def coded(x, r):
    f = ["-f", "f32le", "-ar", str(r), "-ac", "1"]
    c = ["ffmpeg", "-v", "error"]
    z = subprocess.run(
        c + f + ["-i", "-", "-b:a", "128k", "-f", "mp3", "-"],
        input=x.astype(np.float32).tobytes(),
        capture_output=True,
        check=True,
    ).stdout
    return degrade._align(
        np.frombuffer(
            subprocess.run(
                c + ["-i", "-"] + f + ["-"], input=z, capture_output=True, check=True
            ).stdout,
            np.float32,
        ),
        x,
    ).astype(np.float32)


def repeats(x, r):
    y = degrade.stutter(x, r, per_minute=60)
    n = int(0.02 * r)
    k = len(x) // n
    e = ((x - y)[: k * n].reshape(-1, n) ** 2).mean(1) > 1e-3 * np.mean(x**2)
    return y, [(i * n, (i + 1) * n) for i in np.flatnonzero(e) if i]


def mp3(f):
    return lambda x, r: (lambda q: (coded(q[0], r), q[1]))(f(x, r))


g60 = lambda x, r: drops(x, r, 60, 40)
GL = {
    "gap20": lambda x, r: drops(x, r, 20, 60),
    "gap60": g60,
    "gap120": lambda x, r: drops(x, r, 120, 20),
    "gap250": lambda x, r: drops(x, r, 250, 12),
    "gap60+mp3": mp3(g60),
    "gap60+noise": lambda x, r: drops(x, r, 60, 40, -45),
    "repeats": repeats,
    "repeats+mp3": mp3(repeats),
    "opus loss": lambda x, r: (degrade.by_name("voip-call").apply(x, r), None),
}


# --- distortion
def drive(x, db):
    return x.astype(np.float64) / np.percentile(np.abs(x), 99.9) * 10 ** (db / 20)


def analog(f):
    return lambda x, db: resample_poly(f(resample_poly(drive(x, db), 8, 1)), 1, 8)[
        : len(x)
    ]  # bent before sampling, so no aliasing


soft = analog(np.tanh)


def tube(x, db):
    y = analog(lambda v: np.where(v > 0, np.tanh(v), 1.8 * np.tanh(0.5 * v)))(x, db)
    return y - y.mean()


hard = lambda x, db: np.clip(drive(x, db), -1, 1)
D = {
    "A soft 6": lambda x, r: soft(x, 6),
    "A soft 14": lambda x, r: soft(x, 14),
    "A tube 12": lambda x, r: tube(x, 12),
    "D clip 6": lambda x, r: hard(x, 6),
    "D clip 14": lambda x, r: hard(x, 14),
    "D clip14+mp3": lambda x, r: coded(0.5 * hard(x, 14), r),
    "D wrap 3": lambda x, r: (drive(x, 3) + 1) % 2 - 1,
    "D 8 bit": lambda x, r: np.round(drive(x, -1) * 128) / 128,
}


def level(f):
    return lambda x, r: (
        lambda y: ((y * np.sqrt(np.mean(x**2) / np.mean(y**2))).astype(np.float32), None)
    )(f(x, r))


DI = {k: level(f) for k, f in D.items()}
RO = {
    f"{t}s/{int(q)}dB": (
        lambda t, q: (
            lambda x, r: (
                np.asarray(
                    degrade.reverb(x, r, rt60=t, seed=int(t * 10 + q), drr_db=q), np.float32
                ),
                None,
            )
        )
    )(t, q)
    for t in (0.3, 0.6, 1.0)
    for q in (6.0, 0.0)
}
G, H = "chain:wpe+late+dpdfnet", "chain:wpe+late+sidon"
SETS = {
    "glitch": (
        GL,
        ["passthrough", "fillgaps", "unipase", "sidon", "chain:fillgaps+sidon", V + "50"],
    ),
    "distortion": (
        DI,
        ["passthrough", "declip", "unipase", "sidon", "chain:declip+sidon", V + "50", V + "100"],
    ),
    "stack": (
        RO,
        [
            "passthrough",
            "chain:wpe+late",
            "sidon",
            G,
            "chain:wpe+sidon",
            H,
            "chain:wpe+late+tonematch:sidon",
            "blend",
        ],
    ),
}


def phase(S, e):
    if S == "stack":
        return 1
    return 1 if "sidon" in e else 2 if "unipase" in e else 0


def job(a):
    S, c, f, ph = a
    import torch

    torch.set_num_threads(1)
    x, r = audio.read(Path(f))
    x = x[: 8 * r]
    y, w = SETS[S][0][c](x, r)
    v = speaker.embed(x, r)
    memo = {}
    made = {}
    out = []
    for s in [e for e in SETS[S][1] if phase(S, e) == ph]:
        z = (
            (0.5 * made[G] + 0.5 * made[H] * np.std(made[G]) / np.std(made[H])).astype(np.float32)
            if s == "blend"
            else run(s, y, r, memo)
        )
        made[s] = z
        n = int(0.01 * r)
        l = (
            float(
                np.mean(
                    [
                        metrics.log_spectral_distance(
                            z[a - n : b + n], x[a - n : b + n], r, match_level=False
                        )
                        for a, b in w
                    ]
                )
            )
            if w
            else None
        )
        out.append(
            dict(
                phase=ph,
                set=S,
                case=c,
                excerpt=Path(f).parent.name,
                engine=s.split("/")[-1] if s.startswith("vst3") else s,
                pesq=_pesq(x, z, r),
                voice=float(v @ speaker.embed(z, r)),
                ovrl=quality.dnsmos(z, r)["ovrl"],
                lsd=l,
                changed=float(np.sqrt(np.mean((z - y) ** 2) / np.mean(y**2))),
            )
        )
    return a, out


def guard(stop):
    peak = 0
    while not stop.wait(3):
        t = subprocess.run(
            ["ps", "-Ao", "pid,ppid,rss"], capture_output=True, text=True
        ).stdout.split("\n")[1:]
        me = os.getpid()
        gb = (
            sum(int(l.split()[2]) for l in t if l.strip() and me in map(int, l.split()[:2])) / 2**20
        )
        free = int(
            re.search(
                r"percentage: (\d+)",
                subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout,
            )[1]
        )
        peak = max(peak, gb)
        (B / "memory.txt").write_text(f"now {gb:.1f} GB, peak {peak:.1f} GB, free {free} %\n")
        if gb > LIMIT_GB or free < MIN_FREE:
            print(f"STOPPED: {gb:.1f} GB used by this run, {free} % free", flush=True)
            subprocess.run(["pkill", "-9", "-P", str(me)])
            os._exit(3)


if __name__ == "__main__":
    R = B / "rows.json"
    rows = json.loads(R.read_text()) if R.exists() else []
    done = {(x["set"], x["case"], x["excerpt"], x["phase"]) for x in rows}
    F = sorted(map(str, (B / "ears").glob("*/*/*.wav")))
    assert len(F) == 4
    J = [
        (S, c, f, ph)
        for ph in (0, 1, 2)
        for S in SETS
        for c in SETS[S][0]
        for f in F
        if any(phase(S, e) == ph for e in SETS[S][1])
        and (S, c, Path(f).parent.name, ph) not in done
    ]
    if len(sys.argv) > 2:
        J = [j for ph in (0, 1, 2) for j in [j for j in J if j[3] == ph][: int(sys.argv[2])]]
    stop = threading.Event()
    threading.Thread(target=guard, args=(stop,), daemon=True).start()
    t0 = time.time()
    i = 0
    for ph in (0, 1, 2):  # a fresh pool each time gives the last models' memory back
        with ProcessPoolExecutor(2) as p:
            for q in as_completed([p.submit(job, j) for j in J if j[3] == ph]):
                a, o = q.result()
                i += 1
                rows += o
                R.with_suffix(".tmp").write_text(json.dumps(rows))
                R.with_suffix(".tmp").replace(R)
                print(
                    f"{i}/{len(J)} phase {ph} {a[0]} {a[1]} {time.time() - t0:.0f}s | {(B / 'memory.txt').read_text().strip() if (B / 'memory.txt').exists() else ''}",
                    flush=True,
                )
    stop.set()
    print((B / "memory.txt").read_text())
    for S, (C, E) in SETS.items():
        for k in ("pesq", "voice", "ovrl") + (("lsd",) if S == "glitch" else ()):
            print(f"\n{S} {k}".ljust(33), " ".join(c.rjust(12) for c in C))
            for e in E:
                e = e.split("/")[-1] if e.startswith("vst3") else e
                print(
                    "  " + e.ljust(30),
                    " ".join(
                        "%12.2f"
                        % np.mean(
                            [
                                x[k] if x[k] is not None else np.nan
                                for x in rows
                                if (x["set"], x["case"], x["engine"]) == (S, c, e)
                            ]
                            or [np.nan]
                        )
                        for c in C
                    ),
                )
