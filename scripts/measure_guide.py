"""Score Sidon as a guide for removing a room, instead of as the voice.

    uv run python scripts/measure_guide.py WORK_DIR

Sidon only says how much of each moment and band to keep; the sound heard is
the recording's own. WORK_DIR as in measure_synthetic.py.
"""

import measure_synthetic as b
import numpy as np
import json
import time
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scipy.ndimage import uniform_filter
from scipy.signal import stft, istft


def guided(y, s, r, floor_db):
    k = dict(fs=r, nperseg=2048, noverlap=1536)
    Y = stft(y, **k)[2]
    S = stft(s, **k)[2]
    P = uniform_filter(np.abs(Y) ** 2, (5, 3)) + 1e-12
    Q = uniform_filter(np.abs(S) ** 2, (5, 3)) + 1e-12
    g = np.sqrt(Q / P)
    # Sidon's own tone and level must not carry over: per band, the loud frames count as "keep all"
    loud = P >= np.percentile(P, 85, axis=1, keepdims=True)
    t = np.exp((np.log(g) * loud).sum(1) / loud.sum(1))
    g /= uniform_filter(t, 9)[:, None]
    z = istft(Y * np.clip(g, 10 ** (floor_db / 20), 1), **k)[1]
    return np.pad(z, (0, max(0, len(y) - len(z))))[: len(y)].astype(np.float32)


C = {"clean": lambda x, r: (x.copy(), None), **b.RO}


def job(a):
    c, f = a
    import torch

    torch.set_num_threads(1)
    x, r = b.audio.read(Path(f))
    x = x[: 8 * r]
    y = C[c](x, r)[0]
    m = {}
    w = b.run("wpe", y, r, m)
    l = b.run("chain:wpe+late", y, r, m)
    s = b.run("chain:wpe+sidon", y, r, m)
    v = b.speaker.embed(x, r)
    T = {"passthrough": y, "wpe+late+dpdfnet": b.run(b.G, y, r, m), "wpe+sidon": s}
    for d in (-10, -20, -30):
        T[f"guide wpe {d}"] = guided(w, s, r, d)
    T["guide wpe+late -20"] = guided(l, s, r, -20)
    T["ceiling: clean as guide -20"] = guided(w, x, r, -20)
    return [
        dict(
            case=c,
            excerpt=Path(f).parent.name,
            engine=e,
            pesq=b._pesq(x, z, r),
            voice=float(v @ b.speaker.embed(z, r)),
            ovrl=b.quality.dnsmos(z, r)["ovrl"],
        )
        for e, z in T.items()
    ]


if __name__ == "__main__":
    F = sorted(map(str, (b.B / "ears").glob("*/*/*.wav")))
    stop = threading.Event()
    threading.Thread(target=b.guard, args=(stop,), daemon=True).start()
    t = time.time()
    with ProcessPoolExecutor(2) as p:
        rows = [q for o in p.map(job, [(c, f) for c in C for f in F]) for q in o]
    stop.set()
    (b.B / "guide.json").write_text(json.dumps(rows))
    print((b.B / "memory.txt").read_text(), f"{time.time() - t:.0f}s")
    for k in ("pesq", "voice", "ovrl"):
        print("\n" + k.ljust(30), " ".join(c.rjust(9) for c in C))
        for e in dict.fromkeys(q["engine"] for q in rows):
            print(
                "  " + e.ljust(28),
                " ".join(
                    "%9.2f" % np.mean([q[k] for q in rows if q["engine"] == e and q["case"] == c])
                    for c in C
                ),
            )
