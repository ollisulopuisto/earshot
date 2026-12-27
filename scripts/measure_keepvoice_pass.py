"""What one keepvoice pass costs, against the code it replaced.

    git show <before>:src/earshot/engines/keepvoice.py > /tmp/keepvoice-before.py
    OPENBLAS_NUM_THREADS=1 EARSHOT_NO_DOWNLOAD=1 PYTHONPATH=src \
        uv run python scripts/measure_keepvoice_pass.py /tmp/keepvoice-before.py

Alternating order, one process, medians of five. The outputs must be identical, which
is the point: the change only stops the same work being done twice. The numbers are the
stage alone, on generated material; a model's own time is far larger and not in them.
See results/2026-12-28-keepvoice-one-pass.json for what it measured.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import statistics
import time
import tracemalloc

import numpy as np
import scipy

from earshot import engines
from earshot.engines import keepvoice as new

RATE = 48000


def load(path: str):
    spec = importlib.util.spec_from_file_location("earshot.engines._keepvoice_before", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tone(seconds: float, hz: float, level: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    wave = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 8))
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.03)
    return (level * fade * wave / np.sqrt(np.mean(wave**2))).astype(np.float32)


def call(seconds: float = 60, replies=(5.0, 12.0, 20.0, 33.0), level: float = 0.05):
    """A minute of speech with short replies, each in quiet of its own."""
    x = np.zeros(int(seconds * RATE), dtype=np.float32)
    for start, hz in ((0.5, 120), (1.6, 140), (seconds - 4, 130), (seconds - 2.8, 110), (25.0, 125)):
        s = int(start * RATE)
        x[s : s + RATE] += tone(1.0, hz, 0.1)
    for at in replies:
        s = int(at * RATE)
        x[s : s + int(0.25 * RATE)] += tone(0.25, 100, level)
    return x


class Model:
    """Returns the speech changed a little, and nothing at all in ``without``."""

    name = "model"

    def __init__(self, *without, gain: float = 0.9):
        self.without, self.gain = without, gain

    def process(self, audio, rate):
        y = np.asarray(audio, dtype=np.float32) * self.gain
        for a, b in self.without:
            y[int(a * rate) : int(b * rate)] = 0
        return y


def run(module, recording, without, original):
    engine = module.KeepVoiceEngine(engines.Loaded(Model(*without)))
    return engine.process(recording, RATE, original)


def sample(call_once, repeat: int = 9):
    times = {"before": [], "after": []}
    out = {}
    for i in range(repeat):
        order = [("before", before), ("after", new)]
        if i % 2:
            order.reverse()
        for label, module in order:
            started = time.perf_counter()
            out[label] = call_once(module)
            times[label].append(round(1000 * (time.perf_counter() - started), 2))
    return {k: {"ms": v, "median_ms": statistics.median(v), "min_ms": min(v)}
            for k, v in times.items()}, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("before", help="the keepvoice.py to compare against")
    args = parser.parse_args()
    before = load(args.before)

    x = call()
    many = call(replies=tuple(3.0 + 2.0 * i for i in range(14)))
    cases = (
        ("60 s, four replies alone", x, [(4.3, 5.3), (11.3, 12.3), (19.3, 20.3), (32.3, 33.3)], x),
        ("60 s, fourteen replies alone", many,
         [(at - 0.2, at + 0.45) for at in (3.0 + 2.0 * i for i in range(14))], many),
        ("60 s, one long gap", x, [(2.8, 6.9)], x),
        ("60 s, no recording given", x, [(4.3, 5.3), (11.3, 12.3)], None),
    )
    rows = []
    for name, recording, without, original in cases:
        times, out = sample(lambda m: run(m, recording, without, original))
        same = np.array_equal(out["before"], out["after"])
        assert same, name
        rows.append(dict(case=name, identical=bool(same), **times))

    peaks = {}
    for label, module in (("before", before), ("after", new)):
        tracemalloc.start()
        run(module, cases[0][1], cases[0][2], cases[0][3])
        peaks[label] = round(tracemalloc.get_traced_memory()[1] / 2**20, 1)
        tracemalloc.stop()
    rows.append(dict(case="peak allocation, 60 s with four replies", peak_mib=peaks))
    print(json.dumps(dict(environment={
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "platform": platform.platform(), "rate": RATE,
    }, rows=rows), indent=2))
