"""Compare KeepZeroEngine with a baseline keepzero.py supplied as the first argument.

Extract the baseline module from Git and run this script with PYTHONPATH=src.
"""

import importlib.util
import json
import statistics
import sys
import time

import numpy as np

from earshot.engines import Loaded
from earshot.engines.keepzero import KeepZeroEngine


class Restore:
    name = "fixture"

    def process(self, x, rate):
        return x + np.float32(0.01)


def main():
    spec = importlib.util.spec_from_file_location("earshot.engines.keepzero_base", sys.argv[1])
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    engines = [cls(Loaded(Restore())) for cls in (base.KeepZeroEngine, KeepZeroEngine)]
    rng = np.random.default_rng(47)
    rate = 48000
    rows = []
    for seconds, pattern in [(10, "none"), (10, "every-second"), (60, "every-second"), (60, "all")]:
        x = rng.uniform(0.02, 0.6, rate * seconds).astype(np.float32)
        if pattern == "every-second":
            x.reshape(-1, rate)[:, 15000:30000] = 0
        if pattern == "all":
            x.fill(0)
        left, right = (engine.process(x, rate) for engine in engines)
        assert left.shape == right.shape == x.shape
        np.testing.assert_array_equal(left, right)
        timings = [[], []]
        for i in range(9):
            for j in ((0, 1) if i % 2 == 0 else (1, 0)):
                start = time.perf_counter_ns()
                engines[j].process(x, rate)
                timings[j].append((time.perf_counter_ns() - start) / 1e6)
        rows.append(dict(seconds=seconds, pattern=pattern, base_ms=statistics.median(timings[0]),
                         head_ms=statistics.median(timings[1])))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
