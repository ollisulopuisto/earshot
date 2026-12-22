"""Time declip with the old and new edge finder, on synthetic audio only."""

import json
import platform
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import scipy

from earshot.engines import declip


def old_runs(mask):
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def main():
    rng = np.random.default_rng(417)
    rate = 48_000
    new_runs = declip._runs
    result = {
        "measured": "DeclipEngine.process on synthetic mono audio, no I/O or quality claim",
        "rate": rate,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "seed": 417,
        "trials": 15,
        "cases": {},
    }
    for seconds in (1, 10, 60):
        audio = rng.uniform(-0.8, 0.8, rate * seconds).astype(np.float32)
        for i in range(1200, len(audio) - 1200, rate // 2):
            audio[i:i + 5] = (-1) ** (i // (rate // 2))
        values = {"old": [], "new": []}
        reference = None
        for trial in range(result["trials"] + 2):
            order = ("old", "new") if trial % 2 else ("new", "old")
            for key in order:
                engine = declip.DeclipEngine()
                with patch.object(declip, "_runs", old_runs if key == "old" else new_runs):
                    start = perf_counter_ns()
                    output = engine.process(audio, rate)
                    elapsed = (perf_counter_ns() - start) / 1e9
                if trial >= 2:
                    values[key].append(elapsed)
                check = (output.tobytes(), engine.repaired)
                if reference is None:
                    reference = check
                assert check == reference
                assert output.shape == audio.shape
        result["cases"][f"{seconds}s"] = {
            "median_seconds": {key: median(samples) for key, samples in values.items()},
            "seconds": values,
            "repairs_in_samples": int(reference[1]),
            "parity": True,
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
