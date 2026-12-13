"""Time and allocation of DynamicsMeter.add on streaming-restore blocks.

Run: uv run python scripts/benchmark_dynamics_meter.py > results/2026-12-13-dynamics-meter-carry.json

The restore CLI feeds the meter every flushed block (default 60 s at the
file's sample rate). The old add() joined carry and block into a fresh array
on every call - an O(block) copy per block, against the point of streaming
("hold a chunk, not the episode"). The new add() joins only the frame that
crosses the block boundary and reads every other frame straight from the
caller's block, so allocation per call is O(frame). This measures execution
cost and allocation only; the scored frame values are unchanged (parity is
asserted below, and tests/test_streaming.py checks it against the old
algorithm directly).
"""

import json
import platform
import statistics
import time
import tracemalloc

import numpy
import scipy

from earshot import metrics

RATE = 48000
TRIALS = 15


class OldDynamicsMeter(metrics.DynamicsMeter):
    """The add() this change replaced, kept for measurement."""

    def add(self, x):
        x = numpy.concatenate([self._carry, numpy.asarray(x).reshape(-1)])
        whole = len(x) // self._frame * self._frame
        for i in range(0, whole, self._frame):
            self._levels.append(metrics.rms_db(x[i : i + self._frame]))
        self._carry = x[whole:]


def make_blocks(kind):
    rng = numpy.random.default_rng(52)
    if kind == "60s_single_block":
        return [rng.standard_normal(60 * RATE).astype(numpy.float32)]
    if kind == "1s_single_block":
        return [rng.standard_normal(RATE).astype(numpy.float32)]
    if kind == "120x0.5s_blocks":
        return [rng.standard_normal(RATE // 2).astype(numpy.float32)
                for _ in range(120)]
    raise ValueError(kind)


def run_once(meter_cls, blocks):
    meter = meter_cls(RATE)
    start = time.perf_counter()
    for block in blocks:
        meter.add(block)
    result = meter.result()
    return time.perf_counter() - start, result


def peak_bytes(meter_cls, blocks):
    meter = meter_cls(RATE)
    tracemalloc.start()
    for block in blocks:
        meter.add(block)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


out = {
    "measured": "DynamicsMeter.add over the blocks of one streamed file, "
                "old join-the-block algorithm vs boundary-frame-only join",
    "rate": RATE,
    "trials": TRIALS,
    "python": platform.python_version(),
    "numpy": numpy.__version__,
    "scipy": scipy.__version__,
    "platform": platform.platform(),
    "cases": {},
}

for kind in ("60s_single_block", "1s_single_block", "120x0.5s_blocks"):
    blocks = make_blocks(kind)
    # Parity first: identical scores are the license to compare timings.
    _, old_result = run_once(OldDynamicsMeter, blocks)
    _, new_result = run_once(metrics.DynamicsMeter, blocks)
    assert old_result == new_result, (kind, old_result, new_result)

    times = {"old": [], "new": []}
    for trial in range(TRIALS):
        order = [("old", OldDynamicsMeter), ("new", metrics.DynamicsMeter)]
        if trial % 2:
            order.reverse()
        for name, cls in order:
            elapsed, _ = run_once(cls, blocks)
            times[name].append(elapsed)

    out["cases"][kind] = {
        "median_seconds": {k: statistics.median(v) for k, v in times.items()},
        "speedup": statistics.median(times["old"]) / statistics.median(times["new"]),
        "tracemalloc_peak_bytes": {
            "old": peak_bytes(OldDynamicsMeter, blocks),
            "new": peak_bytes(metrics.DynamicsMeter, blocks),
        },
        "parity": True,
    }

print(json.dumps(out, indent=2))
