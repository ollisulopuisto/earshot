"""Frame levels, batched, against the per-frame reference they replaced.

dynamics(), DynamicsMeter and degrade._speech_rms all reduce a signal to
400 ms frame RMS values. Per-row means preserve the per-frame reductions.
DynamicsMeter may differ slightly from the scalar reference on float32
because NumPy versions differ in scalar promotion. Its float64 path and
_speech_rms still match exactly. dynamics() already rounded differently
from rms_db on float32 because it widens to float64 before the log.
"""

import numpy as np
import pytest

from earshot import degrade, metrics


def _reference_levels(x, rate):
    frame = max(1, int(0.4 * rate))
    count = max(1, len(x) // frame)
    if len(x) < frame:
        return np.array([metrics.rms_db(x)])
    return np.array(
        [metrics.rms_db(x[i * frame : (i + 1) * frame]) for i in range(count)]
    )


def _reference_speech_rms(x, rate, percentile=75.0):
    frame = max(1, int(0.4 * rate))
    count = max(1, len(x) // frame)
    levels = np.array(
        [np.sqrt(np.mean(x[i * frame : (i + 1) * frame] ** 2)) for i in range(count)]
    )
    loud = levels[levels >= np.percentile(levels, percentile)]
    return float(loud.mean() if len(loud) else np.sqrt(np.mean(x**2)))


@pytest.mark.parametrize("rate", [8000, 16000, 48000])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_frame_levels_match_the_per_frame_reference(rate, dtype):
    rng = np.random.default_rng(20261213)
    frame = int(0.4 * rate)
    # Shorter than a frame, exactly a frame, and ragged tails.
    for length in (1, frame - 1, frame, frame + 1, 37 * frame + 123):
        x = (rng.standard_normal(length) * 0.1).astype(dtype)
        x[:: max(1, length // 7)] *= 30.0  # loud frames among quiet ones

        levels = _reference_levels(x, rate)
        take = max(1, int(len(levels) * 0.2))
        order = np.argsort(levels)
        wanted = metrics.Dynamics(
            speech=float(levels[order[-take:]].mean()),
            floor=float(levels[order[:take]].mean()),
        )
        got = metrics.dynamics(x, rate)
        assert got.speech == pytest.approx(wanted.speech, abs=1e-5)
        assert got.floor == pytest.approx(wanted.floor, abs=1e-5)

        meter = metrics.DynamicsMeter(rate)
        pos = 0
        for size in (1, frame - 1, 3 * frame + 5, 999):
            meter.add(x[pos : pos + size])
            pos += size
        meter.add(x[pos:])
        streamed = meter.result()
        if dtype == np.float32:
            assert streamed.speech == pytest.approx(wanted.speech, abs=1e-6, rel=0)
            assert streamed.floor == pytest.approx(wanted.floor, abs=1e-6, rel=0)
        else:
            assert streamed == wanted

        assert degrade._speech_rms(x, rate) == _reference_speech_rms(x, rate)


def test_frame_rms_is_batched_not_per_frame(monkeypatch):
    """The gain this file pins: no per-frame numpy calls, no squared copy.

    dynamics() used to square a copy of the whole signal (peak allocation
    the size of the input); DynamicsMeter and _speech_rms called numpy
    once per 400 ms frame. On a 10-minute signal that is 1,500 calls and
    a 38 MB copy for three reductions that chunked mean does in
    bounded memory.
    """
    import tracemalloc

    rng = np.random.default_rng(20261213)
    x = (rng.standard_normal(10 * 60 * 16000) * 0.1).astype(np.float32)

    tracemalloc.start()
    try:
        metrics.dynamics(x, 16000)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < x.nbytes // 4

    calls = []
    real_rms_db = metrics.rms_db
    monkeypatch.setattr(
        metrics, "rms_db", lambda frame: calls.append(1) or real_rms_db(frame)
    )
    meter = metrics.DynamicsMeter(16000)
    meter.add(x)
    # At most the one boundary frame may go through the scalar path.
    assert len(calls) <= 1

    sqrt_calls = []
    real_sqrt = np.sqrt
    monkeypatch.setattr(
        np, "sqrt", lambda a, *a2, **kw: sqrt_calls.append(1) or real_sqrt(a, *a2, **kw)
    )
    degrade._speech_rms(x, 16000)
    assert len(sqrt_calls) <= 2
