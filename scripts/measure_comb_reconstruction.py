"""Compare hum cycle reconstruction and the dehum engine without model downloads.

See results/2026-12-26-comb-reconstruction.json for the command and baseline.
"""

import argparse
import importlib.util
import json
import platform
import statistics
import time
from unittest.mock import patch

import numpy as np
import scipy

from earshot.engines import comb
from earshot.engines.dehum import LockedDehumEngine
from test_comb import _voice, _buzz

p = argparse.ArgumentParser()
p.add_argument('baseline', help='Path to the unchanged comb.py')
a = p.parse_args()
spec = importlib.util.spec_from_file_location('earshot.engines._comb_base', a.baseline)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def sample(call, repeat):
    elapsed = {k: [] for k in ('base', 'changed')}
    out = {}
    for i in range(repeat):
        variants = [('base', base), ('changed', comb)]
        if i % 2:
            variants.reverse()
        for label, module in variants:
            start = time.perf_counter()
            out[label] = call(module)
            elapsed[label].append(round(1000 * (time.perf_counter() - start), 2))
    return {k: {'ms': v, 'median_ms': statistics.median(v)} for k, v in elapsed.items()}, out


def fitted(seconds, nominal, rate=16000):
    phase = np.arange(seconds * rate, dtype=float) * (nominal / rate)
    centres = np.arange(4, phase[-1], comb.HOP)
    rng = np.random.default_rng(2601)
    evidence = np.zeros(32)
    evidence[::2] = 150
    drift = (0.8 + 0.2 * np.cos(centres / nominal / 11))[:, None]
    shape = (len(centres), len(evidence))
    lines = drift * (0.015 + 0.002j) + 0.004 * (
        rng.normal(size=shape) + 1j * rng.normal(size=shape))
    weight = rng.uniform(4e4, 1.4e5, size=lines.shape)
    return phase, evidence, (centres, lines, weight)


def reconstruct(module, args, nominal):
    with patch.object(module, 'fit', return_value=args):
        return module._estimate(None, nominal)


def end_to_end(module, y, rate, nominal):
    with patch.object(comb, 'strongest', module.strongest):
        engine = LockedDehumEngine(nominal)
        return engine.process(y, rate), engine.found


rows = []
settings = {'python': platform.python_version(), 'numpy': np.__version__,
            'scipy': scipy.__version__, 'os': platform.platform()}
# Warm imports and FFT in both variants before timing.
for module in (base, comb):
    reconstruct(module, fitted(6, 50.0), 50.0)
for seconds, nominal in ((60, 50.0), (180, 50.0), (600, 50.0), (180, 60.0)):
    args = fitted(seconds, nominal)
    times, outs = sample(lambda m: reconstruct(m, args, nominal), 5)
    b, c = outs['base'], outs['changed']
    assert b.harmonics == c.harmonics and b.nominal == c.nominal and b.wave.shape == c.wave.shape
    delta = float(np.abs(b.wave - c.wave).max())
    assert delta < 1e-12
    rows.append(dict(stage='reconstruction only', seconds=seconds, nominal=nominal, rate=16000,
                     harmonics=len(c.harmonics), max_abs_wave_delta=delta, **times))
for seconds, nominal in ((8, 50.0), (8, 60.0), (60, 50.0), (180, 50.0)):
    x = _voice(16000, seconds)
    y = _buzz(x, 16000, mains_hz=nominal)
    times, outs = sample(lambda m: end_to_end(m, y, 16000, nominal), 3)
    (b, bf), (c, cf) = outs['base'], outs['changed']
    assert bf == cf and np.array_equal(b, c)
    rows.append(dict(stage='dehum engine', seconds=seconds, nominal=nominal, rate=16000,
                     harmonics=len(cf['harmonics']), bit_identical=True, **times))
print(json.dumps(dict(environment=settings, cases=rows), indent=2))
