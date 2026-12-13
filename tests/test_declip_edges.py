"""Run boundaries and engine outputs against the original edge finder."""

from itertools import product

import numpy as np

from earshot.engines import declip
from earshot.testing import assert_engine_contract


def _old_runs(mask):
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def test_runs_are_identical_for_every_small_mask():
    for n in range(10):
        for pattern in product((False, True), repeat=n):
            mask = np.array(pattern, dtype=np.bool_)
            assert list(declip._runs(mask)) == list(_old_runs(mask))


def test_declip_output_and_repair_count_match_old_edges(monkeypatch):
    rate = 48_000
    rng = np.random.default_rng(417)
    audio = rng.uniform(-0.8, 0.8, 12_000).astype(np.float32)
    audio[:4] = -1
    audio[400:412] = 1
    audio[900:907] = -1
    audio[2000:2200] = 1
    audio[-5:] = -1
    engine = declip.DeclipEngine()
    actual = engine.process(audio, rate)
    repaired = engine.repaired
    assert repaired > 0
    assert actual.shape == audio.shape
    assert_engine_contract(declip.DeclipEngine())
    monkeypatch.setattr(declip, '_runs', _old_runs)
    reference = declip.DeclipEngine()
    expected = reference.process(audio, rate)
    assert actual.tobytes() == expected.tobytes()
    assert repaired == reference.repaired
