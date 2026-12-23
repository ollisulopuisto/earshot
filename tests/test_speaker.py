"""Is the restored voice still its owner's?

UniPASE won the owner's blind picks 7 of 8 and keeps no sample of its input:
it re-speaks everything. `origin` reads near zero for it by design and
cannot say whether the voice is the same person's. Speaker similarity can:
the cosine between speaker embeddings of the clean original and the take.
"""

import numpy as np
import pytest
import soundfile as sf
from missing import skip_if_missing

from earshot import degrade, engines, metrics, probes, speaker

RATE = 48000


def _available():
    with skip_if_missing("speaker"):
        speaker.embed(np.zeros(RATE, dtype=np.float32) + 1e-3, RATE)


def test_the_weights_are_pinned():
    (asset,) = speaker.ASSETS
    assert len(asset.sha256) == 64 and "/resolve/main/" not in asset.url


def test_a_voice_is_itself_and_a_gain_change_is_still_itself():
    _available()
    x = probes.default_material(RATE, 4.0)
    assert metrics.speaker_similarity(x, x, RATE) > 0.999
    assert metrics.speaker_similarity(x, 0.25 * x, RATE) > 0.99


def test_two_people_are_two_people(ears):
    _available()
    a, _ = sf.read(ears("p008"), dtype="float32")
    b, _ = sf.read(ears("p001"), dtype="float32")
    same = metrics.speaker_similarity(a[: RATE * 4], a[RATE * 4:], RATE)
    other = metrics.speaker_similarity(a, b, RATE)
    assert same > other + 0.2


def test_passthrough_changes_no_ones_voice():
    _available()
    run = probes.run_all(engines.load("passthrough"), probes.default_material(RATE, 6.0),
                         RATE, degrade.by_name("narrowband-voip"))
    assert run.value("speaker", "after") == pytest.approx(run.value("speaker", "before"), abs=1e-4)
    assert abs(run.value("speaker", "change")) < 1e-4


def test_without_torch_the_probe_says_so(monkeypatch):
    """With no optional dependency installed, as in CI, embed() imported
    torch before checking anything and raised a bare ModuleNotFoundError,
    which callers that skip on EngineError did not catch: three tests failed
    on every push from 2026-10-03 on."""
    import sys

    monkeypatch.setattr(speaker, "_session", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert not speaker.available()
    with pytest.raises(engines.EngineError):
        speaker.embed(np.zeros(RATE, dtype=np.float32), RATE)
