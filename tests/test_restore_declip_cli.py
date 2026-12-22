"""Round-trip the repaired peaks through the public restore command (#57)."""

import numpy as np
import pytest
import soundfile as sf

from earshot import cli, engines


@pytest.mark.parametrize(
    ("rate", "hz", "late", "chunk", "suffix"),
    [
        (48_000, 200, False, 0, "wav"),
        (48_000, 200, True, 1, "wav"),
        (44_100, 173, True, 1, "wav"),
        (48_000, 237, True, 1, "caf"),
    ],
    ids=["original-sine", "late-wav", "44100-wav", "late-caf"],
)
def test_restore_declip_keeps_repaired_peaks(tmp_path, rate, hz, late, chunk, suffix):
    t = np.arange(int(2.6 * rate)) / rate
    level = np.where(t < 1.15, 0.35, 1.4) if late else 1.4
    clipped = np.clip(level * np.sin(2 * np.pi * hz * t), -1, 1).astype(np.float32)
    source = tmp_path / "source.wav"
    target = tmp_path / f"restored.{suffix}"
    sf.write(source, clipped, rate, subtype="FLOAT")

    expected = engines.process_in_chunks(engines.load("declip").engine, clipped, rate,
                                         chunk_seconds=chunk, overlap_seconds=0.1)
    assert float(np.max(np.abs(expected))) > 1.2, "fixture must repair above full scale"
    assert cli.main(["restore", str(source), "--engine", "declip", "--out", str(target),
                     "--chunk", str(chunk), "--overlap", "0.1"]) == 0
    written, written_rate = sf.read(target, dtype="float32")
    assert written_rate == rate and written.shape == clipped.shape
    assert float(np.max(np.abs(written))) > 1.2, "restore clipped the repaired peaks on disk"
    assert sf.info(target).subtype == "FLOAT"
    assert sf.info(target).format == suffix.upper()
    # The initial PCM24 chunk, if present, is quantized once before promotion to float.
    np.testing.assert_allclose(written, expected, rtol=0, atol=2.0**-22)
