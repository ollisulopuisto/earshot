"""What a start costs, and what it must not cost."""

from __future__ import annotations

import subprocess
import sys

import numpy as np


def _run(code: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()


def test_importing_the_cli_does_not_import_scipy() -> None:
    """Listing, checking and ordering never filter, so they must not pay for the filters."""
    out = _run(
        "import sys, earshot.cli; "
        "print(any(m == 'scipy' or m.startswith('scipy.') for m in sys.modules))"
    )
    assert out == "False"


def test_a_recipe_still_filters() -> None:
    """The lazy module is only lazy: applying a damage still gets scipy's filters."""
    from earshot import degrade

    x = np.random.default_rng(7).normal(0, 0.1, 16000).astype(np.float32)
    damaged = degrade.by_name("hiss").apply(x, 16000)

    assert damaged.shape == x.shape
    assert not np.array_equal(damaged, x)
