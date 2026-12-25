"""Vendored code must be what it claims to be.

The failure this prevents is quiet: someone tweaks a vendored file to fix a
bug, and every number in `results/` is now about a modified version of a
project that is named, unmodified, in the table.
"""

import hashlib
import urllib.error
from pathlib import Path

import pytest

from earshot import vendor

HERE = Path(vendor.__file__).parent


@pytest.mark.parametrize("pin", vendor.PINNED, ids=lambda p: p.path)
def test_the_file_is_what_was_pinned(pin):
    path = HERE / pin.path
    assert path.exists(), f"{pin.path} is recorded in PINNED but not present"
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    assert got == pin.sha256, (
        f"{pin.path} has been edited since it was vendored from {pin.project}.\n"
        "Either restore it, or re-vendor deliberately and re-run the bench — "
        "changed code means the stored results are about different code."
    )


def test_every_vendored_file_is_accounted_for():
    """A file nobody recorded is a file nobody can trace."""
    recorded = {p.path for p in vendor.PINNED}
    # Recursive: UniPASE is vendored as a tree, and a file nobody recorded
    # in a subdirectory is as untraceable as one at the top.
    present = {
        p.relative_to(HERE).as_posix()
        for p in HERE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
        and p.relative_to(HERE).as_posix() not in {"__init__.py", "README.md"}
        and not p.name.startswith("LICENSE")
    }
    assert present == recorded, f"not recorded in PINNED: {present - recorded}"


def test_each_pin_names_its_licence_and_origin():
    for pin in vendor.PINNED:
        assert pin.licence and pin.url and pin.commit
        assert (HERE / f"LICENSE-{pin.project}").exists(), pin.project


@pytest.fixture
def check():
    import importlib.util

    where = Path(__file__).parent.parent / "scripts" / "vendor_check.py"
    spec = importlib.util.spec_from_file_location("vendor_check", where)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _answer(monkeypatch, check, error):
    limits = []

    def urlopen(url, timeout=None):
        limits.append(timeout)
        raise error

    monkeypatch.setattr(check.urllib.request, "urlopen", urlopen)
    return limits


def test_a_file_gone_from_upstream_counts_as_moved(monkeypatch, check, capsys):
    """Renamed, deleted, or the whole project taken down: the weekly check
    called all of them "unreachable" and passed."""
    _answer(monkeypatch, check, urllib.error.HTTPError("u", 404, "Not Found", None, None))
    assert check.main() == 1
    assert "gone" in capsys.readouterr().out


def test_an_unreachable_upstream_is_not_drift_and_not_waited_for(monkeypatch, check):
    limits = _answer(monkeypatch, check, urllib.error.URLError("no route"))
    assert check.main() == 0
    assert all(limits)
