"""An engine that is broken must fail its test, not skip it."""

import ast
from pathlib import Path

import pytest
from missing import skip_if_missing

from earshot.engines import EngineError


def _raise(message, cause):
    raise EngineError(message) from cause


@pytest.mark.parametrize(("message", "cause"), [
    ("needs the 'x' extra", ModuleNotFoundError("No module named 'x'")),
    ("could not start X", EngineError("x.pt is not present and downloading is disabled")),
    ("could not fetch x.pt: offline", OSError("offline")),
])
def test_what_is_not_here_is_skipped(message, cause):
    with pytest.raises(pytest.skip.Exception), skip_if_missing("x"):
        _raise(message, cause)


@pytest.mark.parametrize("cause", [
    RuntimeError("size mismatch"), ImportError("cannot import name 'y' from 'x'"), None])
def test_what_is_broken_fails(cause):
    with pytest.raises(EngineError), skip_if_missing("x"):
        _raise("could not start X", cause)


def test_no_test_skips_on_any_engine_error():
    """``except EngineError: pytest.skip`` is how a broken engine goes quiet."""
    for path in sorted(Path(__file__).parent.glob("test_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ExceptHandler) and "EngineError" in ast.unparse(node.type or node):
                assert "pytest.skip(" not in ast.unparse(node), (
                    f"{path.name}:{node.lineno}: use missing.skip_if_missing")


@pytest.mark.parametrize("spec", ["reuse", "sidon:cpp"])
def test_a_program_not_offered_for_this_system_is_a_skip(monkeypatch, spec):
    """CI is Linux, where audio.cpp is not fetched. Seen red there on 2026-12-24."""
    from earshot import engines
    from earshot.engines import audiocpp

    monkeypatch.delenv("EARSHOT_AUDIOCPP", raising=False)
    monkeypatch.setattr(audiocpp.platform, "system", lambda: "Linux")
    with pytest.raises(pytest.skip.Exception), skip_if_missing(spec):
        engines.load(spec)
