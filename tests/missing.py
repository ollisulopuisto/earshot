"""The one way for a test to skip because something optional is not here."""

from contextlib import contextmanager

import pytest

# What earshot.fetch says when weights are not in the cache and cannot be had.
NOT_FETCHED = ("downloading is disabled", "could not fetch", "is fetched for Apple Macs only")


def _is_missing(error: BaseException | None) -> bool:
    while error is not None:
        if isinstance(error, ModuleNotFoundError) or any(t in str(error) for t in NOT_FETCHED):
            return True
        error = error.__cause__
    return False


@contextmanager
def skip_if_missing(what: str):
    """Skip when a package or a weight file is absent, and only then.

    Until 2026-12-23 these tests skipped on any ``EngineError``. An engine that
    was installed and no longer started raises one too, so its own test would have
    gone quiet at the moment it was needed.
    """
    try:
        yield
    except Exception as exc:
        if not _is_missing(exc):
            raise
        pytest.skip(f"{what} is not installed here: {exc}")
