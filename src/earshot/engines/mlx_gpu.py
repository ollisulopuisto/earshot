"""Whether this thread may use the GPU of an Apple Mac through MLX, and MLX itself.

    pip install earshot[mlx]        # EARSHOT_DEVICE=cpu does without it

MLX is Apple's own library, MIT, and 177 MB installed. Without it everything runs on the
processor as before.
"""

from __future__ import annotations

import functools
import os
import threading
from contextlib import contextmanager

KEPT_BYTES = 256 << 20  # memory that MLX may hold on to between calls

_here = threading.local()


@functools.lru_cache(maxsize=1)
def mlx():
    """``mlx.core`` where there is one with a GPU, else None."""
    try:
        import mlx.core as mx
    except ImportError:
        return None
    if not mx.metal.is_available():
        return None
    mx.set_cache_limit(KEPT_BYTES)
    return mx


@contextmanager
def left_alone(so: bool = True):
    """This thread keeps off the GPU, for when a model needs all of it."""
    before = getattr(_here, "left_alone", False)
    _here.left_alone = so
    try:
        yield
    finally:
        _here.left_alone = before


def wanted() -> bool:
    if getattr(_here, "left_alone", False) or os.environ.get("EARSHOT_DEVICE") == "cpu":
        return False
    return mlx() is not None
