"""Modules that are imported the first time something uses them.

Importing scipy costs about 350 ms, more than every other import in the CLI put
together, and it happens at the top of the modules that know how to filter. A
command that only lists the damage recipes, or answers whether an engine can run
here, never filters anything, so it should not pay for the filters.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any


class LazyModule:
    """A module, imported when its first attribute is asked for."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._module: ModuleType | None = None

    def _load(self) -> ModuleType:
        if self._module is None:
            self._module = importlib.import_module(self._name)
        return self._module

    def __getattr__(self, name: str) -> Any:
        return getattr(self._load(), name)

    def __dir__(self) -> list[str]:
        return dir(self._load())
