"""Real speech for the tests that synthetic voices cannot stand in for."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
EXCERPTS = "out/colab-calls/out/kuuntelu-bwe-ears"
SPEAKERS = {"p008": "01-puhdas", "p001": "02-puhelin-p001"}


def _excerpts() -> Path | None:
    """``out/`` is not in git, so a second worktree has none of its own. These
    tests skipped there, unnoticed, until 2026-12-23: look in the first one too."""
    places = [ROOT]
    found = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                           cwd=ROOT, capture_output=True, text=True, check=False)
    if found.returncode == 0:
        places.append(Path(found.stdout.strip()).parent)
    return next((p / EXCERPTS for p in places if (p / EXCERPTS).is_dir()), None)


@pytest.fixture(scope="session")
def ears():
    """``ears("p008")`` is the path of that EARS speaker's clean excerpt."""
    folder = _excerpts()

    def excerpt(speaker: str) -> Path:
        path = folder / SPEAKERS[speaker] / "00-alkuperainen.wav" if folder else None
        if path is None or not path.exists():
            pytest.skip(f"needs the clean EARS excerpt of {speaker} in {EXCERPTS}")
        return path

    return excerpt
