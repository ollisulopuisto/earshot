"""How many audio.cpp calls this machine can hold at once.

Each call starts its own process, and that process holds a model and its workspace:
RE-USE took 4.4 GB for eight seconds of sound on an M1 Max (2026-12-24, measured in
``engines/reuse.py``), and memory grows with the length. Sidon's own workspace has not
been measured, so the largest figure this repo knows is used for every call, which is the
safe way round to be wrong.

A batch of files runs one file per worker (``cli.py``), so an eight-core machine starts
eight of those at once - 35 GB of models on a machine that may have eight. This counts
them from the memory the machine actually has, and leaves the rest for the system and the
models' spikes. A machine whose memory cannot be read is not limited on a guess.
"""

from __future__ import annotations

import functools
import os

# A call's own share, from the one measurement this repo has (reuse.py, 2026-12-24).
CALL_GB = 4.4
# Of physical memory, for the process, the system and the spikes a model makes while it
# works. Not measured: a machine that cannot spare this is already short of memory.
SHARE = 0.6


@functools.lru_cache(maxsize=1)
def physical_memory_gb() -> float | None:
    """How much memory this computer has, or ``None`` if it cannot say."""
    import platform
    import subprocess

    try:
        if platform.system() == "Darwin":
            said = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                  text=True, timeout=5, check=True).stdout.strip()
            return int(said) / 2**30
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 2**20
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def calls_at_once(ram_gb: float | None = None) -> int | None:
    """How many audio.cpp calls this machine should run at once; ``None`` for no limit.

    ``EARSHOT_AUDIOCPP_CALLS`` says it outright, for a machine whose memory is spent
    elsewhere or which has room for more than its size suggests.
    """
    asked = os.environ.get("EARSHOT_AUDIOCPP_CALLS", "").strip()
    if asked:
        try:
            said = int(asked)
        except ValueError:
            said = 0
        if said > 0:
            return said
    if ram_gb is None:
        ram_gb = physical_memory_gb()
    if ram_gb is None:
        return None
    return max(1, int(SHARE * ram_gb / CALL_GB))
