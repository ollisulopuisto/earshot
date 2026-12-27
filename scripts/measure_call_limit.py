"""What the audio.cpp call limit does to the memory a batch holds at once.

    EARSHOT_NO_DOWNLOAD=1 PYTHONPATH=src uv run python scripts/measure_call_limit.py

No model is involved: a stand-in for ``audiocpp_cli`` holds a known amount of memory for a
moment and copies its input to its output, which is the shape of a real call (a separate
process that loads a model, works, and exits). The numbers are therefore about the
mechanism - how many calls run at once and what they add up to - and not about what RE-USE
or Sidon would need. See results/2026-12-28-audiocpp-call-limit.json.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

from earshot.engines import audiocpp

RATE = 48000
HOLD_MB = 300
SECONDS = 0.4
FILES = 3


def stand_in(folder: Path, log: Path) -> str:
    """A program that holds HOLD_MB for a moment, then copies in.wav to out.wav."""
    script = folder / "audiocpp_cli"
    script.write_text(f"""#!{sys.executable}
import resource, shutil, sys, time
call = sys.argv[1:]
held = bytearray({HOLD_MB} * 1024 * 1024)
with open({str(log)!r}, "a") as handle:
    handle.write("start\\n")
time.sleep({SECONDS})
shutil.copyfile(call[call.index("--audio") + 1], call[call.index("--out") + 1])
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
with open({str(log)!r}, "a") as handle:
    handle.write(f"peak {{peak}}\\n")
""")
    script.chmod(0o755)
    return str(script)


def run(calls: str) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        log = folder / "calls.log"
        program = stand_in(folder, log)
        os.environ["EARSHOT_AUDIOCPP_CALLS"] = calls
        audiocpp._slots = None  # the limit is made once per process
        audio = np.zeros(RATE, np.float32)

        def one():
            audiocpp.convert(program, "reuse", folder / "model.gguf", audio, RATE)

        threads = [threading.Thread(target=one) for _ in range(FILES)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        lines = log.read_text().splitlines()
    running = most = 0
    peaks = []
    for line in lines:
        if line == "start":
            running += 1
            most = max(most, running)
        elif line.startswith("peak"):
            running -= 1
            peaks.append(int(line.split()[1]))
    return {"files": FILES, "calls_at_once": most, "per_call_peak_mib": peaks[0],
            "peak_held_mib": most * peaks[0]}


if __name__ == "__main__":
    rows = [{"limit": "1 (what an 8 GB MacBook gets)", **run("1")},
            {"limit": "none (what it was)", **run("99")}]
    print(json.dumps({"environment": {"python": platform.python_version(),
                                      "platform": platform.platform(),
                                      "hold_mb_per_call": HOLD_MB}, "rows": rows}, indent=2))
