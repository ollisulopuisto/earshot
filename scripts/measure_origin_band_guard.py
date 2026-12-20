"""Measure when a probe band is empty, and what `origin` read there anyway.

Run: uv run python scripts/measure_origin_band_guard.py DIR > results/2026-12-20-origin-band-guard.json

DIR holds full-band 48 kHz speech, searched recursively for WAV files; ten
seconds of each are used, from two seconds in. The stored result used EARS
(Richter et al. 2024, CC BY-NC 4.0), speakers p001-p004, the files
emo_neutral_sentences.wav and emo_contentment_sentences.wav.

Two things are recorded. ``content``: for each damage, what each band filter
delivers - its level against the whole signal and the share of its power that
is inside the band (``metrics.band_content``). ``guarded``: for engines that
need no weights, every `origin` cell the guard now declines to answer, with
the correlation it used to report.
"""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import signal

from earshot import audio, degrade, engines, metrics, probes

SECONDS, START = 10.0, 2.0
CUTS_HZ = (12000.0, 13000.0, 14000.0, 15000.0, 15600.0, 17000.0)
ENGINES = ("passthrough", "declip", "dehum:50", "body")


def content(x: np.ndarray, rate: int) -> dict:
    x = np.asarray(x, dtype=np.float64)
    whole = float(np.std(x))
    out = {}
    for (name, low, high), sos in zip(probes.BANDS, probes._bands_sos(rate)):
        level, share = metrics.band_content(signal.sosfilt(sos, x), whole, rate, low, high)
        out[name] = (level, share)
    return out


def spread(values: list) -> dict:
    return {"min": round(float(min(values)), 3), "max": round(float(max(values)), 3)}


files = sorted(Path(sys.argv[1]).rglob("*.wav"))
conditions: dict = {}
guarded: dict = {}
skipped: dict = {}
loaded = {}
for spec in ENGINES:
    try:
        loaded[spec] = engines.load(spec)
    except Exception as exc:  # an engine that cannot load is named, not dropped
        skipped[f"engine {spec}"] = str(exc)

for path in files:
    clean, rate = audio.read(path, seconds=SECONDS, start=START)
    clean = np.asarray(clean, dtype=np.float32)
    cases = [(f"lowpass {hz / 1000:g} kHz",
              lambda x, hz=hz: degrade.band_limit(x, rate, low=0.0, high=hz))
             for hz in CUTS_HZ]
    cases += [(d.name, lambda x, d=d: d.apply(x, rate)) for d in degrade.RECIPES
              if not (d.needs and not probes._have(d.needs))]
    for label, apply in cases:
        try:
            broken = np.asarray(apply(clean), dtype=np.float32)
        except Exception as exc:
            skipped[label] = str(exc)
            continue
        for band, (level, share) in content(broken, rate).items():
            cell = conditions.setdefault(label, {}).setdefault(band, {"level": [], "share": []})
            cell["level"].append(level)
            cell["share"].append(share)

    for spec, engine in loaded.items():
        for damage in degrade.RECIPES:
            run = probes.run_all(engine, clean, rate, damage)
            if run.skipped or run.failed:
                continue
            broken = np.asarray(damage.apply(clean, rate))
            restored = engine.engine.process(broken, rate)
            for result in run.results:
                if result.probe == "origin" and "not measured" in result.detail:
                    low, high = next((lo, hi) for n, lo, hi in probes.BANDS
                                     if n == result.metric)
                    guarded.setdefault(spec, {}).setdefault(
                        f"{damage.name}/{result.metric}", []
                    ).append(metrics.band_correlation(broken, restored, rate, low, high))

json.dump({
    "measured": "content of each probe band after each damage, and the origin "
                "cells the empty-band guard declines to answer",
    "material": f"{len(files)} excerpts, {SECONDS:g} s each from {START:g} s in",
    "files": [str(p.relative_to(sys.argv[1])) for p in files],
    "thresholds": {"min_share": probes.ORIGIN_MIN_SHARE,
                   "min_level_db": probes.ORIGIN_MIN_LEVEL_DB},
    "python": platform.python_version(),
    "scipy": scipy.__version__,
    "platform": platform.platform(),
    "content": {
        label: {band: {"level_db": spread(c["level"]), "share": spread(c["share"])}
                for band, c in bands.items()}
        for label, bands in conditions.items()
    },
    "guarded_origin_cells": {
        spec: {cell: {"excerpts": len(v), "was_r": spread(v)} for cell, v in cells.items()}
        for spec, cells in guarded.items()
    },
    "skipped": skipped,
}, sys.stdout, indent=2)
print()
