"""Make ``src/earshot/engines/voice_tone.json`` from VCTK.

    uv run python scripts/build_voice_tone.py VCTK_DIR
    uv run python scripts/build_voice_tone.py VCTK_DIR --check

VCTK_DIR holds the ``*_mic2.flac`` files of VCTK 0.92 (CC BY 4.0,
doi:10.7488/ds/2645) in any layout. The file in the repo is from five sentences
of each of the 108 speakers who have a mic2: of a speaker's files 25 to 84 in
name order, the five largest. ``--check`` writes nothing. It makes the target
from half of the speakers and reports the error left on the other half after a
random colour was added to them.
"""

import argparse
import collections
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from earshot.engines import voicetone as vt


def curve(files):
    audio = np.concatenate([sf.read(f, dtype="float32")[0] for f in files])
    speech, _ = vt.speech_and_floor(audio, sf.info(files[0]).samplerate)
    return speech - speech[vt.SPEECH].mean()


def statistics(curves):
    target = np.median(curves, axis=0)
    # Half a dB of measurement error keeps the matrix invertible.
    return target, np.cov((curves - target).T) + 0.5 * np.eye(curves.shape[1])


def check(curves):
    held = vt.CENTRES >= vt.FIT_FROM_HZ
    curves = curves[:, held]
    order = np.random.default_rng(0).permutation(len(curves))
    target, speaker = statistics(curves[order[::2]])
    colour = vt._colour_covariance()[np.ix_(held, held)]
    root = np.linalg.cholesky(colour / vt.COLOUR_DB**2 + 1e-9 * np.eye(len(target)))
    weight = colour @ np.linalg.inv(colour + speaker)
    for size in (0, 2, 4, 6):
        rng, before, after = np.random.default_rng(1), [], []
        for own in curves[order[1::2]]:
            for _ in range(20):
                added = size * root @ rng.standard_normal(len(target))
                left = added + np.clip(weight @ (target - own - added), -vt.LIMIT_DB, vt.LIMIT_DB)
                before.append(np.sqrt(np.mean(added**2)))
                after.append(np.sqrt(np.mean(left**2)))
        print(f"colour {size} dB: error {np.mean(before):.2f} -> {np.mean(after):.2f} dB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("vctk", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    speakers = collections.defaultdict(list)
    for f in sorted(args.vctk.rglob("*_mic2.flac")):
        speakers[f.name.split("_")[0]].append(f)
    if not speakers:
        sys.exit(f"no *_mic2.flac under {args.vctk}")
    with ProcessPoolExecutor(6) as pool:
        curves = np.array(list(pool.map(curve, speakers.values())))
    if args.check:
        return check(curves)
    target, covariance = statistics(curves)
    out = Path(vt.__file__).parent / "voice_tone.json"
    out.write_text(json.dumps({
        "source": f"VCTK 0.92, mic2, {len(curves)} speakers, CC BY 4.0, doi:10.7488/ds/2645",
        "target_db": target.round(2).tolist(),
        "covariance": covariance.round(3).tolist()}) + "\n")
    print(f"{len(curves)} speakers -> {out}")


if __name__ == "__main__":
    main()
