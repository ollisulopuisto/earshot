"""The command line: one command that answers the question.

    earshot bench --engine passthrough --engine vst3:/path/Thing.vst3

With no material it uses the synthetic signal, so the command works on a
machine with nothing installed. With ``--input`` it uses a real recording,
which is the only way the numbers mean anything about your voices.

``--write`` puts the audio next to the numbers. Nobody should choose an
engine from a table alone, and a table that cannot be checked by ear is a
table that will eventually be wrong in a way nobody notices.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import sys
from pathlib import Path

from . import audio as audio_io
from . import degrade, engines, material, metrics, probes, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="earshot",
        description="Measure what a speech restoration engine actually does.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("bench", help="run the probes over one or more engines")
    bench.add_argument(
        "--engine", action="append", default=[], metavar="SPEC",
        help="engine to measure, repeatable; e.g. passthrough, "
             "vst3:/path/Thing.vst3?mix=100",
    )
    bench.add_argument(
        "--input", metavar="PATH",
        help="a clean recording, or a directory of them; synthetic material "
             "if omitted. A directory is sampled: see --excerpts",
    )
    bench.add_argument("--start", type=float, default=0.0,
                       help="seconds into the file (single file only)")
    bench.add_argument("--seconds", type=float, default=12.0,
                       help="length of each excerpt")
    bench.add_argument(
        "--excerpts", type=int, default=6, metavar="N",
        help="how many excerpts to take from a directory. One excerpt of one "
             "voice is an anecdote; the table reports the spread across them",
    )
    bench.add_argument(
        "--damage", action="append", default=[], metavar="NAME",
        help=f"repeatable; default is all. Known: {', '.join(d.name for d in degrade.RECIPES)}",
    )
    bench.add_argument("--out", metavar="DIR", help="write the report and audio here")
    bench.add_argument(
        "--write", action="store_true",
        help="also write the damaged and restored audio for listening",
    )
    bench.add_argument(
        "--json", action="store_true",
        help="print the results as JSON instead of a table; with --out, "
             "results.json is written either way",
    )
    bench.add_argument(
        "--jobs", metavar="N", type=int, default=None,
        help="number of parallel probe evaluation jobs (default: responsive "
             "CPU budget leaving 1 core free)",
    )

    restore = sub.add_parser(
        "restore", help="process a real recording and write the result"
    )
    restore.add_argument("input", metavar="WAV", help="a file, or a directory of them")
    restore.add_argument(
        "-o", "--out", metavar="PATH",
        help="output file, or a directory when the input is one. Defaults to "
             "'<name> [engine].wav' beside the input",
    )
    restore.add_argument(
        "--engine", metavar="SPEC", default="lavasr",
        help="engine to use; same specs as bench, e.g. router:lavasr",
    )
    restore.add_argument(
        "--chunk", metavar="SECONDS", type=float, default=60.0,
        help="process in chunks this long, 0 for the whole file at once. "
             "The file is streamed, so peak memory is one chunk plus the "
             "engine's own workspace, which scales with the chunk: LavaSR "
             "needs about 0.3 GB for 5 s and 1.4 GB for 160 s (default: 60)",
    )
    restore.add_argument(
        "--overlap", metavar="SECONDS", type=float, default=2.0,
        help="crossfade between chunks; must cover whatever context the "
             "engine keeps (default: 2)",
    )
    restore.add_argument(
        "--workers", metavar="N", type=int, default=None,
        help="number of parallel file restoration workers (default: "
             "responsive CPU budget leaving 1 core free)",
    )
    restore.set_defaults(func=_restore)

    listing = sub.add_parser("damages", help="list the damage recipes")
    listing.set_defaults(func=_damages)

    listen = sub.add_parser(
        "listen", help="build a synced, loudness-matched listening page for a "
                       "directory of comparison folders",
    )
    listen.add_argument("directory", metavar="DIR",
                        help="one sub-folder of WAV files per comparison")
    listen.add_argument("--title", default="Earshot-kuuntelu")
    listen.add_argument("--serve", type=int, metavar="PORT",
                        help="serve the page and keep best-take picks in votes.jsonl")
    listen.add_argument("--host", default="127.0.0.1", metavar="ADDRESS",
                        help="address to serve on; only this machine can open the page "
                             "unless you give another, such as this machine's Tailscale address")
    listen.add_argument("--no-build", action="store_true",
                        help="serve the page as it is, keeping its title and intro")
    listen.set_defaults(func=_listen)

    tally = sub.add_parser("votes", help="the takes picked as best on a served listening page")
    tally.add_argument("directory", metavar="DIR")
    tally.set_defaults(func=_votes)

    board = sub.add_parser(
        "scoreboard", help="one table across stored results (default results/*.json)"
    )
    board.add_argument("files", nargs="*", metavar="JSON")
    board.set_defaults(func=_scoreboard)
    bench.set_defaults(func=_bench)

    args = parser.parse_args(argv)
    return args.func(args)


def _damages(_args) -> int:
    for recipe in degrade.RECIPES:
        needs = f"  (needs {recipe.needs})" if recipe.needs else ""
        print(f"{recipe.name:18s} {recipe.describe}{needs}")
    return 0


def _restore(args) -> int:
    """Process real material rather than a damaged excerpt.

    The bench measures; this is the same engines pointed at a file someone
    actually wants fixed. Two rules it will not break: the input is never
    written over, and the output keeps the input's length and sample rate —
    the same contract the bench enforces, because an engine that shifts a
    file is useless to an editor no matter how it scores.
    """
    import time as _time

    source = Path(args.input)
    if not source.exists():
        print(f"error: no such path: {source}", file=sys.stderr)
        return 2
    try:
        loaded = engines.load(args.engine)
    except engines.EngineError as exc:
        print(f"error: {args.engine}: {exc}", file=sys.stderr)
        return 2

    files = material.recordings(source)
    if not files:
        print(f"error: no recordings under {source}", file=sys.stderr)
        return 2

    out_dir = Path(args.out) if (args.out and len(files) > 1) else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Targets are settled before anything is processed: two inputs that
    # would write the same output (two session folders each holding a
    # "host.wav", say) are found here, not after half the batch has run.
    plan: list[tuple[Path, Path]] = []
    for path in files:
        if out_dir:
            target = out_dir / path.name
        elif args.out and len(files) == 1:
            target = Path(args.out)
        else:
            target = path.with_name(f"{path.stem} [{loaded.engine.name}].wav")
        if target.resolve() == path.resolve():
            print(f"error: refusing to write over {path}", file=sys.stderr)
            return 2
        plan.append((path, target))
    claimed: dict[Path, Path] = {}
    for path, target in plan:
        other = claimed.get(target.resolve())
        if other is not None:
            print(f"error: {path} and {other} would both write {target}",
                  file=sys.stderr)
            return 2
        claimed[target.resolve()] = path

    # A batch is hours of work, so one unreadable or unprocessable file
    # fails that file, not the batch: the rest are still restored and the
    # failures are listed at the end.
    import threading

    print_lock = threading.Lock()
    failures: list[Path] = []

    def restore_one(item: tuple[int, tuple[Path, Path]]) -> Path | None:
        _idx, (path, target) = item
        started = _time.perf_counter()
        try:
            rate = audio_io.rate_of(path)
            before, after = metrics.DynamicsMeter(rate), metrics.DynamicsMeter(rate)

            def measure(_start, incoming, outgoing,
                        _before=before, _after=after):
                _before.add(incoming)
                _after.add(outgoing)

            # `route` chooses once per file, not once per chunk.
            settle = getattr(loaded.engine, "settle", None)
            engine = settle(path) if settle else loaded.engine
            frames, rate = engines.process_file_in_chunks(
                engine, path, target,
                chunk_seconds=args.chunk, overlap_seconds=args.overlap,
                on_block=measure,
            )
            elapsed = _time.perf_counter() - started
            b_res, a_res = before.result(), after.result()
            msg = (
                f"{path.name} -> {target.name}\n"
                f"  {frames / rate / 60:.1f} min in {elapsed:.1f} s "
                f"({frames / rate / max(elapsed, 1e-9):.0f}x realtime)\n"
                f"  speech {b_res.speech:+.1f} -> {a_res.speech:+.1f} dBFS, "
                f"floor {b_res.floor:+.1f} -> {a_res.floor:+.1f} dBFS"
            )
            if settle:
                msg += f"\n  route: {engine}"
            with print_lock:
                print(msg)
            return None
        except Exception as exc:
            with print_lock:
                print(f"error: {path.name}: {exc}", file=sys.stderr)
            return path

    max_workers = args.workers if args.workers is not None else engines.cpu_thread_budget()
    max_workers = max(1, min(max_workers, len(plan)))

    if max_workers == 1 or len(plan) == 1:
        for item in enumerate(plan):
            failed = restore_one(item)
            if failed:
                failures.append(failed)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            for failed in executor.map(restore_one, enumerate(plan)):
                if failed:
                    failures.append(failed)

    if failures:
        names = ", ".join(p.name for p in failures)
        print(f"failed: {len(failures)} of {len(plan)} ({names})", file=sys.stderr)
        return 1
    return 0


def _listen(args) -> int:
    from . import listen

    directory = Path(args.directory)
    if not getattr(args, "no_build", False):
        print(f"wrote {listen.build(directory, title=args.title)}")
    if getattr(args, "serve", None):
        server = listen.serve(directory, port=args.serve, host=args.host)
        print(f"serving {directory} at http://{args.host}:{args.serve}/; picks go to {directory / 'votes.jsonl'}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


def _votes(args) -> int:
    from . import listen

    picked = listen.votes(Path(args.directory))
    if not picked:
        print("no picks yet")
        return 0
    for vote in picked:
        how = "blind" if vote.get("blind") else "names showing"
        print(f"{vote['comparison']:28s} {vote['kind']:6s} {vote.get('label', '?'):32s} "
              f"({how}, shown as {vote.get('shown_as', '?')}; {vote['picks']} picks, last {vote.get('at', '?')})")
    return 0


def _scoreboard(args) -> int:
    files = args.files or sorted(str(p) for p in Path("results").glob("*.json"))
    if not files:
        print("no results found; run `earshot bench --out results/`", file=sys.stderr)
        return 1
    print(report.scoreboard(files))
    return 0


def _bench(args) -> int:
    specs = args.engine or ["passthrough"]
    pieces: list[material.Excerpt] = []
    if args.input and Path(args.input).is_dir():
        pieces = material.excerpts(args.input, args.seconds, args.excerpts)
        if not pieces:
            print(f"error: no usable material under {args.input}", file=sys.stderr)
            return 2
        speakers = sorted({p.speaker for p in pieces})
        source = (f"{len(pieces)} excerpts of {args.seconds:g} s from "
                  f"{Path(args.input).name}, {len(speakers)} speakers "
                  f"({', '.join(speakers)})")
    elif args.input:
        audio, rate = audio_io.read(args.input, args.seconds, args.start)
        pieces = [material.Excerpt(Path(args.input), args.start, args.seconds,
                                   audio, rate)]
        source = (f"{Path(args.input).name} "
                  f"({args.start:g}–{args.start + args.seconds:g} s)")
    else:
        rate = 48000
        pieces = [material.Excerpt(Path("synthetic"), 0.0, args.seconds,
                                   probes.default_material(rate, args.seconds), rate)]
        source = "synthetic material (no recording given)"

    wanted = args.damage or [d.name for d in degrade.RECIPES]
    try:
        recipes = [degrade.by_name(name) for name in wanted]
    except KeyError as exc:
        print(f"error: {exc.args[0]}", file=sys.stderr)
        return 2

    loaded = []
    for spec in specs:
        try:
            loaded.append((spec, engines.load(spec)))
        except engines.EngineError as exc:
            print(f"error: {spec}: {exc}", file=sys.stderr)
            return 2

    out_dir = Path(args.out) if args.out else None
    sections: list[str] = []
    every: list[probes.Run] = []

    # One untimed call each, before anything is measured. Without it the
    # first engine to be timed pays for allocation and graph optimisation
    # and reports a speed two to four times below its own steady state.
    for _, item in loaded:
        probes.warm_up(item, pieces[0].rate)

    bench_jobs = args.jobs if args.jobs is not None else engines.cpu_thread_budget()
    bench_jobs = max(1, bench_jobs)

    for recipe in recipes:
        # Build tasks: (piece, item) pairs to preserve exact ordering
        tasks = [(piece, item) for piece in pieces for _, item in loaded]

        def eval_task(task):
            piece, item = task
            run = probes.run_all(item, piece.audio, piece.rate, recipe)
            run.material = piece.label
            run.speaker = piece.speaker
            return run

        if bench_jobs == 1 or len(tasks) <= 1:
            runs = [eval_task(t) for t in tasks]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=bench_jobs) as executor:
                runs = list(executor.map(eval_task, tasks))

        every += runs
        sections.append(
            report.render(report.aggregate(runs), f"{recipe.name} — {recipe.describe}")
        )
        sections.append(report.per_speaker(runs))
        if args.write and out_dir:
            first = pieces[0]
            _write_audio(out_dir / recipe.name, first.audio, first.rate, recipe, loaded)

    speed = [probes.throughput(item, pieces[0].rate) for _, item in loaded]
    every += speed
    sections.append(report.render(speed, "speed — repeats back to back, median of five"))

    sweep = [probes.preservation(item, pieces[0].rate) for _, item in loaded]
    every += sweep
    sections.append(
        report.render(sweep, "non-speech — a logarithmic sweep, not a voice")
    )

    missing = ("" if metrics.perceptual_available() else
               "\n_PESQ and STOI not measured: `pip install earshot[perceptual]`._\n")
    text = "\n".join(
        ["# earshot bench", "", f"Material: {source}", missing, "",
         report.legend(), ""] + sections
    )
    machine_readable = report.as_json(every, source)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.md").write_text(text, encoding="utf-8")
        (out_dir / "results.json").write_text(machine_readable, encoding="utf-8")
        print(f"wrote {out_dir / 'report.md'} and results.json")
    elif args.json:
        print(machine_readable)
    else:
        print(text)
    return 0


def _write_audio(directory: Path, clean, rate: int, recipe, loaded) -> None:
    """The damaged input and every engine's output, for listening.

    The clean original goes in too. Comparing a restoration against the
    damage flatters it; comparing against what it was trying to get back
    to does not.
    """
    if recipe.needs and not probes._have(recipe.needs):
        return
    broken = recipe.apply(clean, rate)
    audio_io.write(directory / "00-clean.wav", clean, rate)
    audio_io.write(directory / "01-damaged.wav", broken, rate)
    for index, (_, item) in enumerate(loaded, start=2):
        try:
            restored = item.engine.process(broken, rate)
        except Exception:
            continue
        audio_io.write(directory / f"{index:02d}-{item.engine.name}.wav", restored, rate)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
