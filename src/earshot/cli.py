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
import contextlib
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import audio as audio_io, memory
from . import degrade, engines, hosts, material, metrics, probes, ready, report, speech
from .engines import audiocpp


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
             "responsive CPU budget leaving 1 core free). audio.cpp calls are "
             "counted apart, from this machine's memory: see EARSHOT_AUDIOCPP_CALLS",
    )
    restore.add_argument(
        "--parallel", metavar="N", type=int, default=None,
        help="chunks of one file processed at once (default: as many as this "
             "machine's cores and memory allow, shared by the files of a folder; "
             "1 keeps them in series, which "
             "is what an engine that pipelines its own halves does anyway)",
    )
    restore.add_argument(
        "--progress", action="store_true",
        help="for a program that runs this one: PROGRESS lines, and one line of "
             "JSON for each file saying what was done to it",
    )
    restore.add_argument(
        "--no-download", action="store_true",
        help="fail rather than fetch weights that are missing; see check",
    )
    restore.add_argument(
        "--speech", metavar="JSON",
        help='when the owner of this microphone speaks, {"speech": [[start, end], ...]} in '
             "seconds, from a program that hears every microphone. route then restores that, "
             "and turns the rest down as far as the background went",
    )
    restore.set_defaults(func=_restore)

    check = sub.add_parser(
        "check", help="whether an engine can run here, and what it would download first")
    check.add_argument("--engine", metavar="SPEC", default="route")
    check.add_argument("--json", action="store_true", help="the same for a program to read")
    check.set_defaults(func=_check)

    verify = sub.add_parser(
        "verify", help="what a restored file lost and made up, against its recording")
    verify.add_argument("recording", metavar="WAV")
    verify.add_argument("restored", metavar="RESTORED")
    verify.add_argument("--voices-lost", type=int, default=0, metavar="N",
                        help="pass with up to this many lost sounds of a voice (default: 0)")
    verify.add_argument("--made-up", type=float, default=1.0, metavar="SECONDS",
                        help="pass with up to this much sound where the recording is silent "
                             "(default: 1; the best so far on a 56-minute call is 0.9)")
    verify.add_argument("--transcriber", metavar="COMMAND",
                        help="a program that prints what it hears in the WAV file it is given; "
                             "names the words that changed")
    verify.add_argument("--words-changed", type=float, metavar="PER CENT",
                        help="with --transcriber: pass with up to this many changed words")
    verify.add_argument("--same-voice", type=float, metavar="LEAST",
                        help="pass when the speaker is at least this alike, 1 being the same "
                             "(needs earshot[speaker])")
    verify.add_argument("--json", action="store_true", help="the same for a program to read")
    verify.set_defaults(func=_verify)

    order = sub.add_parser(
        "rank", help="put restored versions in order, and say which to listen to")
    order.add_argument("recording", metavar="WAV")
    order.add_argument("candidates", metavar="RESTORED", nargs="+")
    order.add_argument("--json", action="store_true", help="the same for a program to read")
    order.set_defaults(func=_rank)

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
    listen.add_argument("--scores", action="store_true",
                        help="ask where every take is beside the others and what is wrong "
                             "with it, instead of the best and the worst")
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


def _rank(args) -> int:
    from . import rank

    try:
        ranked = rank.rank(args.recording, args.candidates)
    except (OSError, ValueError, RuntimeError, engines.EngineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps([r._asdict() for r in ranked], ensure_ascii=False))
        return 0
    several = sum(r.close for r in ranked) > 1
    for r in ranked:
        print(f"{r.score:.2f}  {r.path}{'  listen: too close to call' if several and r.close else ''}")
    return 0


def _verify(args) -> int:
    from . import verify

    words = share = alike = None
    try:
        found = verify.compare(args.recording, args.restored)
        if args.transcriber:
            was, now = (verify.transcribe(args.transcriber, path)
                        for path in (args.recording, args.restored))
            words, share = verify.changed_words(was, now), verify.words_changed(was, now)
        if args.same_voice is not None:
            alike = verify.same_voice(args.recording, args.restored)
    except (OSError, ValueError, RuntimeError, engines.EngineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    passed = (len(found.voices_lost) <= args.voices_lost and found.made_up_s <= args.made_up
              and (args.words_changed is None or share is None or share <= args.words_changed)
              and (alike is None or alike >= args.same_voice))
    if args.json:
        print(json.dumps({**found._asdict(), "words": words, "words_changed_percent": share,
                          "same_voice": alike, "passed": passed}, ensure_ascii=False))
        return 0 if passed else 1
    for kind, sounds in (("a voice", found.voices_lost), ("no voice", found.other_lost)):
        for at, seconds in sounds:
            print(f"lost at {int(at // 60)}:{at % 60:04.1f}, {seconds:.2f} s, {kind}")
    for was, now in words or []:
        print(f"heard differently: {was or '(nothing)'} -> {now or '(nothing)'}")
    if share is not None:
        print(f"{share:.1f} % of the words were heard differently")
    if args.same_voice is not None:
        print("the voice: " + ("too little speech to tell" if alike is None else f"{alike:.2f} alike"))
    print(f"{'passed' if passed else 'FAILED'}: lost {len(found.voices_lost)} sounds of a voice "
          f"and {len(found.other_lost)} others; made up {found.made_up_s:.2f} s of the "
          f"{found.silent_s:.0f} s of silence; loud parts {found.level_db:+.1f} dB")
    return 0 if passed else 1


def _damages(_args) -> int:
    for recipe in degrade.RECIPES:
        needs = f"  (needs {recipe.needs})" if recipe.needs else ""
        print(f"{recipe.name:18s} {recipe.describe}{needs}")
    return 0


def _check(args) -> int:
    import json

    found = ready.check(args.engine)
    if args.json:
        print(json.dumps(found, ensure_ascii=False))
    else:
        size = found["download_bytes"]
        megabytes = "an unknown size" if size is None else f"{size / 1e6:.0f} MB"
        print(f"{args.engine}: " + ("can run here" if found["usable"] else "cannot run here"))
        for problem in found["problems"]:
            print(f"  {problem}")
        if found["missing"]:
            print(f"  downloads {megabytes} on first use:")
            for asset in found["missing"]:
                print(f"    {asset['name']}  {asset['about']}")
    return 0 if found["usable"] else 1


@contextlib.contextmanager
def _stoppable():
    """SIGTERM ends the work as an error would: child programs stop, temporary files go."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(*_):
        audiocpp.stop()
        raise SystemExit(128 + signal.SIGTERM)

    before = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before)


def _restore(args) -> int:
    """Process real material rather than a damaged excerpt.

    The bench measures; this is the same engines pointed at a file someone
    actually wants fixed. Two rules it will not break: the input is never
    written over, and the output keeps the input's length and sample rate —
    the same contract the bench enforces, because an engine that shifts a
    file is useless to an editor no matter how it scores.
    """
    if args.no_download:
        os.environ["EARSHOT_NO_DOWNLOAD"] = "1"
    source = Path(args.input)
    said = hosts.Reporter(args.progress)
    if not source.exists():
        return _refuse(said, f"no such path: {source}")
    if args.parallel is not None and args.parallel < 1:
        return _refuse(said, "--parallel is how many chunks of a file run at once; 1 or more")
    try:
        loaded = engines.load(args.engine)
    except engines.EngineError as exc:
        return _refuse(said, f"{args.engine}: {exc}")
    files = material.recordings(source)
    if not files:
        return _refuse(said, f"no recordings under {source}")
    args.turns = None
    if args.speech:
        if len(files) != 1 or not hasattr(loaded.engine, "settle"):
            return _refuse(said, "--speech is for one recording and --engine route")
        try:
            args.turns = speech.read(args.speech)
        except ValueError as exc:
            return _refuse(said, str(exc))
    try:
        plan = _targets(files, args.out, loaded.engine.name)
    except ValueError as exc:
        return _refuse(said, str(exc))

    said = hosts.Reporter(args.progress, len(plan))
    budget = args.workers if args.workers is not None else engines.cpu_thread_budget()
    workers = max(1, min(budget, len(plan)))
    if args.parallel is None:  # the files share what the machine can hold
        args.parallel = max(1, engines.chunks_at_once(loaded.engine) // workers)
    # What is left of the budget for work inside one chunk, such as the hum
    # search reading its candidate frequencies side by side.
    engines.note_chunks_side_by_side(workers * max(1, args.parallel))

    # One audio.cpp call holds a model and its workspace, so this machine's memory, not
    # its cores, decides how many of those run at once. Said out loud, because that is the
    # difference between a batch finishing and a small MacBook being killed.
    calls = memory.calls_at_once()
    models = ready.needs(args.engine).assets
    if (calls is not None and calls < workers
            and any(asset.name.startswith("audiocpp/") for asset in models)):
        said.say(f"{len(plan)} files, {workers} at a time; audio.cpp calls run {calls} at a "
                 f"time on this machine's memory")

    def one(pair: tuple[Path, Path]) -> Path | None:
        return _restore_file(*pair, loaded.engine, args, said)

    # A batch is hours of work, so one unreadable or unprocessable file
    # fails that file, not the batch: the rest are still restored and the
    # failures are listed at the end.
    try:
        with _stoppable():
            if workers == 1:
                failed = [one(pair) for pair in plan]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    try:
                        failed = list(pool.map(one, plan))
                    except BaseException:
                        audiocpp.stop()
                        pool.shutdown(wait=True, cancel_futures=True)
                        raise
    except BaseException as exc:
        said.event("stopped", error=f"{type(exc).__name__}: {exc}")
        raise
    failures = [path.name for path in failed if path]
    if failures:
        print(f"failed: {len(failures)} of {len(plan)} ({', '.join(failures)})", file=sys.stderr)
        return 1
    return 0


def _refuse(said: hosts.Reporter, why: str) -> int:
    print(f"error: {why}", file=sys.stderr)
    said.event("failed", error=why)
    return 2


def _targets(files: list[Path], out: str | None, engine: str) -> list[tuple[Path, Path]]:
    """Where each file goes, settled before anything is processed: two inputs that
    would write the same output (two session folders each holding a "host.wav", say)
    are found here, not after half the batch has run."""
    folder = Path(out) if out and len(files) > 1 else None
    plan = []
    claimed: dict[Path, Path] = {}
    for path in files:
        if folder:
            target = folder / path.name
        else:
            target = Path(out) if out else path.with_name(f"{path.stem} [{engine}].wav")
        if target.resolve() == path.resolve():
            raise ValueError(f"refusing to write over {path}")
        other = claimed.setdefault(target.resolve(), path)
        if other != path:
            raise ValueError(f"{path} and {other} would both write {target}")
        plan.append((path, target))
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    return plan


def _restore_file(path: Path, target: Path, engine, args, said: hosts.Reporter) -> Path | None:
    """Restore one file and say how it went; the path comes back if it failed."""
    started = time.perf_counter()
    try:
        total, rate = audio_io.length_of(path)
        before, after = metrics.DynamicsMeter(rate), metrics.DynamicsMeter(rate)
        blend, changed = hosts.Blend(rate), False
        first = 0

        def measure(start, incoming, outgoing):
            nonlocal changed
            before.add(incoming)
            after.add(outgoing)
            if args.progress:
                # Joining the chunks rounds the last bit of a float; 24 bits do not show it.
                changed = changed or bool(np.any(np.abs(outgoing - incoming) > 2**-24))
                blend.add(incoming, outgoing)
                done = (start + len(incoming)) / max(1, total)
                said.progress(path, first + (99 - first) * done, f"restoring {path.name}")

        # `route` chooses once per file, not once per chunk.
        settled = None
        if hasattr(engine, "settle"):
            said.progress(path, 0, f"listening to {path.name}")
            engine = settled = engine.settle(path, args.turns)
            first = hosts.LISTENING
        said.progress(path, first, f"restoring {path.name}")
        frames, rate = engines.process_file_in_chunks(
            engine, path, target, chunk_seconds=args.chunk,
            overlap_seconds=args.overlap, on_block=measure,
            parallel=args.parallel)
    except Exception as exc:
        print(f"error: {path.name}: {exc}", file=sys.stderr, flush=True)
        said.event("failed", input=str(path), engine=args.engine, error=str(exc))
        return path
    elapsed = time.perf_counter() - started
    b, a = before.result(), after.result()
    lines = [
        f"{path.name} -> {target.name}",
        (f"  {frames / rate / 60:.1f} min in {elapsed:.1f} s "
         f"({frames / rate / max(elapsed, 1e-9):.0f}x realtime)"),
        (f"  speech {b.speech:+.1f} -> {a.speech:+.1f} dBFS, "
         f"floor {b.floor:+.1f} -> {a.floor:+.1f} dBFS"),
        *([f"  route: {settled}"] if settled else []),
    ]
    said.say("\n".join(lines))
    said.progress(path, 100, f"restored {path.name}")
    if args.progress:
        said.event(
            "restored", input=str(path), output=str(target), engine=args.engine,
            weights=ready.weights(args.engine), changed=changed,
            model=settled.model if settled else args.engine,
            reason=settled.reason if settled else "asked for",
            steps=[{"name": name, "detail": f"in {count} of {settled.parts} parts"}
                   for name, count in settled.repaired.items() if count] if settled else [],
            # How much a mix with the input would lose, and whether that is little enough.
            blend_loss_db=round(blend.loss_db(), 1),
            blendable=blend.loss_db() > hosts.BLENDS_ABOVE_DB,
        )
    return None


def _listen(args) -> int:
    from . import listen

    directory = Path(args.directory)
    if not getattr(args, "no_build", False):
        print(f"wrote {listen.build(directory, title=args.title, scores=args.scores)}")
    if getattr(args, "serve", None):
        server = listen.serve(directory, port=args.serve, host=args.host)
        print(f"serving {directory} at http://{args.host}:{args.serve}/; picks go to {directory / 'votes.jsonl'}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


def _votes(args) -> int:
    from operator import eq, gt

    from . import listen

    picked = listen.votes(Path(args.directory))
    if not picked:
        print("no picks yet")
        return 0
    scores: dict[str, dict[str, int]] = {}
    for vote in picked:
        how = "blind" if vote.get("blind") else "names showing"
        what = vote["kind"]
        if what == "score":
            scores.setdefault(vote["comparison"], {})[vote["label"]] = vote["value"]
            what = f"score {vote['value']}"
        elif what == "tag":
            if not vote["on"]:
                continue
            what = vote["tag"] + (f" at {vote['time']:.1f} s" if "time" in vote else "")
        print(f"{vote['comparison']:28s} {what:6s} {vote.get('label', '?'):32s} "
              f"({how}, shown as {vote.get('shown_as', '?')}, sample {vote.get('sample', '?')}; {vote['picks']} picks, last {vote.get('at', '?')})")
    # Points mean different things from one clip to the next; places beside each other do not.
    beside: dict[str, list[tuple[float, int]]] = {}
    for given in scores.values():
        for label, value in given.items() if len(given) > 1 else ():
            above, level = (sum(op(v, value) for v in given.values()) for op in (gt, eq))
            beside.setdefault(label, []).append((above + (level + 1) / 2, max(given.values()) - value))
    for label, found in sorted(beside.items(), key=lambda one: sum(place for place, _ in one[1]) / len(one[1])):
        place, behind = (sum(column) / len(found) for column in zip(*found, strict=True))
        print(f"place {place:.1f}, {behind:.0f} behind the best: {label} ({len(found)} comparisons)")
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
