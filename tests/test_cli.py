"""The command has to work on a machine with nothing installed."""

from earshot import cli


def test_bench_runs_with_no_material_and_no_engines(capsys):
    assert cli.main(["bench", "--seconds", "3", "--damage", "hiss"]) == 0
    out = capsys.readouterr().out
    assert "earshot bench" in out
    assert "synthetic material" in out
    assert "passthrough" in out


def test_damages_lists_the_recipes(capsys):
    assert cli.main(["damages"]) == 0
    out = capsys.readouterr().out
    assert "narrowband-voip" in out and "needs ffmpeg" in out


def test_report_is_written_to_a_directory(tmp_path, capsys):
    assert cli.main(["bench", "--seconds", "3", "--damage", "clean",
                     "--out", str(tmp_path), "--write"]) == 0
    report = tmp_path / "report.md"
    assert report.exists() and "origin" in report.read_text()
    assert (tmp_path / "clean" / "00-clean.wav").exists()


def test_an_unloadable_engine_fails_loudly(capsys):
    assert cli.main(["bench", "--engine", "vst3:/ei/ole.vst3", "--seconds", "2"]) == 2
    assert "no plug-in at" in capsys.readouterr().err


def test_scoreboard_reads_stored_results(tmp_path, capsys):
    """Results accumulate over months and machines; the summary is generated
    from them so it cannot drift from the numbers it claims to summarise."""
    assert cli.main(["bench", "--seconds", "3", "--damage", "hiss",
                     "--out", str(tmp_path)]) == 0
    capsys.readouterr()
    assert cli.main(["scoreboard", str(tmp_path / "results.json")]) == 0
    out = capsys.readouterr().out
    assert "passthrough" in out and "hiss" in out and "recovered" in out


def test_scoreboard_says_so_when_there_is_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["scoreboard"]) == 1
    assert "no results found" in capsys.readouterr().err


def test_per_speaker_tables_name_the_losing_voice(tmp_path, capsys):
    """A mean plus a spread says an engine is inconsistent; this says on whom."""
    import numpy as np
    import soundfile as sf

    from earshot import probes

    rate = 48000
    for name in ("alpha take.wav", "beta take.wav"):
        sf.write(tmp_path / name, probes.default_material(rate, 20.0), rate)

    assert cli.main(["bench", "--input", str(tmp_path), "--seconds", "4",
                     "--excerpts", "4", "--damage", "hiss",
                     "--engine", "passthrough:3"]) == 0
    out = capsys.readouterr().out
    assert "per speaker" in out
    assert "alpha" in out and "beta" in out


def test_restore_writes_beside_the_input_and_never_over_it(tmp_path, capsys):
    import numpy as np
    import soundfile as sf

    from earshot import probes

    rate = 48000
    source = tmp_path / "take.wav"
    sf.write(source, probes.default_material(rate, 3.0), rate)

    assert cli.main(["restore", str(source), "--engine", "passthrough:3"]) == 0
    # Not glob: "[" is a character class, and the engine name is in brackets.
    written = [p for p in tmp_path.iterdir() if p.name.startswith("take [")]
    assert len(written) == 1
    assert sf.info(str(written[0])).frames == sf.info(str(source)).frames
    out = capsys.readouterr().out
    assert "realtime" in out and "floor" in out


def test_restore_refuses_to_overwrite(tmp_path, capsys):
    import soundfile as sf

    from earshot import probes

    source = tmp_path / "take.wav"
    sf.write(source, probes.default_material(48000, 2.0), 48000)
    code = cli.main(["restore", str(source), "-o", str(source),
                     "--engine", "passthrough"])
    assert code == 2
    assert "refusing to write over" in capsys.readouterr().err


def test_restore_reports_a_bad_engine_before_reading_anything(tmp_path, capsys):
    assert cli.main(["restore", str(tmp_path), "--engine", "nope"]) == 2
    assert "nope" in capsys.readouterr().err


def test_restore_directory_continues_past_a_bad_file(tmp_path, capsys):
    """A batch is hours of work: one unreadable file fails that file, not
    the batch, and the failure is named at the end."""
    import soundfile as sf

    from earshot import probes

    rate = 48000
    good = tmp_path / "good.wav"
    sf.write(good, probes.default_material(rate, 2.0), rate)
    (tmp_path / "broken.wav").write_bytes(b"this is not audio")

    code = cli.main(["restore", str(tmp_path), "--engine", "passthrough"])
    assert code == 1
    err = capsys.readouterr().err
    assert "broken.wav" in err and "failed" in err
    written = [p for p in tmp_path.iterdir() if p.name.startswith("good [")]
    assert len(written) == 1


def test_restore_directory_refuses_colliding_output_names(tmp_path, capsys):
    """Two session folders each holding a "host.wav" would write the same
    target; that is found before anything is processed, not after."""
    import soundfile as sf

    from earshot import probes

    rate = 48000
    for folder in ("session-a", "session-b"):
        (tmp_path / folder).mkdir()
        sf.write(tmp_path / folder / "host.wav",
                 probes.default_material(rate, 2.0), rate)
    out_dir = tmp_path / "out"

    code = cli.main(["restore", str(tmp_path), "-o", str(out_dir),
                     "--engine", "passthrough"])
    assert code == 2
    assert "would both write" in capsys.readouterr().err
    assert not list(out_dir.glob("*.wav"))


def test_restore_directory_does_not_ingest_its_own_output(tmp_path, capsys):
    """Restoring a directory twice must not compound: "take [passthrough].wav"
    is a result, not an input, or the second run would restore it into
    "take [passthrough] [passthrough].wav", and so on."""
    import soundfile as sf

    from earshot import probes

    rate = 48000
    sf.write(tmp_path / "take.wav", probes.default_material(rate, 2.0), rate)
    assert cli.main(["restore", str(tmp_path), "--engine", "passthrough"]) == 0
    assert cli.main(["restore", str(tmp_path), "--engine", "passthrough"]) == 0
    capsys.readouterr()
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["take [passthrough].wav", "take.wav"]


def test_restore_directory_continues_past_an_unwritable_target(tmp_path, capsys):
    """The per-file guard covers writing, not just reading and processing:
    an unwritable target fails that file, the rest of the batch runs."""
    import soundfile as sf

    from earshot import probes

    rate = 48000
    sf.write(tmp_path / "good.wav", probes.default_material(rate, 2.0), rate)
    sf.write(tmp_path / "block.wav", probes.default_material(rate, 2.0), rate)
    (tmp_path / "block [passthrough].wav").mkdir()  # a directory: not writable

    code = cli.main(["restore", str(tmp_path), "--engine", "passthrough"])
    assert code == 1
    err = capsys.readouterr().err
    assert "block.wav" in err and "failed" in err
    written = [p for p in tmp_path.iterdir() if p.name.startswith("good [")]
    assert len(written) == 1 and written[0].is_file()


def test_restore_streams_a_file_longer_than_one_chunk(tmp_path, capsys):
    """End to end through the command: a multi-chunk file comes out
    identical to the array chunker it replaces."""
    import numpy as np
    import soundfile as sf

    from earshot import engines

    rate = 48000
    rng = np.random.default_rng(17)
    x = (rng.standard_normal(int(2.7 * rate)) * 0.05).astype(np.float32)
    source = tmp_path / "take.wav"
    sf.write(source, x, rate)

    assert cli.main(["restore", str(source), "--engine", "passthrough:3",
                     "--chunk", "1", "--overlap", "0.25"]) == 0
    written = [p for p in tmp_path.iterdir() if p.name.startswith("take [")]
    assert len(written) == 1

    on_disk, _ = sf.read(source, dtype="float32")
    spec = engines.load("passthrough:3")
    expected = engines.process_in_chunks(spec.engine, on_disk, rate,
                                         chunk_seconds=1.0, overlap_seconds=0.25)
    got, got_rate = sf.read(written[0], dtype="float32")
    assert got_rate == rate and len(got) == len(expected)
    np.testing.assert_allclose(got, expected, atol=2**-22)
    assert "realtime" in capsys.readouterr().out


def test_an_unknown_damage_is_an_error_not_a_traceback(capsys):
    assert cli.main(["bench", "--damage", "nope", "--seconds", "2"]) == 2
    err = capsys.readouterr().err
    assert "unknown damage 'nope'" in err and "hiss" in err
