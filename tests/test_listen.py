"""The listening page: matched levels, and every take reachable by path."""

import json

import numpy as np
import pytest
import soundfile as sf

from earshot import listen, probes
from earshot.cli import main

RATE = 48000


def _set(tmp_path):
    speech = probes.default_material(RATE, 2.0)
    folder = tmp_path / "hum"
    folder.mkdir()
    sf.write(folder / "00-ref.wav", speech, RATE)
    sf.write(folder / "01-quieter.wav", speech * 0.5, RATE)
    (folder / "about.json").write_text(json.dumps(
        {"title": "Hurina", "takes": {"01-quieter.wav": {"label": "Hiljaisempi"}}}))
    # A folder with one take is not a comparison.
    (tmp_path / "alone").mkdir()
    sf.write(tmp_path / "alone" / "00.wav", speech, RATE)
    return tmp_path


def test_takes_are_matched_to_the_first(tmp_path):
    data = listen.manifest(_set(tmp_path))
    assert [c["id"] for c in data] == ["hum"]
    ref, quieter = data[0]["takes"]
    assert ref["match_db"] == 0.0
    assert abs(quieter["match_db"] - 20 * np.log10(2)) < 0.1
    assert quieter["label"] == "Hiljaisempi"
    assert quieter["file"] == "hum/01-quieter.wav"


def test_the_page_carries_the_manifest(tmp_path):
    assert main(["listen", str(_set(tmp_path)), "--title", "Koe"]) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<title>Koe</title>" in page
    assert "hum/01-quieter.wav" in page
    assert "__DATA__" not in page


def test_a_sample_has_an_id_of_its_own(tmp_path):
    """"Kohta 1:52" was on two pages with different takes; the listener asked for an ID
    so that both sides know which sample is meant (2026-12-27)."""
    first = _set(tmp_path)
    sample = listen.manifest(first)[0]["sample"]
    assert len(sample) == 4 and not set(sample) - set(listen.SAMPLE_LETTERS)
    (tmp_path / "hum").rename(tmp_path / "renamed")
    assert listen.manifest(first)[0]["sample"] == sample  # the sound's, not the folder's
    audio, rate = sf.read(tmp_path / "renamed" / "01-quieter.wav")
    sf.write(tmp_path / "renamed" / "01-quieter.wav", audio * 0.9, rate)
    assert listen.manifest(first)[0]["sample"] != sample


def test_the_page_shows_the_id_and_sends_it_with_a_pick(tmp_path):
    assert main(["listen", str(_set(tmp_path))]) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert listen.manifest(tmp_path)[0]["sample"] in page
    assert "cmp.sample + \" · \" + cmp.title" in page
    assert "sample: this.sampleOf(takeIndex)" in page


def test_the_page_starts_blind(tmp_path):
    """Takes are heard before they are named: a label is a bias, and the
    first impressions of the new candidates were taken with names showing
    (2026-10-03). Sokko starts on, under a storage key no earlier page used,
    so a browser that remembered "off" from before starts blind too."""
    assert main(["listen", str(_set(tmp_path))]) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'id="sw-blind" aria-pressed="true"' in page
    assert "blind: true" in page
    assert 'bindSwitch("sw-blind", "blind", "blind-default-on")' in page


def test_every_take_can_be_picked_as_best(tmp_path):
    assert main(["listen", str(_set(tmp_path))]) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'pick.className = "pick " + kind' in page
    assert 'fetch("vote"' in page


def _post(port, body: bytes):
    import urllib.error
    import urllib.request

    request = urllib.request.Request(f"http://127.0.0.1:{port}/vote", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def test_the_server_keeps_each_pick_with_what_was_hidden(tmp_path, capsys):
    """A pick is only worth something if it says what was really picked and
    whether its name was showing; the page sends both, the file keeps them."""
    import threading
    import urllib.request

    folder = _set(tmp_path)
    listen.build(folder)
    server = listen.serve(folder, port=0, host="127.0.0.1")
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        vote = {"comparison": "hum", "file": "hum/01-quieter.wav", "label": "Hiljaisempi",
                "shown_as": "Otto A", "blind": True, "sample": "7QFK-A"}
        assert _post(port, json.dumps(vote).encode()) == 204
        assert _post(port, json.dumps({**vote, "sample": ["7QFK"]}).encode()) == 400
        assert _post(port, b"not json") == 400
        assert _post(port, json.dumps({"comparison": "hum"}).encode()) == 400
        assert _post(port, b"{" + b" " * 20000 + b"}") == 413
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/index.html") as page:
            assert page.status == 200
    finally:
        server.shutdown()
    lines = (folder / "votes.jsonl").read_text().splitlines()
    assert len(lines) == 1
    kept = json.loads(lines[0])
    assert kept["file"] == "hum/01-quieter.wav" and kept["blind"] is True
    assert kept["at"].endswith("Z")
    assert kept["sample"] == "7QFK-A"
    assert main(["votes", str(folder)]) == 0
    assert "7QFK-A" in capsys.readouterr().out


def test_votes_summarise_the_latest_pick_per_comparison(tmp_path, capsys):
    (tmp_path / "votes.jsonl").write_text("\n".join(json.dumps(v) for v in [
        {"comparison": "hum", "file": "hum/01-a.wav", "label": "A", "shown_as": "Otto B",
         "blind": True, "at": "2026-10-03T10:00:00Z"},
        {"comparison": "hum", "file": "hum/02-b.wav", "label": "B", "shown_as": "Otto A",
         "blind": True, "at": "2026-10-03T10:05:00Z"},
    ]) + "\n")
    assert main(["votes", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "hum" in out and "B" in out and "blind" in out


def test_the_reference_cannot_be_picked(tmp_path):
    """The reference is the original before damage, best by definition; a
    Paras button on it asked a question with no answer (owner, 2026-10-03)."""
    assert main(["listen", str(_set(tmp_path))]) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'if (takeIndex !== 0) row.append(button("best", words.best), button("worst", words.worst))' in page


def test_a_single_take_is_judged_against_the_reference(tmp_path):
    """With one take "Paras" had nothing to be best of (the owner, 2026-12-27)."""
    assert main(["listen", str(_set(tmp_path))]) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'const only = this.cmp.takes.length === 2;' in page
    assert 'only ? "Parempi" : "Paras"' in page and 'only ? "Huonompi" : "Huonoin"' in page
    assert "Onko otto A parempi vai huonompi kuin referenssi?" in page


def test_the_worst_take_can_be_picked_too(tmp_path, capsys):
    """The owner's notes on the pp53 set were as often "terrible" as "best":
    the broken UniverSR takes, heard blind. A worst pick is kept beside the
    best, per comparison, and summarised separately."""
    assert main(["listen", str(_set(tmp_path))]) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'button("worst", words.worst)' in page and "kind: kind" in page
    (tmp_path / "votes.jsonl").write_text("\n".join(json.dumps(v) for v in [
        {"comparison": "hum", "file": "hum/01-a.wav", "label": "A", "shown_as": "Otto A",
         "blind": True, "kind": "best", "at": "2026-10-03T10:00:00Z"},
        {"comparison": "hum", "file": "hum/02-b.wav", "label": "B", "shown_as": "Otto B",
         "blind": True, "kind": "worst", "at": "2026-10-03T10:01:00Z"},
    ]) + "\n")
    picked = listen.votes(tmp_path)
    assert {(v["kind"], v["label"]) for v in picked} == {("best", "A"), ("worst", "B")}
    assert main(["votes", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "best" in out and "worst" in out


def test_listening_shortcuts_keep_modified_and_control_keys_with_host():
    import shutil
    import subprocess
    import pytest
    from pathlib import Path

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for actual listening-page handler acceptance")
    subprocess.run([node, str(Path(__file__).with_name("listen_shortcuts.mjs"))], check=True)


@pytest.fixture
def ask(tmp_path):
    """Send one raw request to a server on this machine; the status it answers with."""
    import socket
    import threading

    server = listen.serve(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send(*headers, body=b"", line="POST /vote HTTP/1.1"):
        with socket.create_connection(server.server_address[:2], timeout=5) as c:
            c.sendall("\r\n".join([line, *headers, "", ""]).encode() + body)
            return int(c.recv(100).split()[1])

    yield send
    server.shutdown()
    server.server_close()


VOTE = json.dumps({"comparison": "a", "file": "a/01.wav", "label": "L", "shown_as": "Otto A",
                   "blind": True}).encode()


def test_only_this_machine_can_listen_unless_told_otherwise(tmp_path):
    """The recordings are people's voices; until 2026-12-24 every network got them."""
    server = listen.serve(tmp_path, port=0)
    server.server_close()
    assert server.server_address[0] == "127.0.0.1"


@pytest.mark.parametrize("length", ["-1", "abc", "", "5000"])
def test_a_length_that_makes_no_sense_is_answered(ask, tmp_path, length):
    assert ask("Host: here:1", f"Content-Length: {length}", body=VOTE) in (400, 413)
    assert not (tmp_path / "votes.jsonl").exists()


def test_another_site_cannot_vote(ask, tmp_path):
    length = f"Content-Length: {len(VOTE)}"
    assert ask("Host: here:1", "Origin: http://elsewhere.example", length, body=VOTE) == 403
    assert not (tmp_path / "votes.jsonl").exists()
    assert ask("Host: here:1", "Origin: http://here:1", length, body=VOTE) == 204
    assert ask("Host: here:1", length, body=VOTE) == 204


@pytest.mark.parametrize("name", ["rebound.example", "rebound.example:80", "127.0.0.1.rebound.example",
                                  "rebound.example.", "[", "a@rebound.example"])
def test_another_sites_name_does_not_open_the_recordings(ask, tmp_path, name):
    """DNS rebinding: a site the listener has open points its own name at
    127.0.0.1, and the browser then lets that site read what is served here.
    Only the Host header tells: it still says the site's name."""
    (tmp_path / "take.wav").write_bytes(b"a voice")
    assert ask(f"Host: {name}", line="GET /take.wav HTTP/1.1") == 403
    assert ask(f"Host: {name}", line="HEAD /take.wav HTTP/1.1") == 403
    assert ask(f"Host: {name}", f"Origin: http://{name}", f"Content-Length: {len(VOTE)}",
               body=VOTE) == 403
    assert not (tmp_path / "votes.jsonl").exists()


@pytest.mark.parametrize("name", ["localhost:8000", "127.0.0.1:8000", "[::1]:8000", "192.168.1.20:8000",
                                  "100.64.0.7", "studio:8000", "Studio.local:8000"])
def test_this_machines_own_names_open_the_page(ask, tmp_path, name):
    (tmp_path / "take.wav").write_bytes(b"a voice")
    assert ask(f"Host: {name}", line="GET /take.wav HTTP/1.1") == 200


def test_a_full_name_opens_the_page_when_it_is_served_under_it():
    assert listen._is_ours("Studio.example:8000", host="studio.example")
    assert not listen._is_ours("studio.example:8000", host="0.0.0.0")


@pytest.mark.parametrize("wrong", [{"comparison": []}, {"comparison": 3}, {"file": None},
                                   {"label": {}}, {"shown_as": 1}, {"blind": "yes"}, {"page": []}])
def test_a_pick_of_the_wrong_kind_is_refused(ask, tmp_path, wrong):
    """One pick whose comparison was a list was kept, and from then on
    `earshot votes` could not read any of them."""
    body = json.dumps({**json.loads(VOTE), **wrong}).encode()
    assert ask("Host: here:1", f"Content-Length: {len(body)}", body=body) == 400
    assert listen.votes(tmp_path) == []


def test_a_pick_cannot_write_to_the_terminal_that_lists_it(ask, tmp_path, capsys):
    """`earshot votes` prints labels; an escape sequence in one is a command
    to the terminal. Dropped rather than refused, so no pick is lost."""
    body = json.dumps({**json.loads(VOTE), "label": "\x1b]0;hello\x07 \ud800\x9b2J5\u00a0dB"}).encode()
    assert ask("Host: here:1", f"Content-Length: {len(body)}", body=body) == 204
    assert main(["votes", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "]0;hello 2J5\u00a0dB" in out
    assert not any(c in out for c in "\x1b\x07\x9b")


@pytest.fixture
def impatient(monkeypatch):
    monkeypatch.setattr(listen, "SILENCE_S", 0.2)


def test_a_silent_connection_is_closed(impatient, ask):
    """Each connection holds a thread. One that promised a pick and never sent
    it held its thread for as long as it liked."""
    with pytest.raises((IndexError, ConnectionResetError)):  # closed without an answer
        ask("Host: here:1", "Content-Length: 100", body=b"{")


def test_a_label_cannot_break_the_page(tmp_path):
    """After "<!--<script" a browser reads past the closing </script> tag, so
    nothing on the page ran."""
    folder = _set(tmp_path)
    about = json.loads((folder / "hum" / "about.json").read_text())
    about["title"] = "<!--<script>"
    (folder / "hum" / "about.json").write_text(json.dumps(about))
    page = listen.build(folder).read_text(encoding="utf-8")
    line = next(x for x in page.splitlines() if x.startswith("const DATA = "))
    assert "<" not in line
    assert json.loads(line.removeprefix("const DATA = ").rstrip(";"))[0]["title"] == "<!--<script>"


MARK = {"comparison": "hum", "file": "hum/01-quieter.wav", "label": "Hiljaisempi",
        "shown_as": "Otto A", "blind": True, "sample": "7QFK-A"}


def test_a_page_can_ask_for_a_score_of_every_take(tmp_path):
    """Best and worst say who won, not by how much nor why (the owner, 2026-12-28)."""
    assert main(["listen", str(_set(tmp_path)), "--scores"]) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "const SCORES = true;" in page and '"kurina"' in page
    assert main(["listen", str(tmp_path)]) == 0
    assert "const SCORES = false;" in (tmp_path / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize(("mark", "status"), [
    ({"kind": "score", "value": 72}, 204), ({"kind": "score", "value": 101}, 400),
    ({"kind": "score", "value": True}, 400), ({"kind": "score"}, 400),
    ({"kind": "tag", "tag": "kurina", "on": True, "time": 5.6}, 204),
    ({"kind": "tag", "tag": "kurina", "on": False}, 204),
    ({"kind": "tag", "tag": "rm -rf", "on": True}, 400),
    ({"kind": "tag", "tag": "kurina", "on": 1}, 400),
    ({"kind": "tag", "tag": "kurina", "on": True, "time": "5"}, 400),
    ({"kind": "tag", "tag": "kurina", "on": True, "time": float("nan")}, 400),
])
def test_scores_and_faults_are_kept_or_refused(ask, tmp_path, mark, status):
    body = json.dumps({**MARK, **mark}).encode()
    assert ask("Host: here:1", f"Content-Length: {len(body)}", body=body) == status
    kept = listen.votes(tmp_path)
    assert len(kept) == (status == 204)
    if kept:
        assert {k: kept[0][k] for k in mark} == mark


def test_versions_are_summed_up_by_their_place_beside_each_other(tmp_path, capsys):
    """"Relative position is more important than abs score" (the owner, 2026-12-28)."""
    def mark(where, label, when, **more):
        return {**MARK, "comparison": where, "file": f"{where}/{label}.wav", "label": label,
                "at": f"2026-12-28T10:00:{when:02d}Z", **more}

    (tmp_path / "votes.jsonl").write_text("\n".join(json.dumps(v) for v in [
        mark("one", "Uusi", 1, kind="score", value=10), mark("one", "Uusi", 2, kind="score", value=60),
        mark("two", "Uusi", 3, kind="score", value=20), mark("one", "dx", 4, kind="score", value=90),
        mark("two", "dx", 8, kind="score", value=30), mark("three", "Uusi", 9, kind="score", value=99),
        mark("one", "Vanha", 10, kind="score", value=60), mark("two", "Vanha", 11, kind="score", value=10),
        mark("one", "Uusi", 5, kind="tag", tag="kurina", on=True, time=5.6),
        mark("one", "Uusi", 6, kind="tag", tag="kohina", on=True),
        mark("one", "Uusi", 7, kind="tag", tag="kohina", on=False),
    ]) + "\n")
    assert main(["votes", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    # "three" has nothing beside it, so it says nothing; a tie shares the place.
    assert "place 1.0, 0 behind the best: dx (2 comparisons)" in out
    assert "place 2.2, 20 behind the best: Uusi (2 comparisons)" in out
    assert "place 2.8, 25 behind the best: Vanha (2 comparisons)" in out
    assert out.index(": dx") < out.index(": Uusi") < out.index(": Vanha")
    assert "kurina at 5.6 s" in out and "kohina" not in out
