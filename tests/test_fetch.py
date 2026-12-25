"""Weights arrive verified, or they do not arrive.

A model file that changed upstream turns every number ever measured with it
into a number about a different model, and nothing else in the system would
notice. So the checksum is the test.
"""

import hashlib
import http.client

import pytest

from earshot import fetch
from earshot.engines import EngineError


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("EARSHOT_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("EARSHOT_NO_DOWNLOAD", raising=False)
    return tmp_path


def _asset(tmp_path, payload=b"weights", name="model.bin"):
    source = tmp_path / "upstream.bin"
    source.write_bytes(payload)
    return fetch.Asset(name, source.as_uri(), hashlib.sha256(payload).hexdigest())


def test_a_good_file_is_fetched_once(cache, capsys):
    asset = _asset(cache)
    path = fetch.ensure(asset)
    assert path.read_bytes() == b"weights"
    assert "fetching model.bin" in capsys.readouterr().err

    # Second call is a verification, not a download.
    fetch.ensure(asset)
    assert "fetching" not in capsys.readouterr().err


def test_a_wrong_checksum_is_refused_and_not_left_behind(cache):
    asset = _asset(cache)
    wrong = fetch.Asset(asset.name, asset.url, "0" * 64)
    with pytest.raises(EngineError) as caught:
        fetch.ensure(wrong)
    assert "checksum is wrong" in str(caught.value)
    # Nothing usable is left: a bad file that stays would be picked up next run.
    assert not wrong.path.exists()


def test_a_corrupted_cached_file_is_replaced(cache, capsys):
    asset = _asset(cache)
    fetch.ensure(asset)
    asset.path.write_bytes(b"half a download")
    capsys.readouterr()
    assert fetch.ensure(asset).read_bytes() == b"weights"
    assert "does not match its checksum" in capsys.readouterr().err


def test_downloading_can_be_switched_off(cache, monkeypatch):
    monkeypatch.setenv("EARSHOT_NO_DOWNLOAD", "1")
    asset = _asset(cache)
    with pytest.raises(EngineError) as caught:
        fetch.ensure(asset)
    # The message has to be enough to do it by hand.
    assert "curl -L -o" in str(caught.value) and asset.url in str(caught.value)


def test_a_missing_source_fails_cleanly(cache):
    asset = fetch.Asset("gone.bin", "file:///no/such/file", "0" * 64)
    with pytest.raises(EngineError) as caught:
        fetch.ensure(asset)
    assert "could not fetch" in str(caught.value)


def test_a_download_cut_short_is_retried_not_reported_as_a_new_model(cache, monkeypatch, capsys):
    """On Colab the 6.2 GB AudioSR checkpoint arrived with a wrong digest
    while the same pinned revision verified on the Mac: the connection ended
    early and the short file was taken as whole. A body shorter than its
    Content-Length is a broken transfer, and is fetched again."""
    import io

    payload = b"weights" * 1000
    asset = fetch.Asset("big.bin", "https://example.invalid/big.bin",
                        hashlib.sha256(payload).hexdigest())
    calls = []

    class Response(io.BytesIO):
        def __init__(self, body):
            super().__init__(body)
            self.headers = {"Content-Length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(url, timeout=None):
        calls.append(url)
        return Response(payload[:100] if len(calls) == 1 else payload)

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    assert fetch.ensure(asset).read_bytes() == payload
    assert len(calls) == 2
    assert "cut short" in capsys.readouterr().err


class _Body:
    """A response whose reads are scripted: bytes are handed over, an
    exception is raised, a function is called."""

    def __init__(self, *steps, length=0):
        self.steps, self.headers = list(steps), {"Content-Length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, _):
        step = self.steps.pop(0) if self.steps else b""
        if isinstance(step, BaseException):
            raise step
        return step() if callable(step) else step


def _remote(monkeypatch, payload, *bodies):
    """An asset whose fetches are answered by ``bodies`` in turn."""
    answers = list(bodies)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda url, timeout=None: answers.pop(0))
    return fetch.Asset("big.bin", "https://example.invalid/big.bin",
                       hashlib.sha256(payload).hexdigest()), answers


def test_two_processes_can_fetch_the_same_file(cache, monkeypatch):
    """Both wrote to "big.bin.part": the second truncated what the first had
    written, moved it into place, and the first went on writing into it."""
    asset, _ = _remote(
        monkeypatch, b"weights",
        _Body(b"wei", lambda: fetch.ensure(asset) and b"ghts", length=7),
        _Body(b"weights", length=7),
    )
    assert fetch.ensure(asset).read_bytes() == b"weights"
    assert [p.name for p in asset.path.parent.iterdir()] == ["big.bin"]


def test_a_file_another_process_just_fetched_is_not_deleted(cache, monkeypatch):
    """Checking 6 GB takes seconds. A good file that arrived meanwhile was
    deleted on the verdict about the one it replaced."""
    asset, _ = _remote(monkeypatch, b"weights", _Body(
        lambda: asset.path.read_bytes(), length=7))
    asset.path.write_bytes(b"half a download")
    check = fetch.digest

    def digest(path):
        found = check(path)
        if path == asset.path:
            path.write_bytes(b"weights")
        return found

    monkeypatch.setattr(fetch, "digest", digest)
    assert fetch.ensure(asset).read_bytes() == b"weights"


def test_an_interrupted_fetch_leaves_nothing_behind(cache, monkeypatch):
    asset, _ = _remote(monkeypatch, b"weights", _Body(b"wei", KeyboardInterrupt(), length=7))
    with pytest.raises(KeyboardInterrupt):
        fetch.ensure(asset)
    assert list(asset.path.parent.iterdir()) == []


@pytest.mark.parametrize("broken", [ConnectionResetError("reset by peer"), TimeoutError("timed out"),
                                    http.client.IncompleteRead(b"wei")])
def test_a_connection_that_breaks_is_fetched_again(cache, monkeypatch, capsys, broken):
    asset, _ = _remote(monkeypatch, b"weights", _Body(b"wei", broken, length=7),
                       _Body(b"weights", length=7))
    assert fetch.ensure(asset).read_bytes() == b"weights"
    assert "cut short" in capsys.readouterr().err


@pytest.fixture
def upstream():
    """A web server on this machine: /gone answers 404, /stalls stops half way."""
    import http.server
    import threading

    asked, done = [], threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            if self.path == "/gone":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", "7")
            self.end_headers()
            self.wfile.write(b"wei")
            done.wait(30)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", asked
    done.set()
    server.shutdown()
    server.server_close()


def test_a_file_that_is_not_there_is_asked_for_once(cache, upstream):
    url, asked = upstream
    with pytest.raises(EngineError, match="404"):
        fetch.ensure(fetch.Asset("gone.bin", f"{url}/gone", "0" * 64))
    assert asked == ["/gone"]


def test_a_stalled_connection_is_given_up_on(cache, upstream, monkeypatch):
    """Nothing had a time limit: a server that went quiet held a run for ever."""
    import threading

    url, asked = upstream
    monkeypatch.setattr(fetch, "SILENCE_S", 0.1, raising=False)
    said = []

    def run():
        try:
            fetch.ensure(fetch.Asset("slow.bin", f"{url}/stalls", "0" * 64))
        except EngineError as exc:
            said.append(str(exc))

    waiting = threading.Thread(target=run, daemon=True)
    waiting.start()
    waiting.join(5)
    assert not waiting.is_alive(), "still waiting for a server that stopped sending"
    assert len(asked) == fetch.ATTEMPTS and "keeps dropping" in said[0]
