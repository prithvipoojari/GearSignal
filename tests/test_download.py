import gzip
from types import SimpleNamespace

import pytest

from gearsignal import download

META, REVIEWS = download.URLS
DATA = {
    META: gzip.compress(b'{"category":"electronics"}\n'),
    REVIEWS: gzip.compress(b'{"text":"mock review"}\n'),
}
TOTAL = sum(map(len, DATA.values()))


class Reply:
    def __init__(self, status, body=b"", **headers):
        self.status_code = status
        self.body = body
        self.headers = {"Content-Length": str(len(body)), **headers}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        assert self.status_code in (200, 206)

    def iter_content(self, chunk_size):
        assert 0 < chunk_size <= 8 * 1024**2
        yield self.body[:7]
        yield self.body[7:]


@pytest.fixture
def server(monkeypatch):
    # Replace all HTTP operations. Even a failed test cannot download the corpus.
    state = SimpleNamespace(free=download.RESERVE + TOTAL, calls=[], replies={}, heads={})

    def head(url, **options):
        name = url.rsplit("/", 1)[-1]
        state.calls.append(("HEAD", name))
        return state.heads.get(name, Reply(200, DATA[name]))

    def get(url, *, headers, stream, timeout):
        name = url.rsplit("/", 1)[-1]
        assert stream and headers["Accept-Encoding"] == "identity"
        state.calls.append(("GET", name, headers.get("Range")))
        return state.replies.get(name, Reply(200, DATA[name]))

    monkeypatch.setattr(download.requests, "head", head)
    monkeypatch.setattr(download.requests, "get", get)
    monkeypatch.setattr(download.shutil, "disk_usage", lambda path: state)
    return state


def test_space_preflight_before_any_get(tmp_path, server):
    server.free -= 1
    result = download.fetch(tmp_path, check_only=True)
    assert not result["enough_space"]
    assert result["remaining_bytes"] == TOTAL
    assert result["reserve_bytes"] == 8 * 1024**3
    assert server.calls == [("HEAD", META), ("HEAD", REVIEWS)]
    with pytest.raises(OSError, match="Insufficient"):
        download.fetch(tmp_path)
    assert all(call[0] == "HEAD" for call in server.calls)
    assert not list(tmp_path.iterdir())


def test_clean_download_and_repeat(tmp_path, server):
    result = download.fetch(tmp_path)
    assert result["enough_space"]
    assert server.calls == [
        ("HEAD", META), ("HEAD", REVIEWS), ("GET", META, None), ("GET", REVIEWS, None)
    ]
    for name, body in DATA.items():
        assert (tmp_path / name).read_bytes() == body
    server.calls.clear()
    assert download.fetch(tmp_path)["remaining_bytes"] == 0
    assert server.calls == [("HEAD", META), ("HEAD", REVIEWS)]


def test_interruption_then_resume_only_missing_bytes(tmp_path, server):
    body = DATA[META]
    partial = tmp_path / (META + ".part")
    server.replies[META] = Reply(200, body[:10], **{"Content-Length": str(len(body))})
    with pytest.raises(ValueError, match="Incomplete"):
        download.fetch(tmp_path)
    assert partial.read_bytes() == body[:10]
    assert not (tmp_path / META).exists()
    server.free -= 10
    server.replies[META] = Reply(206, body[10:], **{
        "Content-Range": f"bytes 10-{len(body) - 1}/{len(body)}",
    })
    assert download.fetch(tmp_path)["remaining_bytes"] == TOTAL - 10
    assert ("GET", META, "bytes=10-") in server.calls
    assert (tmp_path / META).read_bytes() == body
    assert not partial.exists()


@pytest.mark.parametrize("status", [200, 206])
def test_bad_range_preserves_partial(tmp_path, server, status):
    partial = tmp_path / (META + ".part")
    partial.write_bytes(DATA[META][:10])
    server.replies[META] = Reply(status, DATA[META], **{"Content-Range": "bytes 0-20/21"})
    with pytest.raises(ValueError, match="range"):
        download.fetch(tmp_path)
    assert partial.read_bytes() == DATA[META][:10]
    assert not (tmp_path / META).exists()


def test_bad_second_head_never_starts_first_transfer(tmp_path, server):
    server.heads[REVIEWS] = Reply(200, **{"Content-Length": ""})
    with pytest.raises(ValueError, match="Content-Length"):
        download.fetch(tmp_path)
    assert server.calls == [("HEAD", META), ("HEAD", REVIEWS)]


def test_size_and_compression_checked_before_publish(tmp_path, server):
    server.replies[META] = Reply(200, DATA[META] + b"extra")
    with pytest.raises(ValueError, match="size"):
        download.fetch(tmp_path)
    server.replies[META] = Reply(200, b"x" * len(DATA[META]))
    with pytest.raises(ValueError, match="gzip header"):
        download.fetch(tmp_path)
    assert not (tmp_path / META).exists()


def test_existing_wrong_size_file_untouched(tmp_path, server):
    existing = tmp_path / META
    existing.write_bytes(b"existing")
    with pytest.raises(ValueError, match="size"):
        download.fetch(tmp_path)
    assert existing.read_bytes() == b"existing"
    assert not any(call[0] == "GET" for call in server.calls)
