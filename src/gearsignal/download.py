"""Preflight and resume the two original compressed Electronics category files."""

import json
import shutil
from pathlib import Path

import requests

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
URLS = {
    "meta_Electronics.jsonl.gz": f"{BASE}/meta_categories/meta_Electronics.jsonl.gz",
    "Electronics.jsonl.gz": f"{BASE}/review_categories/Electronics.jsonl.gz",
}
RESERVE = 8 * 1024**3
HEADERS = {"Accept-Encoding": "identity"}


def _remote_size(url: str) -> int:
    with requests.head(url, headers=HEADERS, allow_redirects=True, timeout=(10, 60)) as reply:
        reply.raise_for_status()
        length = reply.headers.get("Content-Length", "")
        if reply.status_code != 200 or not length.isdigit() or int(length) < 2:
            raise ValueError(f"Missing or invalid Content-Length for {url}")
        return int(length)


def _present(path: Path, size: int) -> int:
    partial = path.with_name(path.name + ".part")
    local = path if path.exists() else partial
    if not local.exists():
        return 0
    found = local.stat().st_size
    if found > size or (local == path and found != size):
        raise ValueError(f"{local.name} has an unexpected size. Inspect it before retrying.")
    with local.open("rb") as stream:
        if stream.read(2) != b"\x1f\x8b"[:found]:
            raise ValueError(f"{local.name} has an invalid gzip header")
    return found


def _download(path: Path, url: str, size_bytes: int, present_bytes: int) -> None:
    if path.exists():
        return  # Size and gzip header checked in preflight.
    partial = path.with_name(path.name + ".part")
    if present_bytes < size_bytes:
        headers = HEADERS.copy()
        if present_bytes:
            headers["Range"] = f"bytes={present_bytes}-"
        with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as reply:
            reply.raise_for_status()
            if present_bytes:
                expected = f"bytes {present_bytes}-{size_bytes - 1}/{size_bytes}"
                if reply.status_code != 206 or reply.headers.get("Content-Range") != expected:
                    raise ValueError(f"Server did not confirm the requested range for {path.name}")
            elif reply.status_code != 200:
                raise ValueError(f"Expected a complete HTTP response for {path.name}")
            if reply.headers.get("Content-Encoding", "identity") != "identity":
                raise ValueError(f"Unexpected HTTP content encoding for {path.name}")
            length = reply.headers.get("Content-Length")
            if length is not None and int(length) != size_bytes - present_bytes:
                raise ValueError(f"Remote size changed for {path.name}")
            with partial.open("ab") as sink:
                if sink.tell() != present_bytes:
                    raise ValueError(f"{partial.name} changed since preflight")
                for chunk in reply.iter_content(chunk_size=1024**2):
                    if sink.tell() + len(chunk) > size_bytes:
                        raise ValueError(f"Transfer exceeded expected size for {path.name}")
                    sink.write(chunk)
    if _present(path, size_bytes) != size_bytes:
        raise ValueError(f"Incomplete transfer for {path.name}. Run again to resume.")
    partial.replace(path)


def fetch(raw: Path, *, check_only: bool = False) -> dict:
    """Return preflight sizes in bytes. Never start a GET until both files fit."""
    raw.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, url in URLS.items():
        size = _remote_size(url)
        files[name] = {"url": url, "size_bytes": size, "present_bytes": _present(raw / name, size)}
    remaining = sum(row["size_bytes"] - row["present_bytes"] for row in files.values())
    free = shutil.disk_usage(raw).free
    summary = {
        "files": files,
        "remaining_bytes": remaining,
        "reserve_bytes": RESERVE,
        "free_bytes": free,
        "enough_space": free >= remaining + RESERVE,
    }
    if check_only:
        return summary
    print(json.dumps(summary), flush=True)
    if not summary["enough_space"]:
        raise OSError("Insufficient disk space for both files and 8 GiB of working space")
    for name, info in files.items():
        _download(raw / name, **info)
    return summary
