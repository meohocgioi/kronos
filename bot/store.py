"""Where the bot keeps its files (a Modal Volume in production): the owner and the forecast results.

Standard library only, so the web endpoint can use it without loading the worker's libraries.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

_ID = re.compile(r"[A-Za-z0-9_-]{1,40}")


def result_path(data_dir: Path, rid: str, ext: str) -> Path:
    """Path of a stored result. Ids come from URLs and button presses, so anything unexpected is refused."""
    if not isinstance(rid, str) or not _ID.fullmatch(rid) or ext not in ("json", "png"):
        raise ValueError("bad result id")
    return Path(data_dir) / "results" / f"{rid}.{ext}"


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def write_bytes(path: Path, data: bytes) -> None:
    """Write through a temporary file so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    write_bytes(path, json.dumps(obj).encode())
