"""Where the bot keeps its files (a Modal Volume in production): the owner and the forecast results.

Standard library only, so the web endpoint can use it without loading the worker's libraries.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

_ID = re.compile(r"[A-Za-z0-9_-]{1,40}")


def result_path(data_dir: Path, rid: str, ext: str) -> Path:
    """Path of a stored result. Ids come from URLs and button presses, so anything unexpected is refused."""
    if not isinstance(rid, str) or not _ID.fullmatch(rid) or ext not in ("json", "png"):
        raise ValueError("bad result id")
    return Path(data_dir) / "results" / f"{rid}.{ext}"


def read_state(data_dir: Path) -> dict:
    """The bot's small persistent state ({"owner_id": ...}).

    Only a MISSING file means "no owner yet". An unreadable or damaged one raises, so it can never hand the bot
    to the next person who sends /start.
    """
    path = Path(data_dir) / "state.json"
    if not path.exists():
        return {}
    state = json.loads(path.read_text())
    if not isinstance(state, dict):
        raise ValueError("state.json does not hold an object")
    return state


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def read_errors(data_dir: Path) -> list:
    """The most recent unexpected errors, oldest first: [{"at": ..., "what": ..., "error": ...}]."""
    errors = read_json(Path(data_dir) / "errors.json", [])
    return errors if isinstance(errors, list) else []


def add_error(data_dir: Path, what: str, error: str, keep: int = 30) -> None:
    at = time.strftime("%d/%m %H:%M UTC", time.gmtime())
    write_json(Path(data_dir) / "errors.json", (read_errors(data_dir) + [{"at": at, "what": what, "error": error}])[-keep:])


def write_bytes(path: Path, data: bytes) -> None:
    """Write through a temporary file so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    write_bytes(path, json.dumps(obj).encode())


# ---------------------------------------------------------------- usage records (one small file per handled message)

def add_usage(data_dir: Path, event: dict) -> None:
    """A file of its own per record: two workers finishing at once never overwrite each other's."""
    t0 = float(event["t0"])
    day = time.strftime("%Y%m%d", time.gmtime(t0))
    write_json(Path(data_dir) / "usage" / day / f"{int(t0 * 1000)}-{os.urandom(3).hex()}.json", event)


def read_usage(data_dir: Path, since: float) -> list:
    """All records of the UTC days from `since` on."""
    first = time.strftime("%Y%m%d", time.gmtime(since))
    out = []
    root = Path(data_dir) / "usage"
    for folder in sorted(root.iterdir()) if root.is_dir() else []:
        if folder.is_dir() and folder.name >= first:
            for f in folder.glob("*.json"):
                e = read_json(f)
                if isinstance(e, dict):
                    out.append(e)
    return out


def stored_results(data_dir: Path, since: float) -> list:
    """When each stored forecast was made and how long its sampling took: [{"at": epoch, "seconds": s}]."""
    out = []
    root = Path(data_dir) / "results"
    for f in root.glob("*.json") if root.is_dir() else []:
        if f.name.startswith("selfcheck") or f.stat().st_mtime < since:
            continue
        r = read_json(f)
        if isinstance(r, dict):
            out.append({"at": f.stat().st_mtime, "seconds": float(r.get("seconds") or 0)})
    return out
