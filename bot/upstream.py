"""Which versions the bot runs, and whether the projects it is built on have moved on (for /status).

The bot's own code is redeployed on every push. Kronos is NOT followed automatically: bot/fast.py is verified
against one exact commit of the model code (bot/versions.py), and the weights are copied into the image when the
image is built. This module only reports where each stands; it changes nothing.
Needs `requests` and the standard library.
"""
from __future__ import annotations

import os
from pathlib import Path

import requests

from . import versions

WEIGHTS = ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-small", "NeoQuasar/Kronos-base",
           "NeoQuasar/Kronos-Tokenizer-2k", "NeoQuasar/Kronos-Tokenizer-base")
UNKNOWN = "không kiểm tra được lúc này"


def day(iso: str | None) -> str:
    """'2026-12-14T05:19:37Z' -> '14/12/2026' ('' when there is no date)."""
    s = (iso or "")[:10]
    return f"{s[8:10]}/{s[5:7]}/{s[:4]}" if len(s) == 10 and s[4] == s[7] == "-" else ""


def bot_row() -> dict:
    """From what the deploy workflow stored with the bot's secrets: a running number, the commit, when it was deployed."""
    n, sha, when = (os.environ.get(k, "").strip() for k in ("BOT_VERSION", "BOT_COMMIT", "BOT_DEPLOYED"))
    return {"name": "Bot", "version": " · ".join(x for x in (f"bản {n}" if n else "", sha[:7]) if x) or "không rõ", "updated": day(when),
            "state": "Tự cập nhật: mỗi thay đổi đẩy lên GitHub được kiểm tra rồi triển khai ngay."}


def kronos_row(timeout: float = 8) -> dict:
    """The pinned commit of the Kronos code against upstream's main branch."""
    pinned = versions.KRONOS_COMMIT
    row = {"name": "Kronos (mã nguồn)", "version": pinned[:7], "updated": "", "state": UNKNOWN}
    repo = versions.KRONOS_REPO.removeprefix("https://github.com/")
    try:
        d = {}
        for branch in ("master", "main"):  # upstream's main branch is "master"; "main" in case it is ever renamed
            r = requests.get(f"https://api.github.com/repos/{repo}/compare/{pinned}...{branch}", timeout=timeout,
                             headers={"Accept": "application/vnd.github+json", "User-Agent": "kronos-forecast-bot"})
            if r.status_code == 200:
                d = r.json()
                break
        row["updated"] = day(((d.get("base_commit") or {}).get("commit") or {}).get("committer", {}).get("date"))
        ahead = d.get("ahead_by")
        if ahead == 0:
            row["state"] = "Đang là bản mới nhất của Kronos gốc."
        elif isinstance(ahead, int):
            commits = d.get("commits") or []
            newest = day(((commits[-1].get("commit") or {}).get("committer") or {}).get("date")) if commits else ""
            row["state"] = (f"Kronos gốc đã có {ahead} thay đổi mới hơn" + (f" (gần nhất {newest})" if newest else "")
                            + ". Bot giữ bản đã kiểm chứng cho tới khi được nâng cấp.")
    except Exception:
        pass
    return row


def weights_row(hf_home: str | None = None, timeout: float = 6) -> dict:
    """The model weights copied into the image against what Hugging Face serves now."""
    hub = Path(hf_home or os.environ.get("HF_HOME") or "") / "hub"
    newer, dates, checked = [], [], 0
    for repo in WEIGHTS:
        try:
            have = (hub / ("models--" + repo.replace("/", "--")) / "refs" / "main").read_text().strip()
            d = requests.get(f"https://huggingface.co/api/models/{repo}", timeout=timeout).json()
            if not d.get("sha"):
                continue
            checked += 1
            if d["sha"] == have:
                dates.append(d.get("lastModified") or "")
            else:
                newer.append(repo.split("/")[1])
        except Exception:
            continue
    state = UNKNOWN if checked < len(WEIGHTS) and not newer else \
        ("Hugging Face có bản mới hơn cho: " + ", ".join(newer) + ". Bot giữ bản đã kiểm chứng.") if newer else "Đang là bản mới nhất trên Hugging Face."
    return {"name": "Trọng số model", "version": "mini · small · base", "updated": day(max(dates)) if dates and not newer else "", "state": state}


def rows() -> list[dict]:
    return [bot_row(), kronos_row(), weights_row()]
