"""Point Telegram at the deployed Modal endpoint. Run after `modal deploy` (needs TELEGRAM_TOKEN and Modal credentials)."""
import os
import sys

import modal
import requests

from bot.util import webhook_secret

token = os.environ["TELEGRAM_TOKEN"].strip()
fn = modal.Function.from_name("kronos-bot", "web")
url = (fn.get_web_url() if hasattr(fn, "get_web_url") else fn.web_url).rstrip("/")
api = f"https://api.telegram.org/bot{token}"


def call(method: str, **payload) -> dict:
    try:
        r = requests.post(f"{api}/{method}", json=payload, timeout=30).json()
    except Exception as e:  # only the kind of error: its text holds the request URL, and the URL holds the token
        sys.exit(f"Telegram {method} could not be reached: {type(e).__name__}")
    if not r.get("ok"):
        sys.exit(f"Telegram {method} failed: {r.get('description')}")
    return r["result"]


def status(headers: dict | None) -> int | str:
    try:
        return requests.post(f"{url}/tg", json={}, headers=headers, timeout=120).status_code
    except Exception as e:
        return type(e).__name__


call("getMe")  # fails here, with Telegram's own message, if the token is wrong
# Pending updates are kept: on a first setup they are the owner's own /start, sent while the deploy was running.
call("setWebhook", url=f"{url}/tg", secret_token=webhook_secret(token), allowed_updates=["message", "callback_query"])
call("setMyCommands", commands=[{"command": "help", "description": "Cách dùng và ví dụ"},
                                {"command": "watch", "description": "Theo dõi tự động: chạy dự báo mỗi khi nến đóng"},
                                {"command": "setting", "description": "Thông số Kronos: model, paths, số nến, T, top-p…"},
                                {"command": "status", "description": "Credit còn lại và chi phí 10 ngày gần nhất"},
                                {"command": "diag", "description": "Kiểm tra máy chủ và kết nối tới các sàn"}])

# The endpoint must accept Telegram's secret and refuse everyone else; otherwise the bot would silently never answer.
headers = {"X-Telegram-Bot-Api-Secret-Token": webhook_secret(token)}
with_secret, without = status(headers), status(None)
if with_secret != 200 or without != 403:
    sys.exit(f"Webhook check failed: with the secret the endpoint answered {with_secret} (expected 200), without it {without} "
             f"(expected 403). Is TELEGRAM_TOKEN stored with stray spaces?")
# The bot's @name is deliberately not printed: this log is public when the repository is.
print("Webhook set and verified.")
