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
    r = requests.post(f"{api}/{method}", json=payload, timeout=30).json()
    if not r.get("ok"):
        sys.exit(f"Telegram {method} failed: {r.get('description')}")
    return r["result"]


me = call("getMe")
call("setWebhook", url=f"{url}/tg", secret_token=webhook_secret(token), allowed_updates=["message", "callback_query"],
     drop_pending_updates=True)
call("setMyCommands", commands=[{"command": "help", "description": "Cách dùng và ví dụ"},
                                {"command": "diag", "description": "Kiểm tra kết nối tới các sàn"}])
print(f"Webhook set for @{me['username']}; chart pages are served from {url}/c/<id>")
