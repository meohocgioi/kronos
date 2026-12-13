"""Small helpers with no third-party imports (also used by the deploy script)."""
import hashlib


def webhook_secret(token: str) -> str:
    """Secret Telegram echoes back on every webhook call, derived from the bot token so nothing extra has to be stored."""
    return hashlib.sha256(("kronos-webhook:" + token).encode()).hexdigest()[:40]
