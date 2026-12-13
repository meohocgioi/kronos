"""Turn a chat message such as "#LTC:Binance H4 500" into a forecast request."""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import asdict, dataclass

from .market import FX_FEEDS, US_EXCHANGES, YAHOO_SUFFIX

CRYPTO_EXCHANGES = {"binance": "binance", "bybit": "bybit", "okx": "okx", "okex": "okx", "coinbase": "coinbase",
                    "kraken": "kraken", "bitget": "bitget", "mexc": "mexc", "kucoin": "kucoin", "gate": "gateio", "gateio": "gateio"}
OTHER_EXCHANGES = set(YAHOO_SUFFIX) | US_EXCHANGES | FX_FEEDS | {"HKEX", "COMEX", "NYMEX", "CME_MINI", "CME", "CBOT", "SP", "DJ",
                                                                 "HNX", "UPCOM", "YAHOO", "XETR", "INDEX"}
SPLIT_QUOTES = ["USDT", "USDC", "FDUSD", "USD", "EUR"]
INTERVALS = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d", "1w"]
MODELS = ("mini", "small", "base")
DEFAULT_PATHS, MAX_PATHS = 500, 1000
DEFAULT_STEPS, MAX_STEPS = 6, 200
MAX_WORK = 30000  # paths x candles; keeps one forecast to well under a minute of CPU

UNIT_WORDS = {"phút": "m", "phut": "m", "min": "m", "giờ": "h", "gio": "h", "tiếng": "h", "tieng": "h", "hour": "h", "hours": "h",
              "ngày": "d", "ngay": "d", "day": "d", "days": "d", "tuần": "w", "tuan": "w", "week": "w", "weeks": "w",
              "tháng": "M", "thang": "M", "month": "M", "months": "M", "m": "m", "h": "h", "d": "d", "w": "w"}
CANDLE_WORDS = r"nến|nen|candles?|bars?|cây|cay"
_UNITS = "|".join(sorted(map(re.escape, UNIT_WORDS), key=len, reverse=True))
RE_HORIZON = re.compile(rf"(?:next|tới|toi|đến|den|trong|sau)\s+(\d+)\s*({_UNITS}|{CANDLE_WORDS})(?![\w])", re.I)
RE_CANDLES = re.compile(rf"(?<![\w])(\d+)\s*({CANDLE_WORDS})(?![\w])", re.I)


class ParseError(Exception):
    """The message could not be understood; the text is shown to the user."""


@dataclass
class Req:
    kind: str = "crypto"        # crypto | yahoo | csv
    base: str = ""
    quote: str = "USDT"
    perp: bool = True
    exchange: str | None = None  # preferred crypto exchange (ccxt id)
    symbol: str = ""            # Yahoo-side symbol, e.g. "HOSE:HPG" or "GC=F"
    interval: str = "4h"
    steps: int | None = None    # forecast this many candles...
    horizon: str | None = None  # ...or this long, e.g. "3d"
    paths: int = DEFAULT_PATHS
    model: str = "small"
    interval_given: bool = False  # the message named a timeframe (otherwise `interval` is the default)
    paths_given: bool = False     # the message named a number of paths (otherwise the default may be lowered to fit)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Req":
        return Req(**{k: v for k, v in d.items() if k in Req.__dataclass_fields__})


def _short(text: str, n: int = 60) -> str:
    """User text echoed back in an error, kept short so the reply always fits in one Telegram message."""
    return text if len(text) <= n else text[:n] + "…"


def _crypto_exchange(tok: str) -> str | None:
    t = tok.lower()
    if t in CRYPTO_EXCHANGES:
        return CRYPTO_EXCHANGES[t]
    if len(t) >= 5:  # typos such as "binanace"; short tokens must match exactly or tickers would be swallowed
        hit = difflib.get_close_matches(t, CRYPTO_EXCHANGES, 1, 0.75)
        if hit:
            return CRYPTO_EXCHANGES[hit[0]]
    return None


def _interval(tok: str) -> str | None:
    t = tok.lower()
    if t in ("d", "daily", "day"):
        return "1d"
    if t in ("w", "weekly", "week"):
        return "1w"
    m = re.fullmatch(r"([mhdw])(\d{1,3})", t) or re.fullmatch(r"(\d{1,3})([mhdw])", t)
    if not m:
        return None
    a, b = m.groups()
    n, u = (b, a) if a.isalpha() else (a, b)
    return f"{int(n)}{u}"


def parse(text: str) -> Req:
    req = Req()
    # Some Vietnamese keyboards send letters as base + combining marks; compose them so "tới", "nến"... match.
    s = unicodedata.normalize("NFC", text).strip()
    s = re.sub(r"^/(f|forecast|du_bao|dubao)(@\w+)?\b", "", s, flags=re.I).strip().lstrip("#").strip()
    if not s:
        raise ParseError("Bạn chưa ghi mã. Ví dụ: #LTC:Binance H4 500")

    m = RE_HORIZON.search(s)
    if m:
        n, unit = int(m.group(1)), m.group(2).lower()
        if re.fullmatch(CANDLE_WORDS, unit, re.I):
            req.steps = n
        else:
            req.horizon = f"{n * 30}d" if UNIT_WORDS[unit] == "M" else f"{n}{UNIT_WORDS[unit]}"
        s = s[:m.start()] + " " + s[m.end():]
    else:
        m = RE_CANDLES.search(s)
        if m:
            req.steps = int(m.group(1))
            s = s[:m.start()] + " " + s[m.end():]

    ticker, other_ex, market_word, intervals, unknown = None, None, None, [], []
    for tok in re.split(r"[\s,;]+", s):
        if not tok:
            continue
        low = tok.lower()
        if ":" in tok:
            a, b = tok.split(":", 1)
            if _crypto_exchange(a) and b:
                req.exchange, ticker = _crypto_exchange(a), b
            elif _crypto_exchange(b) and a:
                req.exchange, ticker = _crypto_exchange(b), a
            elif a.upper() in OTHER_EXCHANGES and b:
                other_ex, ticker = a.upper(), b
            elif b.upper() in OTHER_EXCHANGES and a:
                other_ex, ticker = b.upper(), a
            else:
                raise ParseError(f"Mình không nhận ra sàn trong “{_short(tok)}”. Ví dụ: LTC:Binance, HOSE:HPG, NASDAQ:AAPL, FX:EURUSD")
        elif _interval(tok):
            intervals.append(_interval(tok))
        elif tok.isdigit():
            req.paths, req.paths_given = int(tok), True
        elif low in MODELS:
            req.model = low
        elif low in ("spot", "perp", "perps", "perpetual", "futures", "future", "fut", "swap"):
            market_word = "spot" if low == "spot" else "perp"
        elif _crypto_exchange(tok):
            req.exchange = _crypto_exchange(tok)
        elif tok.upper() in OTHER_EXCHANGES and tok.upper() not in ("SP", "DJ", "FX", "SET", "IDX", "OTC", "BATS", "ARCA"):
            other_ex = tok.upper()
        elif ticker is None:
            ticker = tok
        else:
            unknown.append(tok)
    if unknown:
        raise ParseError(f"Mình không hiểu “{_short(' '.join(unknown))}”. Ví dụ đúng: #LTC:Binance H4 500")
    if ticker is None and req.exchange and not other_ex:
        raise ParseError("Bạn chưa ghi mã. Ví dụ: #LTC:Binance H4 500")
    if ticker is None:
        raise ParseError("Bạn chưa ghi mã. Ví dụ: #LTC:Binance H4 500 hoặc HOSE:HPG D1")

    if intervals:
        req.interval, req.interval_given = intervals[0], True
        if len(intervals) > 1 and not req.horizon and not req.steps:
            req.horizon = intervals[1]  # "LTC H4 1d" = 4h candles, forecast one day
    if req.interval not in INTERVALS:
        raise ParseError(f"Khung nến “{_short(req.interval)}” chưa hỗ trợ. Dùng: " + ", ".join(INTERVALS))

    tk = ticker.upper().lstrip("#$")
    if other_ex or (not req.exchange and re.search(r"[.=^!]", tk) and not tk.endswith(".P")):
        req.kind, req.symbol = "yahoo", f"{other_ex}:{tk}" if other_ex else tk
    else:
        if tk.endswith(".P"):
            tk, market_word = tk[:-2], market_word or "perp"
        if re.search(r"[/\-_]", tk):
            req.base, req.quote = re.split(r"[/\-_]", tk, maxsplit=1)
        else:
            q = next((q for q in SPLIT_QUOTES if tk.endswith(q) and len(tk) > len(q)), None)
            req.base, req.quote = (tk[: -len(q)], q) if q else (tk, "USDT")
        if not re.fullmatch(r"[A-Z0-9]{1,20}", req.base) or not re.fullmatch(r"[A-Z0-9]{2,8}", req.quote):
            raise ParseError(f"Mã “{_short(ticker)}” không hợp lệ. Ví dụ: LTC, BTCUSDT, ETH/BTC")
        if market_word:
            req.perp = market_word == "perp"
        else:  # USDT/USDC pairs default to the perpetual; spot-only venues and other quotes default to spot
            req.perp = req.quote in ("USDT", "USDC") and req.exchange not in ("coinbase", "kraken")

    if not 4 <= req.paths <= MAX_PATHS:
        raise ParseError(f"Số paths phải từ 4 đến {MAX_PATHS}.")
    if req.steps is not None and not 1 <= req.steps <= MAX_STEPS:
        raise ParseError(f"Số nến dự báo phải từ 1 đến {MAX_STEPS}.")
    if req.steps is None and req.horizon is None:
        req.steps = DEFAULT_STEPS
    return req


TF_LABEL = {"1m": "M1", "3m": "M3", "5m": "M5", "15m": "M15", "30m": "M30", "1h": "H1", "2h": "H2", "4h": "H4",
            "6h": "H6", "12h": "H12", "1d": "D1", "1w": "W1"}
