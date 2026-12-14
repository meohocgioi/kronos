"""Turn a chat message such as "#LTC:Binance H4 500" into a forecast request."""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import asdict, dataclass

from .market import FX_FEEDS, NO_YAHOO, STAND_INS, US_EXCHANGES, YAHOO_SUFFIX, seconds

CRYPTO_EXCHANGES = {"binance": "binance", "bybit": "bybit", "okx": "okx", "okex": "okx", "coinbase": "coinbase",
                    "kraken": "kraken", "bitget": "bitget", "mexc": "mexc", "kucoin": "kucoin", "gate": "gateio", "gateio": "gateio"}
OTHER_EXCHANGES = set(YAHOO_SUFFIX) | US_EXCHANGES | FX_FEEDS | {"HKEX", "COMEX", "NYMEX", "CME_MINI", "CME", "CBOT", "SP", "DJ",
                                                                 "HNX", "UPCOM", "YAHOO", "XETR", "INDEX"}
SPLIT_QUOTES = ["USDT", "USDC", "FDUSD", "USD", "EUR"]
JOIN_QUOTES = set(SPLIT_QUOTES)  # written as a word of their own after the coin: "btc usdt h4" is BTC/USDT
# Coins whose own name ends in a quote currency: FDUSD is a coin, not "FD priced in USD"
WHOLE_TICKERS = {"FDUSD", "TUSD", "PYUSD", "BUSD", "GUSD", "LUSD", "SUSD", "CUSD", "RLUSD", "USDD", "AEUR"}
FIAT = {"USD", "EUR", "JPY", "GBP", "AUD", "NZD", "CAD", "CHF", "CNY", "CNH", "HKD", "SGD", "VND", "KRW", "THB", "INR", "IDR",
        "MYR", "PHP", "TWD", "TRY", "ZAR", "MXN", "BRL", "SEK", "NOK", "DKK", "PLN"}
SPOT_COMMODITIES = set(STAND_INS) - {"GOLD", "SILVER"}  # XAUUSD, XAGUSD, USOIL...: typed bare, they mean the commodity
INTERVALS = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d", "1w"]
MODELS = ("mini", "small", "base")
MARKET_WORDS = {"spot": "spot", "perp": "perp", "perps": "perp", "perpetual": "perp", "futures": "perp", "future": "perp",
                "fut": "perp", "swap": "perp"}
DEFAULT_PATHS, MAX_PATHS = 500, 1000
DEFAULT_STEPS, MAX_STEPS = 6, 200
MAX_WORK = 30000  # paths x candles; keeps one forecast to well under a minute of CPU

WORD_UNITS = {"phút": "m", "phut": "m", "min": "m", "mins": "m", "giờ": "h", "gio": "h", "tiếng": "h", "tieng": "h", "hour": "h",
              "hours": "h", "ngày": "d", "ngay": "d", "day": "d", "days": "d", "tuần": "w", "tuan": "w", "week": "w", "weeks": "w",
              "tháng": "M", "thang": "M", "month": "M", "months": "M"}
UNIT_WORDS = {**WORD_UNITS, "m": "m", "h": "h", "d": "d", "w": "w"}
CANDLE_WORDS = r"nến|nen|candles?|bars?|cây|cay"
_alt = lambda words: "|".join(sorted(map(re.escape, words), key=len, reverse=True))
# "next 3d", "tới 3 ngày", "trong 30 nến". The keyword must start a word: EDEN 4h is the coin EDEN, not "E" + "đến 4h".
AFTER = r"(?:\s+(?:tới|toi|nữa|nua)(?![\w]))?"  # "30 nến tới", "3 ngày nữa": the same thing said the other way round
RE_HORIZON = re.compile(rf"(?<![\w])(?:next|tới|toi|đến|den|trong|sau)\s+(\d+)\s*({_alt(UNIT_WORDS)}|{CANDLE_WORDS})(?![\w]){AFTER}", re.I)
# "3 ngày", "2 tuần": days and longer need no keyword, no timeframe is written that way ("4 giờ" could be one)
RE_DURATION = re.compile(rf"(?<![\w])(\d+)\s*({_alt(w for w, u in WORD_UNITS.items() if u in 'dwM')})(?![\w]){AFTER}", re.I)
RE_CANDLES = re.compile(rf"(?<![\w])(\d+)\s*({CANDLE_WORDS})(?![\w]){AFTER}", re.I)
RE_PATHS = re.compile(r"(?<![\w])(\d+)\s*(?:paths?|đường|duong)(?![\w])", re.I)
MONTHLY_WORDS = {"mn", "mn1", "1mo", "1mth", "1mon", "monthly", "month", "tháng", "thang"}
MONTHLY = "Nến tháng chưa hỗ trợ; khung lớn nhất là W1 (ví dụ: btc w1)."


class ParseError(Exception):
    """The message could not be understood; the text is shown to the user."""

    no_ticker = False  # True when everything was understood except which symbol is meant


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
    temp: float = 1.0           # Kronos sampling: temperature, nucleus and top-k cut (0 = off), as upstream's T / top_p / top_k
    top_p: float = 0.9
    top_k: int = 0
    history: int = 0            # candles of history given to Kronos; 0 = as many as the model's window holds
    interval_given: bool = False  # the message named a timeframe (otherwise `interval` is the default)
    paths_given: bool = False     # the message named a number of paths (otherwise the default may be lowered to fit)
    alts: list | None = None      # other readings of the same words, [base, quote, perp], tried in order if the first is listed nowhere

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Req":
        return Req(**{k: v for k, v in d.items() if k in Req.__dataclass_fields__})


def _short(text: str, n: int = 60) -> str:
    """User text echoed back in an error, kept short so the reply always fits in one Telegram message."""
    return text if len(text) <= n else text[:n] + "…"


def _typo_exchange(tok: str) -> str | None:
    """An exchange name with a typo ("binanace"). Short words must match exactly, or tickers would be swallowed."""
    t = tok.lower()
    if len(t) >= 5:
        hit = difflib.get_close_matches(t, CRYPTO_EXCHANGES, 1, 0.75)
        if hit:
            return CRYPTO_EXCHANGES[hit[0]]
    return None


def _crypto_exchange(tok: str) -> str | None:
    return CRYPTO_EXCHANGES.get(tok.lower()) or _typo_exchange(tok)


def _interval(tok: str) -> str | None:
    t = tok.lower()
    if t in ("d", "daily", "day"):
        return "1d"
    if t in ("w", "weekly", "week"):
        return "1w"
    m = re.fullmatch(r"([mhdw])([0-9]{1,3})", t) or re.fullmatch(r"([0-9]{1,3})([mhdw])", t)
    if not m:
        return None
    a, b = m.groups()
    n, u = (b, a) if a.isalpha() else (a, b)
    return f"{int(n)}{u}"


def _clean(tok: str) -> str:
    """A word without the punctuation of a sentence around it: "(h4)" and "h4." are h4. Dots inside (HPG.VN) stay."""
    t = tok.strip("()[]{}\"'“”‘’`<>").rstrip(".?…")
    if t.endswith("!") and not re.fullmatch(r"[A-Za-z0-9_:^]+[12]!", t):  # ES1! and GC1! are continuous futures
        t = t.rstrip("!")
    return t


def parse(text: str, defaults: dict | None = None) -> Req:
    """defaults: the owner's settings (bot/settings.py) for whatever the message does not say."""
    # Fold what keyboards do to the same text: letters sent as base + combining marks, full-width digits and letters.
    s = unicodedata.normalize("NFKC", text).strip()
    s = re.sub(r"^/(f|forecast|du_bao|dubao)(@\w+)?\b", "", s, flags=re.I).strip().lstrip("#").strip()
    if not s:
        raise ParseError("Bạn chưa ghi mã. Ví dụ: #LTC:Binance H4 500")
    try:
        return _parse(s, True, defaults or {})
    except ParseError as first:
        if not first.no_ticker:
            raise
        try:  # perhaps the coin is itself called NEXT, DAY or WEEK: read the message again word by word
            return _parse(s, False, defaults or {})
        except ParseError:
            raise first


def _parse(s: str, phrases: bool, d: dict) -> Req:
    req = Req(**{k: d[k] for k in ("interval", "paths", "model", "temp", "top_p", "top_k", "history") if k in d})
    capital_m = None  # "next 1M": minutes or months, decided once the timeframe is known

    def cut(m: re.Match) -> str:
        return s[:m.start()] + " " + s[m.end():]

    m = phrases and (RE_HORIZON.search(s) or RE_DURATION.search(s))
    if m:
        n, unit = int(m.group(1)), m.group(2)
        if re.fullmatch(CANDLE_WORDS, unit, re.I):
            req.steps = n
        elif unit == "M":
            capital_m = n
        else:
            u = UNIT_WORDS[unit.lower()]
            req.horizon = f"{n * 30}d" if u == "M" else f"{n}{u}"
        s = cut(m)
    elif phrases and (m := RE_CANDLES.search(s)):
        req.steps = int(m.group(1))
        s = cut(m)
    if phrases and (m := RE_PATHS.search(s)):
        req.paths, req.paths_given = int(m.group(1)), True
        s = cut(m)

    ticker, other_ex, market_word, intervals, unknown = None, None, None, [], []
    typos = []     # words that look like a misspelt exchange name: an exchange if a ticker is found, else the ticker
    shadowed = []  # words read as something else that are also coin tickers (W, D, SPOT, BASE...), for the hint
    for raw in re.split(r"[\s,;]+", s):
        tok = _clean(raw)
        if not tok:
            continue
        low = tok.lower()
        if ":" in tok:
            a, b = (_clean(x) for x in tok.split(":", 1))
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
        elif re.fullmatch(r"(1|2|3|6|12)M", tok):  # a month on TradingView, minutes elsewhere
            n = tok[:-1]
            raise ParseError(MONTHLY + (f" Nếu bạn muốn nến {n} phút, hãy gõ M{n} hoặc {n}m." if f"{n}m" in INTERVALS else ""))
        elif low in MONTHLY_WORDS and ticker is not None:
            raise ParseError(MONTHLY)
        elif _interval(tok):
            intervals.append((_interval(tok), tok))
            shadowed += [(tok.upper(), "khung nến")] if low in ("w", "d") else []
        elif re.fullmatch(r"[0-9]+", tok):
            req.paths, req.paths_given = int(tok), True
        elif low in MODELS:
            req.model = low
            shadowed.append((tok.upper(), "tên model"))
        elif low in MARKET_WORDS:
            market_word = MARKET_WORDS[low]
            shadowed.append((tok.upper(), "loại thị trường"))
        elif low in CRYPTO_EXCHANGES:
            req.exchange = CRYPTO_EXCHANGES[low]
            shadowed.append((tok.upper(), "tên sàn"))
        elif tok.upper() in OTHER_EXCHANGES and tok.upper() not in ("SP", "DJ", "FX", "SET", "IDX", "OTC", "BATS", "ARCA"):
            other_ex = tok.upper()
            shadowed.append((tok.upper(), "tên sàn"))
        elif _typo_exchange(tok):
            typos.append(tok)
        elif ticker is None:
            ticker = tok
        elif tok.upper() in JOIN_QUOTES and not other_ex and re.fullmatch(r"[#$]?[^\W_]+", ticker) and not ticker.upper().endswith(tok.upper()):
            ticker = f"{ticker}/{tok.upper()}"
        else:
            unknown.append(tok)
    for tok in typos:
        if ticker is None:
            ticker = tok  # a coin that merely resembles an exchange name (BINANCELIFE, GOATED)
        elif req.exchange is None:
            req.exchange = _typo_exchange(tok)
        else:
            unknown.append(tok)
    if ticker is None:  # a coin shaped like a timeframe that does not exist (H100, M87)
        odd = next((x for x in intervals if x[0] not in INTERVALS), None)
        if odd:
            ticker = odd[1]
            intervals.remove(odd)
    intervals = [iv for iv, _ in intervals]
    if unknown:
        if any(u.lower() in WORD_UNITS for u in unknown):  # "btc 4 giờ": a timeframe, or how far to forecast?
            raise ParseError(f"Mình chưa rõ “{_short(' '.join(unknown))}” là khung nến hay khoảng dự báo. "
                             f"Khung nến thì gõ kiểu H4, M15; dự báo bao xa thì gõ kiểu “tới 12 giờ”.")
        raise ParseError(f"Mình không hiểu “{_short(' '.join(unknown))}”. Ví dụ đúng: #LTC:Binance H4 500")
    if ticker is None:
        e = ParseError("Bạn chưa ghi mã. Ví dụ: #LTC:Binance H4 500 hoặc HOSE:HPG D1")
        if shadowed:
            word, what = shadowed[0]
            e = ParseError(f"Mình đọc “{word}” là {what} nên chưa thấy mã nào. Nếu bạn muốn coin {word}, "
                           f"hãy gõ {word}USDT, ví dụ: {word}USDT H4")
        e.no_ticker = True
        raise e

    if intervals:
        req.interval, req.interval_given = intervals[0], True
        if len(intervals) > 1 and not req.horizon and not req.steps and capital_m is None:
            req.horizon = intervals[1]  # "LTC H4 1d" = 4h candles, forecast one day
    if req.interval not in INTERVALS:
        raise ParseError(f"Khung nến “{_short(req.interval)}” chưa hỗ trợ. Dùng: " + ", ".join(INTERVALS))
    if capital_m is not None:  # minutes if that makes at least one candle of this timeframe, otherwise months
        req.horizon = f"{capital_m}m" if capital_m * 60 >= seconds(req.interval) else f"{capital_m * 30}d"

    tk = ticker.upper().lstrip("#$")
    if not other_ex and not req.exchange:  # bare names that are not coins
        if NO_YAHOO.fullmatch(tk.lstrip("^").removesuffix(".VN")):
            other_ex = "HOSE"  # Vietnamese indices: market.to_yahoo explains what to do instead
        elif re.fullmatch(r"[A-Z]{6}", tk) and tk[:3] in FIAT and tk[3:] in FIAT:
            other_ex = "FX"
        elif tk in SPOT_COMMODITIES:
            other_ex = "OANDA"
    if other_ex or (not req.exchange and re.search(r"[.=^!]", tk) and not tk.endswith(".P")):
        req.kind, req.symbol = "yahoo", f"{other_ex}:{tk}" if other_ex else tk
    else:
        if tk.endswith(".P"):
            tk, market_word = tk[:-2], market_word or "perp"
        elif (m := re.fullmatch(r"(.+?)[/\-_]?(PERP|SWAP)", tk)) and re.search(r"[/\-_]", tk):
            tk, market_word = m.group(1), market_word or "perp"  # BTC-PERP, BTC-USDT-SWAP
        if re.search(r"[/\-_]", tk):
            req.base, req.quote = re.split(r"[/\-_]", tk, maxsplit=1)
        else:
            q = None if tk in WHOLE_TICKERS else next((q for q in SPLIT_QUOTES if tk.endswith(q) and len(tk) > len(q)), None)
            req.base, req.quote = (tk[: -len(q)], q) if q else (tk, "USDT")
        # letters and digits of any script: 币安人生 is a listed coin
        if not re.fullmatch(r"[^\W_]{1,20}", req.base) or not re.fullmatch(r"[A-Z0-9]{2,8}", req.quote):
            raise ParseError(f"Mã “{_short(ticker)}” không hợp lệ. Ví dụ: LTC, BTCUSDT, ETH/BTC")
        if req.base == req.quote:
            raise ParseError(f"{req.base} là đồng dùng để định giá. Muốn xem chính nó thì ghi cả cặp, ví dụ: {req.base}/USD hoặc BTC/{req.base}")
        if market_word:
            req.perp = market_word == "perp"
        else:  # USDT/USDC pairs default to the perpetual; spot-only venues and other quotes default to spot
            req.perp = req.quote in ("USDT", "USDC") and req.exchange not in ("coinbase", "kraken") and d.get("market") != "spot"
        alts = []
        if req.perp and not market_word:
            alts.append([req.base, req.quote, False])  # nobody asked for the perpetual: a coin without one is read as spot
        if req.exchange is None and d.get("exchange") in CRYPTO_EXCHANGES:
            req.exchange = d["exchange"]  # the owner's usual exchange; the others are still tried when it lacks the pair
        if market_word != "perp" and req.quote == "USDT" and tk == req.base and re.fullmatch(r"[A-Z0-9]{2,17}(BTC|ETH)", tk):
            alts.append([tk[:-3], tk[-3:], False])     # ETHBTC: the coin ETHBTC first, then ETH priced in BTC
        if req.quote in ("USD", "EUR") and tk == req.base + req.quote:
            # BFUSD, CRVUSD: read as BF and CRV priced in dollars first, then as coins of that name
            alts += [[tk, "USDT", True], [tk, "USDT", False]] if market_word is None else [[tk, "USDT", market_word == "perp"]]
        req.alts = alts or None

    if not 4 <= req.paths <= MAX_PATHS:
        raise ParseError(f"Số paths phải từ 4 đến {MAX_PATHS}.")
    if req.steps is not None and not 1 <= req.steps <= MAX_STEPS:
        raise ParseError(f"Số nến dự báo phải từ 1 đến {MAX_STEPS}.")
    if req.steps is None and req.horizon is None:
        req.steps = d.get("steps", DEFAULT_STEPS)
    return req


TF_LABEL = {"1m": "M1", "3m": "M3", "5m": "M5", "15m": "M15", "30m": "M30", "1h": "H1", "2h": "H2", "4h": "H4",
            "6h": "H6", "12h": "H12", "1d": "D1", "1w": "W1"}
