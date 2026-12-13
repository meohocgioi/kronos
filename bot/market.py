"""Market data for the bot: crypto candles through ccxt (with exchange fallback), everything else from Yahoo Finance.

The data functions mirror kronos_local.py (the PC app). Nothing heavy is imported at module level
(ccxt and yfinance load on first use), so the bot's web endpoint starts fast.
"""
from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

EXCHANGES = {"BINANCE": "binance", "BYBIT": "bybit", "OKX": "okx", "COINBASE": "coinbase",
             "KRAKEN": "kraken", "BITGET": "bitget", "MEXC": "mexc", "KUCOIN": "kucoin", "GATEIO": "gateio"}
QUOTES = ["USDT", "USDC", "FDUSD", "USD", "EUR", "BTC", "ETH"]
UNITS = {"m": 60, "h": 3600, "d": 86400, "w": 604800, "M": 2592000}

# TradingView exchange prefix -> Yahoo Finance ticker suffix
YAHOO_SUFFIX = {"HOSE": ".VN", "TSX": ".TO", "TSXV": ".V", "LSE": ".L", "XETR": ".DE", "FWB": ".F", "TSE": ".T",
                "ASX": ".AX", "NSE": ".NS", "BSE": ".BO", "SSE": ".SS", "SZSE": ".SZ", "KRX": ".KS", "SGX": ".SI",
                "TWSE": ".TW", "SET": ".BK", "IDX": ".JK", "BMFBOVESPA": ".SA", "SIX": ".SW", "MIL": ".MI",
                "BME": ".MC", "OMXSTO": ".ST"}
US_EXCHANGES = {"NASDAQ", "NYSE", "AMEX", "NYSEARCA", "ARCA", "BATS", "OTC"}
FX_FEEDS = {"FX", "OANDA", "FX_IDC", "FOREXCOM", "SAXO", "PEPPERSTONE", "ICMARKETS", "FXCM", "CAPITALCOM", "TVC"}
INDEX_ALIASES = {"SPX": "^GSPC", "NDX": "^NDX", "DJI": "^DJI", "VIX": "^VIX", "VNINDEX": "^VNINDEX.VN",
                 "NI225": "^N225", "HSI": "^HSI", "DAX": "^GDAXI", "UKX": "^FTSE", "DXY": "DX-Y.NYB"}
# Spot metals/oil aren't on Yahoo; the front-month future stands in for them
STAND_INS = {"XAUUSD": ("GC=F", "gold futures"), "GOLD": ("GC=F", "gold futures"), "XAGUSD": ("SI=F", "silver futures"),
             "SILVER": ("SI=F", "silver futures"), "USOIL": ("CL=F", "WTI crude futures"), "WTICOUSD": ("CL=F", "WTI crude futures"),
             "UKOIL": ("BZ=F", "Brent crude futures"), "BCOUSD": ("BZ=F", "Brent crude futures")}
# app interval -> (Yahoo interval, how far back Yahoo serves it)
YAHOO_IV = {"1m": ("1m", "7d"), "5m": ("5m", "60d"), "15m": ("15m", "60d"), "30m": ("30m", "60d"),
            "1h": ("60m", "730d"), "4h": ("60m", "730d"), "1d": ("1d", "10y"), "1w": ("1wk", "max")}


class DataError(Exception):
    """A problem the user can fix (bad symbol, no data); the message is shown to them."""


@dataclass
class Market:
    df: pd.DataFrame   # timestamps are the exchange's local wall-clock time, tz-naive
    source: str        # shown to the user, e.g. "Binance" or "Yahoo Finance HPG.VN"
    tz: str            # e.g. "UTC" or "UTC+07:00"
    always_open: bool  # True for 24/7 crypto; otherwise future candles follow the trading hours seen in history
    label: str = ""    # what was loaded, e.g. "LTC/USDT perp"


def seconds(s: str) -> int:
    s = str(s or "").strip()
    m = re.fullmatch(r"(\d+)([mhdwM])", s if s.endswith("M") else s.lower())
    if not m:
        raise DataError(f"Khoảng thời gian “{s}” không hợp lệ. Dùng dạng 15m, 1h, 4h, 1d, 1w.")
    return int(m.group(1)) * UNITS[m.group(2)]


def fetch(ex: ccxt.Exchange, sym: str, tf: str, n: int) -> pd.DataFrame:
    ex.load_markets()
    if sym not in ex.markets:
        raise DataError(f"không có cặp {sym}")
    tf_ms = seconds(tf) * 1000
    since = ex.milliseconds() - (n + 2) * tf_ms
    rows: list = []
    while True:
        batch = ex.fetch_ohlcv(sym, tf, since=since, limit=min(n, 1000))
        if not batch:
            break
        rows += [r for r in batch if not rows or r[0] > rows[-1][0]]
        since = batch[-1][0] + tf_ms
        if len(batch) < 2 or since > ex.milliseconds():
            break
    if len(rows) < 64:
        raise DataError(f"chỉ có {len(rows)} nến {tf} cho {sym}")
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["timestamps"] = pd.to_datetime(df["ts"], unit="ms")
    return df.iloc[:-1].tail(n).reset_index(drop=True)  # drop the still-forming candle


def to_yahoo(tv: str) -> tuple[str, str]:
    """TradingView-style symbol -> (Yahoo ticker, note shown next to it)."""
    if ":" not in tv:
        return tv, ""
    ex, tk = tv.split(":", 1)
    if ex == "YAHOO":
        return tk, ""
    if tk in INDEX_ALIASES:
        return INDEX_ALIASES[tk], ""
    if tk in STAND_INS and (ex in FX_FEEDS or ex in {"COMEX", "NYMEX"}):
        y, what = STAND_INS[tk]
        return y, f"{what}, standing in for {tk}"
    if re.fullmatch(r"[A-Z0-9]+[12]!", tk):  # continuous futures like GC1!, ES1!
        return tk[:-2] + "=F", "front-month future"
    if ex in FX_FEEDS:
        return tk + "=X", ""
    if ex in US_EXCHANGES:
        return tk.replace(".", "-"), ""
    if ex == "HKEX":
        return tk.zfill(4) + ".HK", ""
    if ex in YAHOO_SUFFIX:
        return tk + YAHOO_SUFFIX[ex], ""
    if ex in ("HNX", "UPCOM"):
        raise DataError(f"Yahoo Finance không có cổ phiếu sàn {ex}. Bạn xuất dữ liệu biểu đồ từ TradingView rồi gửi file CSV cho bot nhé.")
    raise DataError(f"Mình chưa biết sàn {ex}. Dùng sàn crypto ({', '.join(EXCHANGES)}), sàn chứng khoán "
                    f"(HOSE, NASDAQ, NYSE, LSE, TSE, HKEX…), FX:EURUSD, hoặc mã Yahoo Finance như HPG.VN, AAPL, EURUSD=X, GC=F, ^GSPC.")


def fetch_yahoo(ticker: str, tf: str, n: int) -> tuple[pd.DataFrame, str]:
    import yfinance as yf

    if tf not in YAHOO_IV:
        raise DataError(f"Khung nến {tf} không có cho cổ phiếu/forex. Dùng một trong: {', '.join(YAHOO_IV)}.")
    yiv, period = YAHOO_IV[tf]
    t = yf.Ticker(ticker)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # yfinance's own pandas deprecation noise
        d = t.history(period=period, interval=yiv, auto_adjust=False, actions=False)
    if d is None or d.empty:
        raise DataError(f"Yahoo Finance không trả về nến {tf} nào cho {ticker}. Bạn kiểm tra lại mã trên finance.yahoo.com nhé.")
    tz = d.index.tz
    off = d.index[-1].strftime("%z") or "+0000"
    d.index = d.index.tz_localize(None)  # exchange-local wall clock
    d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    if tf == "4h":
        d = d.resample("4h", origin="start_day").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    if tf == "1d" and pd.isna(d["close"].iloc[-1]):
        # Yahoo often leaves today's daily close blank for a while after the session; use the last price
        px = (t.history_metadata or {}).get("regularMarketPrice")
        if px:
            i = d.index[-1]
            d.loc[i, "close"] = px
            d.loc[i, "high"] = max(d.loc[i, "high"], px)
            d.loc[i, "low"] = min(d.loc[i, "low"], px)
    d = d.dropna(subset=["open", "high", "low", "close"])
    d["volume"] = d["volume"].fillna(0.0)

    # drop the still-forming candle
    now = pd.Timestamp.now(tz=tz).tz_localize(None)
    end = d.index[-1] + pd.Timedelta(seconds=seconds(tf))
    if tf == "1d":
        try:
            reg_end = t.history_metadata["currentTradingPeriod"]["regular"]["end"]
            # newer yfinance hands back a tz-aware Timestamp, older ones raw epoch seconds
            reg_end = pd.Timestamp(reg_end) if isinstance(reg_end, datetime) else pd.Timestamp(reg_end, unit="s", tz="UTC")
            end = reg_end.tz_convert(tz).tz_localize(None)
            if end.date() != d.index[-1].date():
                end = d.index[-1]  # today's session is already over
        except Exception:
            pass
    if end > now:
        d = d.iloc[:-1]

    d = d.tail(n).reset_index(names="timestamps")
    if len(d) < 64:
        raise DataError(f"Yahoo Finance chỉ có {len(d)} nến {tf} cho {ticker}; Kronos cần ít nhất 64. "
                        f"Bạn thử khung nến khác, hoặc xuất dữ liệu từ TradingView rồi gửi file CSV.")
    return d, f"UTC{off[:3]}:{off[3:]}"


def load_csv(path, n: int) -> pd.DataFrame:
    """CSV with a time column (unix seconds/ms or ISO date) plus open, high, low, close[, volume].
    A TradingView 'Export chart data' CSV works as-is. Rows without a usable time or price are dropped."""
    df = pd.read_csv(path, sep=None, engine="python")  # the separator (comma, semicolon, tab) is detected
    df.columns = [str(c).strip().lower() for c in df.columns]
    tcol = next((c for c in ("timestamps", "time", "date", "datetime", "ts") if c in df.columns), None)
    if not tcol or not {"open", "high", "low", "close"} <= set(df.columns):
        raise DataError("File CSV cần có cột thời gian (time/date) và các cột open, high, low, close.")
    t = df[tcol]
    if pd.api.types.is_numeric_dtype(t):
        df["timestamps"] = pd.to_datetime(t, unit="ms" if t.abs().max() > 1e11 else "s", errors="coerce")
    else:
        df["timestamps"] = pd.to_datetime(t, utc=True, errors="coerce").dt.tz_localize(None)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    cols = ["open", "high", "low", "close", "volume"]
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
    df["volume"] = df["volume"].fillna(0.0)
    df = df.dropna(subset=["timestamps", "open", "high", "low", "close"])
    df = df[["timestamps"] + cols].sort_values("timestamps").drop_duplicates("timestamps", keep="last")
    return df.tail(n).reset_index(drop=True)


# Order tried when the requested exchange can't serve the pair (blocked region, pair not listed).
FALLBACK_ORDER = ["binance", "okx", "bybit", "bitget", "kucoin", "mexc", "kraken", "coinbase"]
# Binance's market-data-only host answers from regions where api.binance.com returns HTTP 451 (spot only).
BINANCE_DATA_HOST = "https://data-api.binance.vision/api/v3"
NICE = {"binance": "Binance", "okx": "OKX", "bybit": "Bybit", "bitget": "Bitget", "kucoin": "KuCoin", "mexc": "MEXC",
        "kraken": "Kraken", "coinbase": "Coinbase", "gateio": "Gate.io", "gate": "Gate.io"}


def _exchange(ex_id: str, data_host: bool = False) -> ccxt.Exchange:
    import ccxt  # imported here, not at the top: it is slow to load and the web endpoint never needs it

    ex_id = "gate" if ex_id == "gateio" and not hasattr(ccxt, "gateio") else ex_id
    cfg = {"enableRateLimit": True, "timeout": 15000}
    if os.environ.get("KRONOS_CA_BUNDLE"):  # only needed behind a TLS-inspecting proxy (development sandboxes)
        cfg["validateServerSsl"] = os.environ["KRONOS_CA_BUNDLE"]
    ex = getattr(ccxt, ex_id)(cfg)
    if data_host:
        ex.urls["api"]["public"] = BINANCE_DATA_HOST
        ex.options["fetchMarkets"] = {"types": ["spot"]}
        ex.options["fetchCurrencies"] = False
    return ex


def load_crypto(base: str, quote: str, perp: bool, preferred: str | None, tf: str, n: int) -> Market:
    """Candles for base/quote, trying the preferred exchange first and then the fallbacks."""
    order = ([preferred] if preferred else []) + [e for e in FALLBACK_ORDER if e != preferred]
    attempts = []
    for ex_id in order:
        quotes = [quote] + (["USD"] if quote == "USDT" and ex_id in ("coinbase", "kraken") and not perp else [])
        routes = [False] + ([True] if ex_id == "binance" and not perp else [])
        for data_host in routes:
            for q in quotes:
                sym = f"{base}/{q}:{q}" if perp else f"{base}/{q}"
                try:
                    df = fetch(_exchange(ex_id, data_host), sym, tf, n)
                except DataError as e:         # pair not listed / too few candles
                    attempts.append(f"{NICE.get(ex_id, ex_id)}: {e}")
                    continue
                except Exception as e:         # blocked region, network, unsupported timeframe
                    attempts.append(f"{NICE.get(ex_id, ex_id)}: {type(e).__name__}")
                    break
                label = f"{base}/{q} {'perp' if perp else 'spot'}"
                note = "" if ex_id == (preferred or ex_id) else f" (thay cho {NICE.get(preferred, preferred)})"
                m = Market(df, f"{NICE.get(ex_id, ex_id)}{note}", "UTC", True)
                m.label = label
                return m
    kind = "perp" if perp else "spot"
    raise DataError(f"Không lấy được nến {tf} cho {base}/{quote} {kind} ở sàn nào.\n" + "\n".join(f"• {a}" for a in attempts[:8]))


def load_yahoo(tv_symbol: str, tf: str, n: int) -> Market:
    ticker, note = to_yahoo(tv_symbol)
    df, tz = fetch_yahoo(ticker, tf, n)
    m = Market(df, f"Yahoo Finance {ticker}" + (f" ({note})" if note else ""), tz, False)
    m.label = tv_symbol
    return m


def future_index(ts: pd.Series, iv: int, always_open: bool, steps: int | None = None, hz: int | None = None) -> pd.DatetimeIndex:
    """Timestamps of the candles to forecast: either `steps` candles, or enough candles to cover `hz` seconds.

    Markets with trading hours only get candles at times the market has been seen trading, so nights, weekends
    and lunch breaks are skipped. There a horizon under a day counts trading time and a horizon of a day or more
    counts trading days.
    """
    last = ts.iloc[-1]
    step = pd.Timedelta(seconds=iv)
    if always_open or iv >= 604800:
        n = steps or max(1, round(hz / iv))
        return pd.date_range(last + step, periods=n, freq=f"{iv}s")
    recent = ts.iloc[-3000:]
    days = set(recent.dt.dayofweek)
    per_day = 1
    if iv >= 86400:
        ok = lambda t: t.weekday() in days
    else:
        per_day = int(recent.dt.date.value_counts().median())
        if recent.iloc[-1] - recent.iloc[0] >= pd.Timedelta(days=8):
            # Every weekday has been seen: remember exactly which (weekday, time) slots trade (half days, week open/close...)
            slots = set(zip(recent.dt.dayofweek, recent.dt.hour, recent.dt.minute))
            ok = lambda t: (t.weekday(), t.hour, t.minute) in slots
        else:
            # Less than a full week of history (1-minute stock data, a short CSV): the times of day are known, the
            # trading days are not. A weekend candle means a 24/7 market; otherwise assume Monday to Friday.
            times = set(zip(recent.dt.hour, recent.dt.minute))
            days = set(range(7)) if days & {5, 6} else days | {0, 1, 2, 3, 4}
            ok = lambda t: t.weekday() in days and (t.hour, t.minute) in times
    if steps:
        n = steps
    elif hz < 86400:
        n = max(1, round(hz / iv))
    else:
        n = max(1, round(hz / 86400 * len(days) / 7)) * per_day
    out, t = [], last
    for _ in range(n * 5000 + 10000):
        if len(out) == n:
            break
        t += step
        if ok(t):
            out.append(t)
    if len(out) < n:
        raise DataError("Mình không xác định được giờ giao dịch từ dữ liệu này nên chưa đặt được mốc thời gian cho các nến dự báo.")
    return pd.DatetimeIndex(out)
