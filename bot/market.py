"""Market data for the bot: crypto candles through ccxt (with exchange fallback), everything else from Yahoo Finance.

The data functions mirror kronos_local.py (the PC app). Nothing heavy is imported at module level
(ccxt and yfinance load on first use), so the bot's web endpoint starts fast.
"""
from __future__ import annotations

import math
import os
import re
import time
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
INDEX_ALIASES = {"SPX": "^GSPC", "NDX": "^NDX", "DJI": "^DJI", "VIX": "^VIX",
                 "NI225": "^N225", "HSI": "^HSI", "DAX": "^GDAXI", "UKX": "^FTSE", "DXY": "DX-Y.NYB"}
# Vietnamese indices and index futures: Yahoo lists some of the names but serves no history for them
NO_YAHOO = re.compile(r"VNINDEX|VN30|VN100|VNALL|VNXALL|HNXINDEX|HNX30|UPCOMINDEX|VN30F\w*")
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
    reading: int = 0   # which reading of the ticker was found: 0 is the first, 1.. index load_crypto's `alts`
    seen: pd.Series | None = None  # a longer run of candle times ending at df's last one: the trading hours are read from it
    session_end: pd.Timestamp | None = None  # exchange-local end of the regular session the source calls current, if it says


def seconds(s: str) -> int:
    s = str(s or "").strip()
    m = re.fullmatch(r"(\d+)([mhdwM])", s if s.endswith("M") else s.lower())
    if not m:
        raise DataError(f"Khoảng thời gian “{s}” không hợp lệ. Dùng dạng 15m, 1h, 4h, 1d, 1w.")
    return int(m.group(1)) * UNITS[m.group(2)]


PAGE = 100                                 # every exchange here serves at least this many candles per request
MAX_SPAN_MS = {"bitget": 89 * 86_400_000}  # Bitget refuses a request whose start and end are more than 90 days apart
BACK_PAGES = 16                            # extra requests one fetch may spend beyond the first
STALE_MS = 5 * 86_400_000                  # a newest candle older than this (a long weekend at most) means a dead market
SEEN = 3000                                # candle times kept to learn a market's trading hours from


def _is_network_error(e: Exception) -> bool:
    return any(c.__name__ == "NetworkError" for c in type(e).__mro__)  # ccxt's class, without importing ccxt here


def _window(ex: ccxt.Exchange, sym: str, tf: str, start: int, end: int, k: int, tf_ms: int) -> dict:
    """Candles with start <= time < end: one request, topped up while the exchange hands back only part of it."""
    out: dict = {}
    since = start - 1  # some exchanges treat the start time as exclusive
    for _ in range(3):
        got = {r[0]: r for r in ex.fetch_ohlcv(sym, tf, since=since, limit=k) if start <= r[0] < end}
        if not set(got) - set(out):
            break
        out.update(got)
        if max(out) + tf_ms >= end:
            break
        since = max(out) + 1
    return out


def fetch(ex: ccxt.Exchange, sym: str, tf: str, n: int) -> pd.DataFrame:
    """The last n closed candles: the newest page first, then older pages until there are enough.

    Reading backwards from now (rather than forwards from a date n candles ago) matters on exchanges that answer
    a request starting before the pair was listed with nothing at all.
    """
    ex.load_markets()
    if sym not in ex.markets or ex.markets[sym].get("active") is False:
        raise DataError(f"không có cặp {sym}")
    if tf not in (getattr(ex, "timeframes", None) or {tf: tf}):
        raise DataError(f"không có khung nến {tf}")
    tf_ms = seconds(tf) * 1000
    want = n + 1  # n closed candles and the one still forming
    rows = {r[0]: r for r in ex.fetch_ohlcv(sym, tf, limit=min(want + 1, 1000))}
    k = max(1, min(PAGE, MAX_SPAN_MS.get(ex.id, 10 ** 18) // tf_ms))
    budget = BACK_PAGES
    # A few exchanges count that request back from now but hand over only their own maximum, oldest first: read on to the present.
    while rows and budget and max(rows) + 2 * tf_ms <= ex.milliseconds():
        budget -= 1
        newest = max(rows)
        more = {r[0]: r for r in ex.fetch_ohlcv(sym, tf, since=newest + 1, limit=k) if r[0] > newest}
        if not more:
            break  # nothing newer: no trades since, or the market is closed for the weekend
        rows.update(more)
    while rows and budget and len(rows) < want:
        budget -= 1
        first = min(rows)
        try:
            older = _window(ex, sym, tf, first - k * tf_ms, first, k, tf_ms)
        except Exception as e:
            if _is_network_error(e) or len(rows) < 66:
                raise
            break  # the exchange refuses to go further back; what is here is enough to forecast from
        if not older:
            break  # nothing older: the pair was listed around here
        rows.update(older)
    now = ex.milliseconds()
    closed = [rows[t] for t in sorted(rows) if t + tf_ms <= now]  # without the forming candle or anything dated ahead
    if len(closed) < 64:
        raise DataError(f"chỉ có {len(closed)} nến {tf} cho {sym}")
    if now - (closed[-1][0] + tf_ms) > max(3 * tf_ms, STALE_MS):
        raise DataError(f"nến {tf} mới nhất của {sym} là từ {pd.Timestamp(closed[-1][0], unit='ms'):%d/%m/%Y} (cặp đã ngừng giao dịch?)")
    df = pd.DataFrame([r[:6] for r in closed[-n:]], columns=["ts", "open", "high", "low", "close", "volume"])
    df["timestamps"] = pd.to_datetime(df["ts"], unit="ms")
    return df


def to_yahoo(tv: str) -> tuple[str, str]:
    """TradingView-style symbol -> (Yahoo ticker, note shown next to it)."""
    if NO_YAHOO.fullmatch(tv.split(":")[-1].lstrip("^").removesuffix(".VN")):
        raise DataError(f"Yahoo Finance không có lịch sử cho {tv.split(':')[-1]}. Bạn mở biểu đồ đó trên TradingView, xuất dữ liệu "
                        f"(Export chart data) rồi gửi file CSV cho bot. Hoặc dùng quỹ ETF bám VN30: HOSE:E1VFVN30.")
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
    meta = t.history_metadata or {}
    tz = d.index.tz
    off = d.index[-1].strftime("%z") or "+0000"
    d.index = d.index.tz_localize(None)  # exchange-local wall clock
    d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    now = pd.Timestamp.now(tz=tz).tz_localize(None)
    session_end = _session_end(meta, tz)
    d = _closed_yahoo(d, tf, now, n, ticker, session_end=session_end, last_price=meta.get("regularMarketPrice"),
                      around_the_clock=meta.get("instrumentType") == "CRYPTOCURRENCY")
    d.attrs["session_end"] = session_end  # read by load_yahoo; kept off the return value, which callers unpack as a pair
    return d, f"UTC{off[:3]}:{off[3:]}"


def _session_end(meta: dict, tz) -> pd.Timestamp | None:
    """End of the regular session Yahoo calls current, as exchange-local wall-clock time."""
    try:
        end = meta["currentTradingPeriod"]["regular"]["end"]
        # newer yfinance hands back a tz-aware Timestamp, older ones raw epoch seconds
        end = pd.Timestamp(end) if isinstance(end, datetime) else pd.Timestamp(end, unit="s", tz="UTC")
        return end.tz_convert(tz).tz_localize(None)
    except Exception:
        return None


def _closed_yahoo(d: pd.DataFrame, tf: str, now: pd.Timestamp, n: int, ticker: str = "", session_end: pd.Timestamp | None = None,
                  last_price: float | None = None, around_the_clock: bool = False) -> pd.DataFrame:
    """Yahoo's raw candles -> the last n finished candles of timeframe tf.

    The index, `now` and `session_end` (end of the regular session Yahoo calls current) are exchange-local wall-clock
    times. Kept apart from the download so the rules can be tested.
    """
    d = d.copy()  # the caller's frame is left as it was

    def over(start: pd.Timestamp, end: pd.Timestamp) -> pd.Timestamp:
        """When a candle is finished: at its nominal end, or already at the session's close (the US 15:30 hour ends at 16:00)."""
        return session_end if session_end is not None and start < session_end < end else end

    if tf == "4h":
        d = d.dropna(subset=["open", "high", "low", "close"])
        if len(d) and over(d.index[-1], d.index[-1] + pd.Timedelta(hours=1)) > now:
            d = d.iloc[:-1]  # the hour still in progress
        hours = sorted({ts.hour * 60 + ts.minute for ts in d.index[-3000:]})  # minutes after midnight at which an hour opens
        d = d.resample("4h", origin="start_day").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    if tf == "1d" and len(d) and pd.isna(d["close"].iloc[-1]):
        # Yahoo often leaves today's daily close blank for a while after the session; use the last price
        px = last_price
        if px:
            i = d.index[-1]
            d.loc[i, "close"] = px
            d.loc[i, "high"] = max(d.loc[i, "high"], px)
            d.loc[i, "low"] = min(d.loc[i, "low"], px)
    d = d.dropna(subset=["open", "high", "low", "close"])
    d["volume"] = d["volume"].fillna(0.0)
    if tf in ("1d", "1w") and len(d) and (d["volume"] > 0).mean() > 0.5:
        # exchange holidays: Yahoo repeats the previous close with no volume; TradingView shows no candle there
        d = d[~((d["volume"] == 0) & (d["high"] == d["low"]))]
    if d.empty:
        raise DataError(f"Yahoo Finance không trả về nến {tf} nào dùng được cho {ticker}.")

    # drop the candle that is still forming
    last = d.index[-1]
    end = last + pd.Timedelta(seconds=seconds(tf))
    if tf == "4h":
        # A 4-hour candle is finished when the last hour that ever trades inside it is over (HOSE's 12:00 candle ends
        # with the 14:00 hour, not at 16:00), and not before (the US 08:00 candle includes the 11:30-12:30 hour).
        tod = last.hour * 60 + last.minute
        inside = [h for h in hours if tod <= h < tod + 240]
        if inside:
            end = last.normalize() + pd.Timedelta(minutes=inside[-1] + 60)
        end = over(last, end)
    elif seconds(tf) < 86400:
        end = over(last, end)
    elif tf == "1d":
        if session_end is not None:
            end = session_end if session_end.date() == last.date() else last  # another date: that session is over
    elif tf == "1w" and not around_the_clock:
        monday = last.normalize() - pd.Timedelta(days=last.weekday())
        end = monday + pd.Timedelta(days=5)      # Monday-to-Friday markets are done for the week on Saturday...
        if session_end is not None and session_end.date() == (monday + pd.Timedelta(days=4)).date():
            end = session_end                    # ...or already at Friday's close
    if end > now:
        d = d.iloc[:-1]

    d = d.tail(n).reset_index(names="timestamps")
    if len(d) < 64:
        raise DataError(f"Yahoo Finance chỉ có {len(d)} nến {tf} cho {ticker}; Kronos cần ít nhất 64. "
                        f"Bạn thử khung nến khác, hoặc xuất dữ liệu từ TradingView rồi gửi file CSV.")
    return d


def _csv_times(t: pd.Series) -> pd.Series:
    """The time column as tz-naive UTC timestamps. Dates such as 01/02/2026 are read both month-first and day-first;
    the reading that loses fewer rows wins, then the one that keeps the rows in order, then the shorter time span."""
    if pd.api.types.is_numeric_dtype(t):
        return pd.to_datetime(t, unit="ms" if t.abs().max() > 1e11 else "s", errors="coerce")
    best = None
    for dayfirst in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pandas warns when it has to guess the format
            ts = pd.to_datetime(t, utc=True, errors="coerce", dayfirst=dayfirst).dt.tz_localize(None)
        ok = ts.dropna()
        ordered = ok.is_monotonic_increasing or ok.is_monotonic_decreasing
        span = (ok.max() - ok.min()).total_seconds() if len(ok) else 0.0
        key = (len(ok), ordered, -span)
        if best is None or key > best[0]:
            best = (key, ts)
    return best[1]


def load_csv(path, n: int) -> pd.DataFrame:
    """CSV with a time column (unix seconds/ms or ISO date) plus open, high, low, close[, volume].
    A TradingView 'Export chart data' CSV works as-is. Rows without a usable time or price are dropped."""
    df = pd.read_csv(path, sep=None, engine="python")  # the separator (comma, semicolon, tab) is detected
    df.columns = [str(c).strip().lower() for c in df.columns]
    tcol = next((c for c in ("timestamps", "time", "date", "datetime", "ts") if c in df.columns), None)
    if not tcol or not {"open", "high", "low", "close"} <= set(df.columns):
        raise DataError("File CSV cần có cột thời gian (time/date) và các cột open, high, low, close.")
    df["timestamps"] = _csv_times(df[tcol])
    lost = int(df["timestamps"].isna().sum())
    if lost > max(2, 0.05 * len(df)):
        raise DataError(f"Mình không đọc được ngày giờ ở {lost}/{len(df)} dòng của file. Cột thời gian nên là dạng "
                        f"2026-12-31 08:00, 31/12/2026 hoặc số giây Unix (file xuất từ TradingView dùng được ngay).")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    cols = ["open", "high", "low", "close", "volume"]
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
    df["volume"] = df["volume"].fillna(0.0)
    df = df.dropna(subset=["timestamps", "open", "high", "low", "close"])
    df = df[["timestamps"] + cols].sort_values("timestamps").drop_duplicates("timestamps", keep="last")
    return df.tail(n).reset_index(drop=True)


def drop_forming(df: pd.DataFrame, iv: int, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """A CSV without its last candle when that candle is still forming (TradingView exports it too). `now` is tz-naive UTC.
    Only when it is certain: the market trades right after this candle, so the candle cannot have ended at a close."""
    now = pd.Timestamp.now("UTC").tz_localize(None) if now is None else now
    ts = df["timestamps"]
    last, step = ts.iloc[-1], pd.Timedelta(seconds=iv)
    if not (len(df) > 1 and last <= now < last + step):
        return df
    if iv >= 604800:
        # A stock's week is over on Friday evening, a coin's on Sunday night: until Friday both are still forming
        monday = last.normalize() + pd.Timedelta(days=1 if last.day_of_week == 6 else -last.day_of_week)
        forming = now < monday + pd.Timedelta(days=4)
    else:
        nxt = last + step
        same_time = (ts.dt.hour == nxt.hour) & (ts.dt.minute == nxt.minute)
        if ts.iloc[-1] - ts.iloc[0] >= pd.Timedelta(days=8):  # every weekday has been seen: Friday's last candle is not Monday's
            same_time &= ts.dt.day_of_week == nxt.day_of_week
            recent = ts >= last - pd.Timedelta(days=21)  # as in future_index: older candles sit an hour off after a clock change
            if last - ts[recent].iloc[0] >= pd.Timedelta(days=8):
                same_time &= recent
        forming = bool(ts.diff().dropna().eq(step).all()) or (iv < 86400 and bool(same_time.any()))
    return df.iloc[:-1].reset_index(drop=True) if forming else df


# Order tried when the requested exchange can't serve the pair (blocked region, pair not listed).
FALLBACK_ORDER = ["binance", "okx", "bybit", "bitget", "kucoin", "mexc", "kraken", "coinbase"]
# Binance's market-data-only host answers from regions where api.binance.com returns HTTP 451 (spot only).
BINANCE_DATA_HOST = "https://data-api.binance.vision/api/v3"
NICE = {"binance": "Binance", "okx": "OKX", "bybit": "Bybit", "bitget": "Bitget", "kucoin": "KuCoin", "mexc": "MEXC",
        "kraken": "Kraken", "coinbase": "Coinbase", "gateio": "Gate.io", "gate": "Gate.io"}


CHAIN_SECONDS = 40  # after this long no further exchange is tried


def _exchange(ex_id: str, data_host: bool = False, timeout: float = 15) -> ccxt.Exchange:
    import ccxt  # imported here, not at the top: it is slow to load and the web endpoint never needs it

    ex_id = "gate" if ex_id == "gateio" and not hasattr(ccxt, "gateio") else ex_id
    cfg = {"enableRateLimit": True, "timeout": int(timeout * 1000)}
    if os.environ.get("KRONOS_CA_BUNDLE"):  # only needed behind a TLS-inspecting proxy (development sandboxes)
        cfg["validateServerSsl"] = os.environ["KRONOS_CA_BUNDLE"]
    ex = getattr(ccxt, ex_id)(cfg)
    if data_host:
        ex.urls["api"]["public"] = BINANCE_DATA_HOST
        ex.options["fetchMarkets"] = {"types": ["spot"]}
        ex.options["fetchCurrencies"] = False
    return ex


def _symbols(base: str, quote: str, perp: bool, ex_id: str) -> list[tuple[str, str, str]]:
    """(ccxt symbol, base, quote) to look for on one exchange, most literal first."""
    quotes = [quote] + (["USD"] if quote == "USDT" and ex_id in ("coinbase", "kraken") and not perp else [])
    # Cheap coins trade as 1000PEPE, 1000000MOG, SHIB1000... on perpetual markets
    bases = [base] + ([f"1000{base}", f"{base}1000", f"10000{base}", f"1000000{base}", f"1M{base}"] if perp else [])
    out = [(f"{b}/{q}:{q}" if perp else f"{b}/{q}", b, q) for q in quotes for b in bases]
    if perp and quote == "USD":
        out.append((f"{base}/USD:{base}", base, "USD"))  # coin-margined (inverse) contracts: BTC/USD:BTC
    return out


def load_crypto(base: str, quote: str, perp: bool, preferred: str | None, tf: str, n: int, alts: list | None = None) -> Market:
    """Candles for base/quote, trying the preferred exchange first and then the fallbacks.

    `alts` are other ways to read what was typed, as [base, quote, perp]: the spot market when nobody asked for the
    perpetual, ETH priced in BTC for "ETHBTC". Each is looked for only after the one before was found on no exchange.
    """
    order = ([preferred] if preferred else []) + [e for e in FALLBACK_ORDER if e != preferred]
    deadline = time.monotonic() + CHAIN_SECONDS
    exchanges: dict = {}                # ccxt objects are reused between the two readings: markets load once
    down: dict[str, str] = {}           # exchange -> why it could not be reached at all
    missing: dict[str, list[str]] = {}  # reason -> exchanges that answered but do not have this
    untried: list[str] = []
    readings = [(base, quote, perp)] + [tuple(a) for a in alts or []]
    for i, (b0, q0, p0) in enumerate(readings):
        for ex_id in order:
            name = NICE.get(ex_id, ex_id)
            if ex_id in down:
                continue
            if time.monotonic() >= deadline:
                untried += [name] if name not in untried else []
                continue
            failures = []
            for data_host in [False] + ([True] if ex_id == "binance" and not p0 else []):
                try:
                    if (ex_id, data_host) not in exchanges:
                        left = deadline - time.monotonic()
                        exchanges[ex_id, data_host] = _exchange(ex_id, data_host, timeout=max(3.0, min(15.0, left)))
                    ex = exchanges[ex_id, data_host]
                    ex.load_markets()
                    found = [c for c in _symbols(b0, q0, p0, ex_id) if c[0] in ex.markets and ex.markets[c[0]].get("active") is not False]
                    if not found:
                        raise DataError(f"không có cặp {b0}/{q0} {'perp' if p0 else 'spot'}")
                    sym, b, q = found[0]
                    df = fetch(ex, sym, tf, n)
                except DataError as e:   # pair not listed, timeframe not offered, too few candles
                    failures.append((True, str(e)))
                    continue
                except Exception as e:   # blocked region, network trouble
                    failures.append((False, type(e).__name__))
                    continue
                # Closing hours leave many candles out (a weekend is 2 days in 7); a stray hole on a 24/7 pair does not count.
                span = (df["timestamps"].iloc[-1] - df["timestamps"].iloc[0]).total_seconds() / seconds(tf) + 1
                gaps = (span - len(df)) / span > 0.02
                note = "" if ex_id == (preferred or ex_id) else f" (thay cho {NICE.get(preferred, preferred)})"
                # a market with gaps (tokenised stocks closing for the weekend...) gets its forecast candles at times it has traded
                return Market(df, f"{name}{note}", "UTC", not bool(gaps), f"{b}/{q} {'perp' if p0 else 'spot'}", reading=i)
            answered = [why for ok, why in failures if ok]
            if answered:
                missing.setdefault(answered[0], []).append(name)
            else:
                down[ex_id] = failures[-1][1]
    lines = [f"• {why}: {', '.join(names)}" for why, names in missing.items()]
    lines += [f"• không kết nối được {NICE.get(e, e)} ({why})" for e, why in down.items()]
    lines += [f"• chưa kịp thử: {', '.join(untried)}"] if untried else []
    hint = ""
    if not preferred and missing and all(why.startswith("không có cặp") for why in missing):
        hint = "\nNếu đây là cổ phiếu, chỉ số hay forex, hãy ghi kèm sàn: HOSE:FPT, NASDAQ:AAPL, FX:EURUSD."
    raise DataError(f"Không lấy được nến {tf} cho {base}/{quote} {'perp' if perp else 'spot'} ở sàn nào.\n" + "\n".join(lines[:8]) + hint)


def load_yahoo(tv_symbol: str, tf: str, n: int) -> Market:
    ticker, note = to_yahoo(tv_symbol)
    df, tz = fetch_yahoo(ticker, tf, max(n, SEEN))  # more than the model reads: trading hours come from the longer run
    m = Market(df.tail(n).reset_index(drop=True), f"Yahoo Finance {ticker}" + (f" ({note})" if note else ""), tz, False,
               seen=df["timestamps"], session_end=df.attrs.get("session_end"))
    m.label = tv_symbol
    return m


def future_index(ts: pd.Series, iv: int, always_open: bool, steps: int | None = None, hz: int | None = None,
                 seen: pd.Series | None = None) -> pd.DatetimeIndex:
    """Timestamps of the candles to forecast: either `steps` candles, or enough candles to cover `hz` seconds.

    Markets with trading hours only get candles at times the market has been seen trading, so nights, weekends
    and lunch breaks are skipped. There a horizon under a day counts trading time, a horizon of some days counts
    sessions, and a horizon of a week or more counts calendar time.
    """
    last = ts.iloc[-1]
    step = pd.Timedelta(seconds=iv)
    half_up = lambda x: int(math.floor(x + 0.5))  # round() would turn 2.5 candles into 2
    if always_open or iv >= 604800:
        n = steps or max(1, half_up(hz / iv))
        return pd.date_range(last + step, periods=n, freq=f"{iv}s")
    recent = (ts if seen is None or not len(seen) or seen.iloc[-1] != last else seen).iloc[-SEEN:]
    days = set(recent.dt.day_of_week)
    per_day = 1
    if iv >= 86400:
        ok = lambda t: t.weekday() in days
    else:
        per_day = int(recent.dt.date.value_counts().median())
        if recent.iloc[-1] - recent.iloc[0] >= pd.Timedelta(days=8):
            # Every weekday has been seen: remember exactly which (weekday, time) slots trade (half days, week open/close...)
            # ...from the last three weeks when they are enough: older candles sit an hour off after a clock change (UTC data)
            w = recent[recent >= last - pd.Timedelta(days=21)]
            w = w if w.iloc[-1] - w.iloc[0] >= pd.Timedelta(days=8) else recent
            slots = set(zip(w.dt.day_of_week, w.dt.hour, w.dt.minute))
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
        n = max(1, half_up(hz / iv))
    else:
        # "3 days" is three sessions; from a week up, calendar time is converted (a week of stocks = 5 sessions)
        d = hz / 86400
        n = max(1, half_up(min(d, len(days)) if d < 7 else d * len(days) / 7)) * per_day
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


def utc_offset(tz: str) -> int:
    """Seconds east of UTC for a Market.tz such as "UTC+07:00" ("UTC" and anything unexpected: 0)."""
    m = re.fullmatch(r"UTC([+-])(\d{2}):(\d{2})", tz or "")
    return (1 if m.group(1) == "+" else -1) * (int(m.group(2)) * 3600 + int(m.group(3)) * 60) if m else 0


def next_close(mk: Market, iv: int) -> float:
    """When the candle after the market's last one is finished, as UTC epoch seconds (for /watch).

    Around the clock that is two candles after the last one opened. With trading hours it is the next candle the
    market has been seen trading, cut short at the session's close when the source says when that is. Where it does
    not, the answer errs late rather than early: a watch that looks too early finds nothing and has to come back.
    """
    ts = mk.df["timestamps"]
    last, step, day = ts.iloc[-1], pd.Timedelta(seconds=iv), pd.Timedelta(days=1)
    if mk.always_open:
        end = last + 2 * step
    else:
        start = future_index(ts, iv, False, steps=1, seen=mk.seen)[0]
        end = start + step
        tod = mk.session_end - mk.session_end.normalize() if mk.session_end is not None else None  # when a session ends
        if iv >= 604800:
            monday = start.normalize() - start.weekday() * day
            end = monday + 4 * day + tod if tod is not None else monday + 5 * day  # Friday's close, else Saturday
        elif iv >= 86400:
            end = start.normalize() + (tod if tod is not None else day)
        elif tod is not None and start < start.normalize() + tod < end:
            end = start.normalize() + tod
    return (end - pd.Timestamp(0)).total_seconds() - utc_offset(mk.tz)
