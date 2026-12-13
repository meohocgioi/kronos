"""Candle loading rules, with stand-ins for the exchanges and for Yahoo (no network).

Run with: python -m pytest bot/test_market.py
"""
import io

import numpy as np
import pandas as pd
import pytest

from bot import market
from bot.market import DataError

HOUR = 3_600_000
NOW = 1_800_000_000_000 + 25 * 60_000  # 25 minutes into an hour


class NetworkError(Exception):
    """Stands in for ccxt.NetworkError, which bot.market recognises by name."""


class FakeExchange:
    """An exchange with `count` hourly candles up to and including the one still forming."""

    def __init__(self, ex_id="okx", count=3000, cap=200, style="latest", span_limit=None, tf="1h", last_open=None,
                 symbols=("BTC/USDT:USDT",), timeframes=None, inactive=(), fail=None, fail_page=None, exclusive_since=False):
        self.id, self.cap, self.style, self.span_limit = ex_id, cap, style, span_limit
        self.tf_ms = market.seconds(tf) * 1000
        last_open = (NOW // self.tf_ms) * self.tf_ms if last_open is None else last_open
        self.times = [last_open - i * self.tf_ms for i in range(count)][::-1]
        self.markets = {s: {"active": s not in inactive} for s in symbols}
        self.timeframes = timeframes
        self.fail, self.fail_page, self.exclusive_since = fail, fail_page, exclusive_since
        self.requests = []

    def load_markets(self):
        if self.fail:
            raise self.fail

    def milliseconds(self):
        return NOW

    def row(self, t):
        price = 100 + (t // self.tf_ms) % 50
        return [t, price, price + 1, price - 1, price + 0.5, 10.0]

    def fetch_ohlcv(self, sym, tf, since=None, limit=None):
        self.requests.append((since, limit))
        limit = min(limit or self.cap, self.cap)
        if since is None:
            if self.style == "oldest-first":  # counts `limit` candles back from now, then hands over only the first `cap`
                asked = self.requests[-1][1]
                window = [t for t in self.times if t > NOW - asked * self.tf_ms]
                return [self.row(t) for t in window[:limit]]
            return [self.row(t) for t in self.times[-limit:]]
        if self.fail_page and len(self.requests) >= self.fail_page[0]:
            raise self.fail_page[1]
        if self.span_limit and limit * self.tf_ms > self.span_limit:
            raise ValueError("start and end are too far apart")
        ok = (lambda t: t > since) if self.exclusive_since else (lambda t: t >= since)
        return [self.row(t) for t in self.times if ok(t)][:limit]


def check(df, n, tf_ms=HOUR):
    ts = df["ts"].tolist()
    assert len(ts) == n and ts == sorted(set(ts))
    assert set(np.diff(ts)) == {tf_ms}                      # no holes
    assert ts[-1] + tf_ms <= NOW < ts[-1] + 2 * tf_ms       # ends with the last finished candle


@pytest.mark.parametrize("kw", [
    dict(),                                 # newest candles first, 200 per request
    dict(cap=100), dict(cap=1000),
    dict(style="oldest-first"),             # hands back the oldest part of the window that was asked for
    dict(exclusive_since=True),             # treats the start time as exclusive
])
def test_fetch_returns_the_last_closed_candles_without_holes(kw):
    ex = FakeExchange(**kw)
    check(market.fetch(ex, "BTC/USDT:USDT", "1h", 512), 512)
    assert len(ex.requests) <= 1 + market.BACK_PAGES


def test_fetch_respects_an_exchange_that_limits_how_far_apart_start_and_end_may_be():
    day = 86_400_000
    ex = FakeExchange(ex_id="bitget", tf="1d", cap=200, span_limit=90 * day, count=2000)
    check(market.fetch(ex, "BTC/USDT:USDT", "1d", 512), 512, day)


def test_fetch_takes_what_a_recently_listed_pair_has_and_refuses_too_little():
    assert len(market.fetch(FakeExchange(count=81), "BTC/USDT:USDT", "1h", 512)) == 80   # 80 closed + the forming one
    with pytest.raises(DataError, match="chỉ có 30 nến"):
        market.fetch(FakeExchange(count=31), "BTC/USDT:USDT", "1h", 512)


def test_fetch_refuses_dead_markets_unknown_pairs_and_missing_timeframes():
    stale = FakeExchange(last_open=(NOW // HOUR) * HOUR - 10 * 24 * HOUR)
    with pytest.raises(DataError, match="ngừng giao dịch"):
        market.fetch(stale, "BTC/USDT:USDT", "1h", 512)
    with pytest.raises(DataError, match="không có cặp"):
        market.fetch(FakeExchange(), "ETH/USDT:USDT", "1h", 512)
    with pytest.raises(DataError, match="không có cặp"):
        market.fetch(FakeExchange(inactive=("BTC/USDT:USDT",)), "BTC/USDT:USDT", "1h", 512)
    with pytest.raises(DataError, match="không có khung nến"):
        market.fetch(FakeExchange(timeframes={"1h": "1H", "1d": "1D"}), "BTC/USDT:USDT", "4h", 512)


def test_a_market_closed_for_the_weekend_is_not_dead():
    friday = (NOW // HOUR) * HOUR - 60 * HOUR  # last candle two and a half days ago
    df = market.fetch(FakeExchange(last_open=friday), "BTC/USDT:USDT", "1h", 512)
    assert len(df) == 512 and df["ts"].iloc[-1] == friday


def test_fetch_gives_up_on_network_trouble_but_keeps_what_it_has_when_the_exchange_refuses_older_pages():
    with pytest.raises(NetworkError):
        market.fetch(FakeExchange(fail_page=(2, NetworkError("down"))), "BTC/USDT:USDT", "1h", 512)
    df = market.fetch(FakeExchange(fail_page=(2, ValueError("too old"))), "BTC/USDT:USDT", "1h", 512)
    assert len(df) == 199  # the first page, without its forming candle


# ---------------------------------------------------------------- exchange chain

@pytest.fixture
def exchanges(monkeypatch):
    """market._exchange hands out the fakes registered here; anything else is an exchange that cannot be reached."""
    made = {}

    def fake(ex_id, data_host=False, timeout=15):
        key = (ex_id, data_host)
        if key not in made:
            made[key] = FakeExchange(ex_id=ex_id, fail=NetworkError("blocked"))
        return made[key]

    monkeypatch.setattr(market, "_exchange", fake)
    return made


def test_load_crypto_falls_back_and_says_which_exchange_it_used(exchanges):
    exchanges["okx", False] = FakeExchange(ex_id="okx")
    mk = market.load_crypto("BTC", "USDT", True, "binance", "1h", 512)
    assert mk.source == "OKX (thay cho Binance)" and mk.label == "BTC/USDT perp" and mk.always_open and mk.reading == 0
    check(mk.df, 512)
    assert market.load_crypto("BTC", "USDT", True, "okx", "1h", 512).source == "OKX"


def test_binance_spot_is_read_through_its_public_data_host_when_the_main_one_is_blocked(exchanges):
    exchanges["binance", True] = FakeExchange(ex_id="binance", symbols=("BTC/USDT",))
    mk = market.load_crypto("BTC", "USDT", False, "binance", "1h", 512)
    assert mk.source == "Binance" and mk.label == "BTC/USDT spot"


def test_cheap_coins_are_found_under_their_thousand_names_on_perpetual_markets(exchanges):
    exchanges["okx", False] = FakeExchange(ex_id="okx", symbols=("1000PEPE/USDT:USDT", "PEPE/USDT"))
    assert market.load_crypto("PEPE", "USDT", True, None, "1h", 512).label == "1000PEPE/USDT perp"
    assert market.load_crypto("PEPE", "USDT", False, None, "1h", 512).label == "PEPE/USDT spot"


def test_other_readings_are_tried_only_after_the_first_is_found_nowhere(exchanges):
    exchanges["okx", False] = FakeExchange(ex_id="okx", symbols=("ETH/BTC", "NEW/USDT"))
    exchanges["bybit", False] = FakeExchange(ex_id="bybit", symbols=("NEW/USDT:USDT",))
    mk = market.load_crypto("ETHBTC", "USDT", True, None, "1h", 512, alts=[["ETHBTC", "USDT", False], ["ETH", "BTC", False]])
    assert (mk.label, mk.reading, mk.source) == ("ETH/BTC spot", 2, "OKX")
    # the perpetual exists on a later exchange: it wins over the spot market of an earlier one
    mk = market.load_crypto("NEW", "USDT", True, None, "1h", 512, alts=[["NEW", "USDT", False]])
    assert (mk.label, mk.reading, mk.source) == ("NEW/USDT perp", 0, "Bybit")


def test_coinbase_and_kraken_spot_fall_back_to_the_dollar_pair(exchanges):
    exchanges["coinbase", False] = FakeExchange(ex_id="coinbase", symbols=("BTC/USD",))
    assert market.load_crypto("BTC", "USDT", False, "coinbase", "1h", 512).label == "BTC/USD spot"


def test_a_pair_found_nowhere_is_explained(exchanges):
    exchanges["okx", False] = FakeExchange(ex_id="okx")
    exchanges["bybit", False] = FakeExchange(ex_id="bybit", timeframes={"1d": "D"}, symbols=("FPT/USDT:USDT",))
    with pytest.raises(DataError) as e:
        market.load_crypto("FPT", "USDT", True, None, "1h", 512)
    text = str(e.value)
    assert "không có cặp FPT/USDT perp: OKX" in text and "không có khung nến 1h: Bybit" in text
    assert "không kết nối được Binance (NetworkError)" in text
    assert "HOSE:FPT" not in text                      # one exchange does list it: not a stock typed without its exchange
    with pytest.raises(DataError, match="HOSE:FPT"):   # listed nowhere: perhaps a stock
        market.load_crypto("VNM", "USDT", True, None, "1h", 512)


def test_the_chain_stops_trying_exchanges_after_its_time_limit(exchanges, monkeypatch):
    clock = iter(range(0, 100000, 30))  # every look at the clock is 30 seconds later
    monkeypatch.setattr(market.time, "monotonic", lambda: next(clock))
    with pytest.raises(DataError, match="chưa kịp thử"):
        market.load_crypto("BTC", "USDT", True, None, "1h", 512)


def test_a_market_with_weekend_gaps_gets_trading_hours(exchanges):
    ex = FakeExchange(ex_id="okx", symbols=("AAPL/USDT:USDT",))
    ex.times = [t for t in ex.times if pd.Timestamp(t, unit="ms").weekday() < 5]  # a tokenised stock: no weekend candles
    exchanges["okx", False] = ex
    assert market.load_crypto("AAPL", "USDT", True, None, "1h", 512).always_open is False


def test_a_stray_missing_candle_does_not_give_a_round_the_clock_pair_trading_hours(exchanges):
    ex = FakeExchange(ex_id="okx", tf="1m")
    del ex.times[-200]                                   # one minute the exchange has no candle for
    exchanges["okx", False] = ex
    m = market.load_crypto("BTC", "USDT", True, None, "1m", 512)
    assert m.always_open is True
    f = market.future_index(m.df["timestamps"], 60, m.always_open, steps=3)
    assert f[0] == m.df["timestamps"].iloc[-1] + pd.Timedelta(minutes=1)


def test_coin_margined_perpetuals_are_looked_for_under_their_own_name():
    assert ("BTC/USD:BTC", "BTC", "USD") in market._symbols("BTC", "USD", True, "bybit")
    assert all(not sym.endswith(":BTC") for sym, _, _ in market._symbols("BTC", "USDT", True, "bybit"))
    assert all(":" not in sym for sym, _, _ in market._symbols("BTC", "USD", False, "kraken"))


# ---------------------------------------------------------------- Yahoo

def frame(index, volume=1000.0):
    close = 100 + np.arange(len(index)) * 0.1
    return pd.DataFrame({"open": close - 0.05, "high": close + 0.5, "low": close - 0.5, "close": close, "volume": volume},
                        index=pd.DatetimeIndex(index))


def us_hours(days):
    return [pd.Timestamp(d) + pd.Timedelta(hours=h, minutes=30) for d in days for h in range(9, 16)]  # 09:30 ... 15:30


def test_yahoo_daily_drops_today_only_while_the_session_is_open():
    d = frame(pd.bdate_range("2026-01-01", periods=100))
    last = d.index[-1]
    close, t = last + pd.Timedelta(hours=16), lambda h: last + pd.Timedelta(hours=h)
    assert market._closed_yahoo(d, "1d", t(11), 512, session_end=close)["timestamps"].iloc[-1] == d.index[-2]
    assert market._closed_yahoo(d, "1d", t(17), 512, session_end=close)["timestamps"].iloc[-1] == last
    # Yahoo already talks about the next session: the last candle belongs to a finished one
    assert market._closed_yahoo(d, "1d", t(30), 512, session_end=close + pd.Timedelta(days=1))["timestamps"].iloc[-1] == last


def test_yahoo_daily_fills_a_blank_close_and_skips_holiday_rows():
    d = frame(pd.bdate_range("2026-01-01", periods=100))
    d.iloc[-1, d.columns.get_loc("close")] = np.nan
    after_close = dict(now=d.index[-1] + pd.Timedelta(hours=20), session_end=d.index[-1] + pd.Timedelta(hours=16))
    out = market._closed_yahoo(d, "1d", n=512, last_price=123.0, **after_close)
    assert out["close"].iloc[-1] == 123.0 and out["high"].iloc[-1] == 123.0
    assert len(market._closed_yahoo(d, "1d", n=512, **after_close)) == 99       # no price to fill it with: the row is left out
    d = frame(pd.bdate_range("2026-01-01", periods=100))
    holiday = d.index[50]
    d.loc[holiday, ["open", "high", "low", "close", "volume"]] = [50.0, 50.0, 50.0, 50.0, 0.0]
    out = market._closed_yahoo(d, "1d", d.index[-1] + pd.Timedelta(days=2), 512)
    assert holiday not in set(out["timestamps"]) and len(out) == 99
    fx = frame(pd.bdate_range("2026-01-01", periods=100), volume=0.0)       # forex has no volume at all: nothing is dropped
    assert len(market._closed_yahoo(fx, "1d", fx.index[-1] + pd.Timedelta(days=2), 512)) == 100


def test_yahoo_weekly_candle_is_finished_after_friday():
    d = frame(pd.date_range("2024-01-01", periods=120, freq="7D"))             # Mondays
    monday = d.index[-1]
    at = lambda days, h=12: monday + pd.Timedelta(days=days, hours=h)
    assert market._closed_yahoo(d, "1w", at(2), 512)["timestamps"].iloc[-1] == d.index[-2]      # Wednesday: still forming
    assert market._closed_yahoo(d, "1w", at(5), 512)["timestamps"].iloc[-1] == monday           # Saturday: done
    friday_close = monday + pd.Timedelta(days=4, hours=16)
    assert market._closed_yahoo(d, "1w", at(4, 17), 512, session_end=friday_close)["timestamps"].iloc[-1] == monday
    assert market._closed_yahoo(d, "1w", at(4, 15), 512, session_end=friday_close)["timestamps"].iloc[-1] == d.index[-2]
    # a market that never closes: the week ends seven days after it opened
    assert market._closed_yahoo(d, "1w", at(5), 512, around_the_clock=True)["timestamps"].iloc[-1] == d.index[-2]


def test_yahoo_four_hour_candles_close_with_the_last_hour_that_trades_inside_them():
    d = frame(us_hours(pd.bdate_range("2026-01-05", periods=60)))
    day = d.index[-1].normalize()
    at = lambda h, m=0: day + pd.Timedelta(hours=h, minutes=m)
    full = market._closed_yahoo(d, "4h", at(18), 512)
    assert list(full["timestamps"].iloc[-2:]) == [at(8), at(12)]                # two candles a day: 08:00 and 12:00
    assert full["volume"].iloc[-1] == 4000 and full["volume"].iloc[-2] == 3000
    morning = d[d.index <= at(11, 30)]                                           # the 11:30 hour is the morning candle's last
    yesterday = sorted(set(d.index.normalize()))[-2]
    assert market._closed_yahoo(morning, "4h", at(12, 10), 512)["timestamps"].iloc[-1] == yesterday + pd.Timedelta(hours=12)
    assert market._closed_yahoo(morning, "4h", at(12, 31), 512)["timestamps"].iloc[-1] == at(8)
    assert market._closed_yahoo(morning, "4h", at(12, 31), 512)["volume"].iloc[-1] == 3000


def test_yahoo_final_hour_is_finished_when_the_session_closes():
    d = frame(us_hours(pd.bdate_range("2026-01-05", periods=60)))     # the 15:30 hour lasts only until the 16:00 close
    day = d.index[-1].normalize()
    at = lambda h, m=0: day + pd.Timedelta(hours=h, minutes=m)
    last = lambda tf, now: market._closed_yahoo(d, tf, now, 512, session_end=at(16))["timestamps"].iloc[-1]
    assert last("1h", at(15, 45)) == at(14, 30)                       # still trading: the final hour is left out
    assert last("1h", at(16, 5)) == at(15, 30)                        # closed: it counts, without waiting until 16:30
    assert last("4h", at(15, 45)) == at(8) and last("4h", at(16, 5)) == at(12)
    h4 = market._closed_yahoo(frame(d.index), "4h", at(16, 5), 512, session_end=at(16))
    assert h4["volume"].iloc[-1] == 4000                              # the 12:00 candle is closed with its final hour in it
    assert market._closed_yahoo(d, "1h", at(16, 5), 512)["timestamps"].iloc[-1] == at(14, 30)   # close unknown: wait the full hour
    midday = d[d.index <= at(12, 30)]
    assert market._closed_yahoo(midday, "1h", at(12, 40), 512, session_end=at(16))["timestamps"].iloc[-1] == at(11, 30)


def test_yahoo_trading_hours_come_from_a_longer_run_than_the_model_reads(monkeypatch):
    asked = []

    def fake_fetch(ticker, tf, n):
        asked.append(n)
        return pd.DataFrame({"timestamps": pd.date_range(end="2026-12-09 12:00", periods=n, freq="1min"), "close": 1.0}), "UTC"

    monkeypatch.setattr(market, "fetch_yahoo", fake_fetch)
    m = market.load_yahoo("FX:EURUSD", "1m", 512)
    assert asked == [market.SEEN] and len(m.df) == 512 and len(m.seen) == market.SEEN > 512
    assert m.seen.iloc[-1] == m.df["timestamps"].iloc[-1]
    assert market.future_index(m.df["timestamps"], 60, m.always_open, steps=1, seen=m.seen)[0] == pd.Timestamp("2026-12-09 12:01")


def test_yahoo_needs_enough_candles():
    d = frame(pd.bdate_range("2026-01-01", periods=40))
    with pytest.raises(DataError, match="chỉ có 40 nến"):
        market._closed_yahoo(d, "1d", d.index[-1] + pd.Timedelta(days=3), 512, ticker="X")


@pytest.mark.parametrize("name", ["VNINDEX", "HOSE:VNINDEX", "^VNINDEX", "HOSE:VN30", "VN30F1M", "HNXINDEX", "VNINDEX.VN"])
def test_vietnamese_indices_are_explained_not_fetched(name):
    with pytest.raises(DataError, match="CSV"):
        market.to_yahoo(name)


def test_yahoo_symbols():
    assert market.to_yahoo("HOSE:HPG") == ("HPG.VN", "")
    assert market.to_yahoo("NASDAQ:AAPL") == ("AAPL", "") and market.to_yahoo("NYSE:BRK.B") == ("BRK-B", "")
    assert market.to_yahoo("FX:EURUSD") == ("EURUSD=X", "") and market.to_yahoo("OANDA:XAUUSD")[0] == "GC=F"
    assert market.to_yahoo("HKEX:700") == ("0700.HK", "") and market.to_yahoo("CME_MINI:ES1!")[0] == "ES=F"
    assert market.to_yahoo("GC=F") == ("GC=F", "")
    with pytest.raises(DataError):
        market.to_yahoo("HNX:SHS")


# ---------------------------------------------------------------- CSV

def csv(times):
    return io.StringIO("time,open,high,low,close\n" + "\n".join(f"{t},1,2,0.5,1.5" for t in times))


def test_csv_dates_are_read_day_first_or_month_first_whichever_fits():
    days = pd.date_range("2026-01-20", periods=100, freq="D")
    assert list(market.load_csv(csv(days.strftime("%d/%m/%Y")), 512)["timestamps"]) == list(days)   # 20/01/2026: only day-first works
    assert list(market.load_csv(csv(days.strftime("%m/%d/%Y")), 512)["timestamps"]) == list(days)   # 01/20/2026: only month-first
    early = pd.date_range("2026-01-01", periods=12, freq="D")                                       # 01/01 ... 12/01: both parse
    got = market._csv_times(pd.Series(early.strftime("%d/%m/%Y")))
    assert list(got) == list(early)                                                                 # twelve days in a row, not twelve months
    assert list(market.load_csv(csv(days.strftime("%Y-%m-%d %H:%M")), 512)["timestamps"]) == list(days)
    secs = [1_700_000_000 + 3600 * i for i in range(80)]
    assert market.load_csv(csv(secs), 512)["timestamps"].iloc[0] == pd.Timestamp(secs[0], unit="s")
    assert market.load_csv(csv([s * 1000 for s in secs]), 512)["timestamps"].iloc[-1] == pd.Timestamp(secs[-1], unit="s")


def test_csv_with_unreadable_dates_is_refused_rather_than_silently_shortened():
    rows = list(pd.date_range("2026-01-01", periods=80, freq="D").strftime("%Y-%m-%d"))
    assert len(market.load_csv(csv(rows + ["tổng cộng"]), 512)) == 80          # a stray footer row is fine
    with pytest.raises(DataError, match="không đọc được ngày giờ"):
        market.load_csv(csv(rows + ["??"] * 20), 512)


def test_csv_candle_that_is_still_forming_is_left_out_only_when_that_is_certain():
    table = lambda times: pd.DataFrame({"timestamps": pd.DatetimeIndex(times), "close": 1.0})
    last = lambda df, iv, now: market.drop_forming(df, iv, pd.Timestamp(now))["timestamps"].iloc[-1]
    h4 = table(pd.date_range(end="2026-12-13 20:00", periods=100, freq="4h"))                # a coin: no gaps at all
    assert last(h4, 4 * 3600, "2026-12-13 20:34") == pd.Timestamp("2026-12-13 16:00")        # 34 minutes into its candle
    assert last(h4, 4 * 3600, "2026-12-14 00:01") == pd.Timestamp("2026-12-13 20:00")        # exported after it closed
    assert last(h4, 4 * 3600, "2026-12-20 09:00") == pd.Timestamp("2026-12-13 20:00")        # an old file
    stock = table(us_hours(pd.bdate_range("2026-11-02", periods=30)))                        # ends Friday 15:30
    friday = stock["timestamps"].iloc[-1].normalize()
    assert last(stock, 3600, friday + pd.Timedelta(hours=16, minutes=5)) == friday + pd.Timedelta(hours=15, minutes=30)  # after the close
    morning = stock[stock["timestamps"] <= friday + pd.Timedelta(hours=11, minutes=30)]
    assert last(morning, 3600, friday + pd.Timedelta(hours=12)) == friday + pd.Timedelta(hours=10, minutes=30)           # mid-session
    daily = table(pd.bdate_range("2026-06-01", periods=100))
    assert last(daily, 86400, daily["timestamps"].iloc[-1] + pd.Timedelta(hours=15)) == daily["timestamps"].iloc[-1]      # cannot tell: kept
    fx = table([t for t in pd.date_range("2026-11-02", "2026-12-11 20:00", freq="4h") if t.weekday() < 5])   # Monday 00:00 ... Friday 20:00
    assert last(fx, 4 * 3600, "2026-12-11 22:30") == pd.Timestamp("2026-12-11 20:00")        # closed for the weekend: finished
    assert last(fx[fx["timestamps"] <= "2026-12-10 12:00"], 4 * 3600, "2026-12-10 13:00") == pd.Timestamp("2026-12-10 08:00")
    ny = pd.DatetimeIndex(us_hours(pd.bdate_range("2026-01-05", "2026-06-12")), tz="America/New_York")
    summer = table(ny.tz_convert("UTC").tz_localize(None))                                   # UTC file: 19:30 last in summer, 20:30 in winter
    assert last(summer, 3600, "2026-06-12 20:05") == pd.Timestamp("2026-06-12 19:30")        # after the close: winter's 20:30 says nothing
    assert last(summer[summer["timestamps"] <= "2026-06-12 17:30"], 3600, "2026-06-12 18:00") == pd.Timestamp("2026-06-12 16:30")
    weekly = table(pd.date_range(end="2026-12-07 02:00", periods=100, freq="7D"))            # weeks stamped at Monday's open
    assert last(weekly, 7 * 86400, "2026-12-09 05:00") == pd.Timestamp("2026-11-30 02:00")   # Wednesday: the week is forming
    assert last(weekly, 7 * 86400, "2026-12-12 05:00") == pd.Timestamp("2026-12-07 02:00")   # Saturday: a stock's week is done
    sundays = table(pd.date_range(end="2026-12-06 22:00", periods=100, freq="7D"))           # forex weeks open on Sunday night
    assert last(sundays, 7 * 86400, "2026-12-09 05:00") == pd.Timestamp("2026-11-29 22:00")
    assert last(sundays, 7 * 86400, "2026-12-12 05:00") == pd.Timestamp("2026-12-06 22:00")
    assert len(market.drop_forming(h4, 4 * 3600, pd.Timestamp("2026-12-13 20:34"))) == 99
    assert list(market.drop_forming(h4, 4 * 3600, pd.Timestamp("2026-12-13 20:34")).index) == list(range(99))


# ---------------------------------------------------------------- forecast candle times

def test_horizons_round_half_up_and_count_sessions():
    day = 86400
    crypto = pd.Series(pd.date_range("2026-01-01", periods=200, freq="4h"))
    assert len(market.future_index(crypto, 4 * 3600, True, hz=10 * 3600)) == 3          # 2.5 candles -> 3, not 2
    assert len(market.future_index(crypto, 4 * 3600, True, hz=3 * 3600)) == 1
    daily = pd.Series(pd.bdate_range("2025-06-02", periods=150))                         # a Monday-to-Friday market
    assert len(market.future_index(daily, day, False, hz=3 * day)) == 3                  # "3 days" = 3 sessions
    assert len(market.future_index(daily, day, False, hz=6 * day)) == 5                  # six days: never more than its week
    assert len(market.future_index(daily, day, False, hz=7 * day)) == 5
    assert len(market.future_index(daily, day, False, hz=30 * day)) == 21                # a month of sessions
    assert len(market.future_index(daily, day, False, steps=4)) == 4
    weekly = pd.Series(pd.date_range("2024-01-01", periods=120, freq="7D"))
    assert len(market.future_index(weekly, 7 * day, False, hz=30 * day)) == 4


def test_trading_hours_are_read_from_more_history_than_the_model_is_given():
    # One-minute candles of a market that trades round the clock on weekdays: 512 of them cover 8.5 hours of the day
    seen = pd.Series(pd.date_range(end="2026-12-09 12:00", periods=3000, freq="1min"))       # ends on a Wednesday
    ts = seen.iloc[-512:].reset_index(drop=True)
    assert market.future_index(ts, 60, False, steps=1, seen=seen)[0] == pd.Timestamp("2026-12-09 12:01")
    assert market.future_index(ts, 60, False, steps=1)[0] > pd.Timestamp("2026-12-09 20:00")  # what 512 candles alone would say
    other = pd.Series(pd.date_range(end="2026-12-08 12:00", periods=3000, freq="1min"))       # does not end where ts ends: ignored
    assert market.future_index(ts, 60, False, steps=1, seen=other)[0] == market.future_index(ts, 60, False, steps=1)[0]


def test_a_holiday_week_does_not_remove_that_weekday_from_the_next_one():
    days = [d for d in pd.bdate_range("2026-10-01", "2026-12-02") if d != pd.Timestamp("2026-11-26")]   # Thanksgiving
    times = [d + pd.Timedelta(minutes=m) for d in days
             for m in range(570, 780 if d == pd.Timestamp("2026-11-27") else 960, 5)]                    # a half day after it
    seen = pd.Series(pd.DatetimeIndex(times))
    ts = seen.iloc[-512:].reset_index(drop=True)
    f = market.future_index(ts, 300, False, hz=3 * 86400, seen=seen)
    assert f[0] == pd.Timestamp("2026-12-03 09:30")                                                      # a Thursday
    assert [int(n) for n in pd.Series(f.date).value_counts().sort_index()] == [78, 78, 78]


def test_candle_times_in_utc_follow_the_clock_change():
    # New York hours stamped in UTC, as a TradingView export has them: 13:30-19:30 in summer, 14:30-20:30 in winter
    local = pd.DatetimeIndex(us_hours(pd.bdate_range("2026-08-20", "2026-12-11")), tz="America/New_York")
    ts = pd.Series(local.tz_convert("UTC").tz_localize(None)).iloc[-512:].reset_index(drop=True)
    f = market.future_index(ts, 3600, False, steps=9)
    assert f[0] == pd.Timestamp("2026-12-14 14:30") and f[6] == pd.Timestamp("2026-12-14 20:30")
    assert f[7] == pd.Timestamp("2026-12-15 14:30")                                                      # seven candles a day, not eight
