"""Run with: python -m pytest bot/test_parse.py"""
import unicodedata

import pytest

from bot import market
from bot.parse import ParseError, parse

SPOT = lambda base, quote="USDT": [[base, quote, False]]  # the fallback reading when nobody asked for the perpetual


@pytest.mark.parametrize("text, expect", [
    ("#LTC:Binance H4 500", dict(base="LTC", quote="USDT", perp=True, exchange="binance", interval="4h", steps=6, paths=500)),
    ("LTC binanace 4h 500 next 1d", dict(base="LTC", exchange="binance", interval="4h", horizon="1d", steps=None, paths=500)),
    ("BINANCE:LTCUSDT.P 4h", dict(base="LTC", quote="USDT", perp=True, exchange="binance", paths=500, alts=None)),
    ("eth/btc okx d1 spot", dict(base="ETH", quote="BTC", perp=False, exchange="okx", interval="1d")),
    ("sol bybit m15 300 tới 3 giờ", dict(base="SOL", exchange="bybit", interval="15m", horizon="3h", paths=300)),
    ("BTC H4 30 nến base", dict(base="BTC", steps=30, model="base")),
    ("#LTC:Binance H4 1d", dict(interval="4h", horizon="1d")),
    ("COINBASE:BTCUSD d", dict(base="BTC", quote="USD", perp=False, exchange="coinbase", interval="1d")),
    ("HOSE:HPG D1 200", dict(kind="yahoo", symbol="HOSE:HPG", interval="1d", paths=200)),
    ("GC=F d1", dict(kind="yahoo", symbol="GC=F")),
    ("OANDA:XAUUSD D1 trong 2 tuần", dict(kind="yahoo", symbol="OANDA:XAUUSD", horizon="2w")),
    ("btc", dict(base="BTC", quote="USDT", perp=True, exchange=None, interval="4h", steps=6, paths=500, model="small")),
    # punctuation, separators and keyboards
    ("(btc) h4.", dict(base="BTC", interval="4h")),
    ("btc, h4; 300", dict(base="BTC", interval="4h", paths=300)),
    ("ｂｔｃ　ｈ４", dict(base="BTC", interval="4h")),
    ("/f btc d1", dict(base="BTC", interval="1d")),
    ("$doge 1h", dict(base="DOGE", interval="1h")),
    # ways to write the pair and the market
    ("btc usdt h4", dict(base="BTC", quote="USDT", perp=True)),
    ("eth usdc okx spot", dict(base="ETH", quote="USDC", perp=False, exchange="okx")),
    ("btc_usdt", dict(base="BTC", quote="USDT")),
    ("btc.p", dict(base="BTC", perp=True, alts=None)),
    ("BTC-PERP", dict(base="BTC", quote="USDT", perp=True, alts=None)),
    ("BTC-USDT-SWAP h1", dict(base="BTC", quote="USDT", perp=True, interval="1h")),
    ("btc coinbase", dict(base="BTC", quote="USDT", perp=False, exchange="coinbase")),
    ("FDUSD", dict(base="FDUSD", quote="USDT")),                 # a coin, not "FD priced in USD"
    ("币安人生 h4", dict(base="币安人生", quote="USDT")),
    # how far to forecast
    ("btc 3 ngày", dict(horizon="3d", steps=None)),
    ("btc h4 2 tuần", dict(interval="4h", horizon="2w")),
    ("sol 12 cây", dict(steps=12)),
    ("eth h4 30 nến tới", dict(interval="4h", steps=30, horizon=None)),   # the amount first, as the help text writes it
    ("btc 3 ngày tới", dict(base="BTC", horizon="3d", steps=None)),
    ("btc 3 ngày nữa 200", dict(base="BTC", horizon="3d", paths=200)),
    ("btc h4 tới 6 nến tới", dict(interval="4h", steps=6)),
    ("BINANCE:BTCUSDT.P 1h next 6 candles", dict(interval="1h", steps=6, horizon=None)),
    ("btc d w", dict(interval="1d", horizon="1w")),
    ("btc h4 next 1M", dict(interval="4h", horizon="30d")),      # a month: one minute is less than a candle
    ("btc m1 next 30M", dict(interval="1m", horizon="30m")),
    ("btc 500 paths", dict(paths=500, paths_given=True, steps=6)),
    ("btc h4 1000 200 nến", dict(paths=1000, steps=200)),
    # names that look like something else
    ("eden 4h", dict(base="EDEN", interval="4h", horizon=None)),          # not "e" + "đến 4h"
    ("next h4", dict(base="NEXT", interval="4h")),
    ("toi h4", dict(base="TOI", interval="4h", horizon=None)),            # a coin, not "tới"
    ("H100", dict(base="H100", interval="4h", interval_given=False)),     # no such timeframe: a coin
    ("binancelife h4", dict(base="BINANCELIFE", exchange=None)),          # resembles an exchange name, is a coin
    # things that are not coins
    ("EURUSD h1", dict(kind="yahoo", symbol="FX:EURUSD")),
    ("XAUUSD d1", dict(kind="yahoo", symbol="OANDA:XAUUSD")),
    ("VNINDEX d1", dict(kind="yahoo", symbol="HOSE:VNINDEX")),
    ("NASDAQ:AAPL", dict(kind="yahoo", symbol="NASDAQ:AAPL")),
    ("ES1!", dict(kind="yahoo", symbol="ES1!")),
    ("^GSPC d1", dict(kind="yahoo", symbol="^GSPC")),
    ("HPG.VN d1", dict(kind="yahoo", symbol="HPG.VN")),
])
def test_parse(text, expect):
    got = parse(text).to_dict()
    assert {k: got[k] for k in expect} == expect


@pytest.mark.parametrize("text, alts", [
    ("btc", SPOT("BTC")),                                                       # the perpetual was only a default
    ("btc perp", None), ("btc spot", None), ("kraken:eth", None),
    ("btc/usdc h4", SPOT("BTC", "USDC")),
    ("ETHBTC", [["ETHBTC", "USDT", False], ["ETH", "BTC", False]]),             # the coin ETHBTC, then ETH priced in BTC
    ("ethbtc spot", [["ETH", "BTC", False]]),
    ("CRVUSD", [["CRVUSD", "USDT", True], ["CRVUSD", "USDT", False]]),          # CRV in dollars, then the coin CRVUSD
    ("bfusd binance", [["BFUSD", "USDT", True], ["BFUSD", "USDT", False]]),     # naming the exchange changes nothing about that
])
def test_other_readings_of_the_same_words(text, alts):
    assert parse(text).alts == alts


def test_vietnamese_indices_lead_to_an_explanation():
    with pytest.raises(market.DataError, match="CSV"):
        market.to_yahoo(parse("vn30 d1").symbol)


def test_timeframe_and_paths_named_or_defaulted():
    assert parse("btc").interval_given is False and parse("btc h4").interval_given is True
    assert parse("btc h4").paths_given is False and parse("btc h4 500").paths_given is True


def test_decomposed_vietnamese_is_understood():
    for text in ("btc h4 tới 3 ngày", "eth h4 30 nến base", "sol bybit m15 300 tới 3 giờ"):
        assert parse(unicodedata.normalize("NFD", text)).to_dict() == parse(text).to_dict()


def test_errors_echo_only_a_short_piece_of_the_message():
    with pytest.raises(ParseError) as e:
        parse("btc " + "x" * 5000 + " " + "y" * 5000)
    assert len(str(e.value)) < 300


@pytest.mark.parametrize("text", ["", "h4 500", "btc foo bar", "XYZ:ABC h4", "ltc h7", "btc h4 5000", "btc 500 nến", "btc h4 1001",
                                  "btc eth h4", "HOSE:HPG usd"])
def test_rejects(text):
    with pytest.raises(ParseError):
        parse(text)


@pytest.mark.parametrize("text, hint", [
    ("btc 1M", "M1 hoặc 1m"),                    # a month on TradingView, a minute elsewhere: say both
    ("btc monthly", "W1"),
    ("btc 4 giờ", "khung nến hay khoảng dự báo"),
    ("W h4", "WUSDT"),                           # W is also a coin: say how to ask for it
    ("spot h4", "SPOTUSDT"),
    ("base h4", "BASEUSDT"),
    ("USDT", "USDT/USD"),
])
def test_errors_say_what_to_type_instead(text, hint):
    with pytest.raises(ParseError, match=hint):
        parse(text)
