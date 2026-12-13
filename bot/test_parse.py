"""Run with: python -m pytest bot/test_parse.py"""
import pytest

from bot.parse import ParseError, parse


@pytest.mark.parametrize("text, expect", [
    ("#LTC:Binance H4 500", dict(base="LTC", quote="USDT", perp=True, exchange="binance", interval="4h", steps=6, paths=500)),
    ("LTC binanace 4h 500 next 1d", dict(base="LTC", exchange="binance", interval="4h", horizon="1d", steps=None, paths=500)),
    ("BINANCE:LTCUSDT.P 4h", dict(base="LTC", quote="USDT", perp=True, exchange="binance", paths=500)),
    ("eth/btc okx d1 spot", dict(base="ETH", quote="BTC", perp=False, exchange="okx", interval="1d")),
    ("sol bybit m15 300 tới 3 giờ", dict(base="SOL", exchange="bybit", interval="15m", horizon="3h", paths=300)),
    ("BTC H4 30 nến base", dict(base="BTC", steps=30, model="base")),
    ("#LTC:Binance H4 1d", dict(interval="4h", horizon="1d")),
    ("COINBASE:BTCUSD d", dict(base="BTC", quote="USD", perp=False, exchange="coinbase", interval="1d")),
    ("HOSE:HPG D1 200", dict(kind="yahoo", symbol="HOSE:HPG", interval="1d", paths=200)),
    ("GC=F d1", dict(kind="yahoo", symbol="GC=F")),
    ("OANDA:XAUUSD D1 trong 2 tuần", dict(kind="yahoo", symbol="OANDA:XAUUSD", horizon="2w")),
    ("btc", dict(base="BTC", quote="USDT", perp=True, exchange=None, interval="4h", steps=6, paths=500, model="small")),
])
def test_parse(text, expect):
    got = parse(text).to_dict()
    assert {k: got[k] for k in expect} == expect


def test_timeframe_and_paths_named_or_defaulted():
    assert parse("btc").interval_given is False and parse("btc h4").interval_given is True
    assert parse("btc h4").paths_given is False and parse("btc h4 500").paths_given is True


def test_decomposed_vietnamese_is_understood():
    import unicodedata
    for text in ("btc h4 tới 3 ngày", "eth h4 30 nến base", "sol bybit m15 300 tới 3 giờ"):
        assert parse(unicodedata.normalize("NFD", text)).to_dict() == parse(text).to_dict()


def test_errors_echo_only_a_short_piece_of_the_message():
    with pytest.raises(ParseError) as e:
        parse("btc " + "x" * 5000 + " " + "y" * 5000)
    assert len(str(e.value)) < 300


@pytest.mark.parametrize("text", ["", "h4 500", "btc foo bar", "XYZ:ABC h4", "ltc h7", "btc h4 5000", "btc 500 nến"])
def test_rejects(text):
    with pytest.raises(ParseError):
        parse(text)
