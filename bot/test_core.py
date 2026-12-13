"""The update handler end to end, with stand-ins for Telegram and for Kronos (no network, no torch).

Run with: python -m pytest bot/test_core.py
"""
import io
import json

import numpy as np
import pandas as pd
import pytest

from bot import core, market, store

OWNER, STRANGER = 111, 222


def csv_text(rows: int = 120, step: int = 3600, start: int = 1_700_000_000) -> str:
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, rows)))
    lines = ["time,open,high,low,close,Volume"]
    lines += [f"{start + i * step},{c * 0.999},{c * 1.01},{c * 0.99},{c},{1000 + i}" for i, c in enumerate(close)]
    return "\n".join(lines)


@pytest.fixture
def bot(tmp_path, monkeypatch):
    calls = []

    def fake_tg(ctx, method, files=None, **params):
        calls.append((method, params, files))
        return {"message_id": len(calls), "file_path": "docs/file.csv"}

    def fake_forecast(model, rows, ts, future_ts, n_paths):
        rng = np.random.default_rng(0)
        last = rows[-1][3]
        paths = last * np.exp(np.cumsum(rng.normal(0, 0.01, (n_paths, len(future_ts))), axis=1))
        return {"paths": paths.tolist(), "seconds": 0.1, "device": "test", "history": len(rows)}

    monkeypatch.setattr(core, "tg", fake_tg)
    ctx = core.Ctx(token="T", data_dir=tmp_path, base_url="https://bot.test", forecast=fake_forecast)

    class Bot:
        pass

    b = Bot()
    b.ctx, b.calls, b.dir = ctx, calls, tmp_path
    b.texts = lambda: [p.get("text") or p.get("caption") or "" for m, p, f in calls if m in ("sendMessage", "editMessageText", "sendPhoto")]
    b.photos = lambda: [p for m, p, f in calls if m == "sendPhoto"]
    b.csv = csv_text()

    class Download:
        def __init__(self, text): self.content = text.encode()
        def raise_for_status(self): pass

    monkeypatch.setattr(core.requests, "get", lambda url, **k: Download(b.csv))
    return b


def message(text=None, uid=OWNER, chat_type="private", **extra):
    m = {"chat": {"id": uid, "type": chat_type}, "from": {"id": uid}, **extra}
    if text is not None:
        m["text"] = text
    return {"message": m}


def button(data, uid=OWNER):
    return {"callback_query": {"id": "q", "data": data, "from": {"id": uid}, "message": {"chat": {"id": uid, "type": "private"}}}}


def document(caption=None, name="data.csv", size=1000, uid=OWNER):
    return message(uid=uid, caption=caption, document={"file_id": "f", "file_name": name, "file_size": size})


def claim(bot):
    core.handle_update(bot.ctx, message("/start"))
    bot.calls.clear()


def test_first_start_claims_the_bot_and_others_are_refused(bot):
    core.handle_update(bot.ctx, message("btc h4", STRANGER))
    assert bot.texts() == ["Gõ /start để bắt đầu."]
    core.handle_update(bot.ctx, message("/start"))
    assert store.read_state(bot.dir) == {"owner_id": OWNER}
    bot.calls.clear()
    core.handle_update(bot.ctx, message("/start", STRANGER))
    assert "bot riêng" in bot.texts()[0] and str(STRANGER) in bot.texts()[0]
    bot.calls.clear()
    for update in (message("btc h4", STRANGER), button("re:abc", STRANGER), document(uid=STRANGER)):
        core.handle_update(bot.ctx, update)
    assert bot.calls == []                      # no reply, no forecast
    assert store.read_state(bot.dir) == {"owner_id": OWNER}


def test_damaged_state_never_hands_the_bot_over(bot):
    claim(bot)
    (bot.dir / "state.json").write_text('{"owner_id": 11')
    with pytest.raises(ValueError):
        core.handle_update(bot.ctx, message("/start", STRANGER))
    assert bot.calls == []


def test_forced_owner_wins_over_stored_state(bot):
    claim(bot)
    bot.ctx.owner = 333
    core.handle_update(bot.ctx, message("/start", OWNER))
    assert "bot riêng" in bot.texts()[0]
    bot.calls.clear()
    core.handle_update(bot.ctx, message("/help", 333))
    assert "Kronos Forecast" in bot.texts()[0]


def test_groups_and_channels_are_ignored(bot):
    claim(bot)
    core.handle_update(bot.ctx, message("btc h4", chat_type="group"))
    core.handle_update(bot.ctx, {"channel_post": {"chat": {"id": -1, "type": "channel"}, "text": "btc"}})
    core.handle_update(bot.ctx, {})
    assert bot.calls == []


def test_csv_forecast_detects_the_timeframe_from_the_file(bot):
    claim(bot)
    bot.csv = csv_text(step=3600)                       # hourly rows, no caption
    core.handle_update(bot.ctx, document())
    photo = bot.photos()[0]
    assert "· H1" in photo["caption"] and "6 nến H1" in photo["caption"]
    result = bot.ctx.sent[-1]
    assert result["interval"] == "1h" and result["future"][0] - result["last_t"] == 3600
    saved = store.read_json(store.result_path(bot.dir, result["id"], "json"))
    assert saved["req"]["interval"] == "1h" and store.result_path(bot.dir, result["id"], "png").stat().st_size > 10_000
    assert [b["text"] for row in photo["reply_markup"]["inline_keyboard"] for b in row] == ["📈 Biểu đồ tương tác"]


def test_csv_caption_that_contradicts_the_file_is_refused(bot):
    claim(bot)
    bot.csv = csv_text(step=86400)
    core.handle_update(bot.ctx, document(caption="H4 300"))
    assert bot.photos() == [] and "D1" in bot.texts()[-1] and "H4" in bot.texts()[-1]
    bot.calls.clear()
    core.handle_update(bot.ctx, document(caption="D1 300 mini"))
    assert "300 paths" in bot.texts()[0] and "· D1" in bot.photos()[0]["caption"]


@pytest.mark.parametrize("text, expect", [
    ("not,a,price,table\n1,2,3,4", "cột thời gian"),
    (csv_text(rows=20), "ít nhất 64"),
    (csv_text(step=7 * 3600), "không nhận ra khung nến"),
])
def test_unusable_csv_gets_an_explanation(bot, text, expect):
    claim(bot)
    bot.csv = text
    core.handle_update(bot.ctx, document())
    assert bot.photos() == [] and expect in bot.texts()[-1]


def test_non_csv_files_and_other_message_kinds_get_a_reply(bot):
    claim(bot)
    core.handle_update(bot.ctx, document(name="chart.xlsx"))
    core.handle_update(bot.ctx, document(size=9_000_000))
    core.handle_update(bot.ctx, message(sticker={"file_id": "s"}))
    core.handle_update(bot.ctx, message("/unknown"))
    assert len(bot.texts()) == 4 and bot.photos() == []


def test_buttons_rerun_with_changes_and_reject_forged_data(bot):
    claim(bot)
    core.handle_update(bot.ctx, document())
    rid = bot.ctx.sent[-1]["id"]
    # CSV results can't be re-fetched, so use a stored request that can be validated without running: forged data first
    for data in (f"tf:{rid}:9x", f"p:{rid}:abc", f"p:{rid}:999999", f"st:{rid}:0", f"zz:{rid}", "re:../../state", "re:missing", ""):
        bot.calls.clear()
        core.handle_update(bot.ctx, button(data))
        assert bot.photos() == [] and len(bot.texts()) == 1, data


def test_long_error_replies_are_clipped_for_telegram(bot):
    claim(bot)
    core.handle_update(bot.ctx, message("btc " + "x" * 5000 + " " + "y" * 5000))
    assert bot.photos() == [] and all(len(t) <= 4096 for t in bot.texts())


def test_unexpected_errors_are_reported_to_the_owner(bot, monkeypatch):
    claim(bot)
    monkeypatch.setattr(core, "parse", lambda text: (_ for _ in ()).throw(RuntimeError("boom")))
    core.handle_update(bot.ctx, message("btc h4"))
    assert "RuntimeError" in bot.texts()[-1]


def test_keyboard_rows_stay_short():
    req = core.Req(base="BTC", interval="4h", steps=6, paths=500)
    rows = core.keyboard("abc", req, "https://x/c/abc")["inline_keyboard"]
    assert all(len(row) <= 4 for row in rows)
    assert all(len(b.get("callback_data", "")) <= 64 for row in rows for b in row)


def test_interval_detection_survives_nights_and_weekends():
    days = pd.bdate_range("2026-01-01", periods=120)
    assert core.infer_interval(pd.Series(days)) == "1d"
    intraday = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days[:30] for h in (9, 10, 11, 13, 14)])
    assert core.infer_interval(pd.Series(intraday)) == "1h"
    assert core.infer_interval(pd.Series(pd.date_range("2026-01-01", periods=80, freq="7h"))) is None


def test_market_csv_loader_cleans_up(tmp_path):
    text = "Date;Open;High;Low;Close\n2026-01-02;2;3;1;2\n2026-01-01;1;2;0.5;1\n2026-01-02;2;3;1;2.5\nbad;1;1;1;1\n2026-01-03;;;;\n"
    df = market.load_csv(io.StringIO(text), 512)
    assert list(df["close"]) == [1.0, 2.5] and df["timestamps"].is_monotonic_increasing and (df["volume"] == 0).all()


def ts_series(index):
    return pd.Series(pd.DatetimeIndex(index))


def test_future_candles_follow_trading_hours():
    hour, day = 3600, 86400
    # 24/7 series, only five days long (a short CSV): the next candle is simply the next hour
    crypto = ts_series(pd.date_range("2026-01-06 22:13", periods=120, freq="1h"))
    f = market.future_index(crypto, hour, False, steps=6)
    assert list(f) == list(pd.date_range(crypto.iloc[-1] + pd.Timedelta(hours=1), periods=6, freq="1h"))
    # One-minute stock data covers barely two sessions (Thursday, Friday): Monday morning must come next
    minutes = [pd.Timestamp(d) + pd.Timedelta(minutes=m) for d in ("2026-01-08 09:30", "2026-01-09 09:30") for m in range(390)]
    f = market.future_index(ts_series(minutes), 60, False, steps=3)
    assert list(f) == [pd.Timestamp("2026-01-12 09:30"), pd.Timestamp("2026-01-12 09:31"), pd.Timestamp("2026-01-12 09:32")]
    # Three weeks of 15-minute candles with a lunch break: the break and the weekend are skipped
    sessions = [pd.Timestamp(d) + pd.Timedelta(minutes=m) for d in pd.bdate_range("2026-01-05", periods=15)
                for m in list(range(555, 690, 15)) + list(range(780, 885, 15))]           # 09:15-11:15, 13:00-14:30
    s = ts_series(sessions)
    f = market.future_index(s.iloc[:-7], 900, False, steps=4)                               # history ends Friday 11:15
    assert list(f) == [pd.Timestamp("2026-01-23 13:00"), pd.Timestamp("2026-01-23 13:15"),
                       pd.Timestamp("2026-01-23 13:30"), pd.Timestamp("2026-01-23 13:45")]
    f = market.future_index(s, 900, False, hz=day)                                          # one trading day = 16 candles
    assert len(f) == 16 and f[0] == pd.Timestamp("2026-01-26 09:15") and f[-1] == pd.Timestamp("2026-01-26 14:30")
    # Daily candles skip the weekend; a week is five sessions
    daily = ts_series(pd.bdate_range("2025-10-01", periods=80))
    f = market.future_index(daily, day, False, hz=7 * day)
    assert len(f) == 5 and all(t.weekday() < 5 for t in f)
    # A 24/7 market fetched from an exchange never skips anything
    assert len(market.future_index(crypto, hour, True, hz=day)) == 24


def test_default_paths_shrink_to_fit_a_long_horizon_but_explicit_ones_are_refused(bot):
    claim(bot)
    bot.csv = csv_text(rows=400)
    core.handle_update(bot.ctx, document(caption="150 nến"))            # 500 x 150 would exceed the work limit
    assert bot.ctx.sent[-1]["paths_n"] == 200 and bot.ctx.sent[-1]["steps"] == 150
    bot.calls.clear()
    core.handle_update(bot.ctx, document(caption="150 nến 500"))
    assert bot.photos() == [] and "quá nặng" in bot.texts()[-1]
