"""The update handler end to end, with stand-ins for Telegram and for Kronos (no network, no torch).

Run with: python -m pytest bot/test_core.py
"""
import io
import json

import numpy as np
import pandas as pd
import pytest

from bot import core, market, rich, store

OWNER, STRANGER = 111, 222
REAL_TG = core.tg  # the fixture below replaces core.tg; one test needs the real one


def csv_text(rows: int = 120, step: int = 3600, start: int = 1_700_000_000, price: float = 100.0, volume: float = 1000.0) -> str:
    rng = np.random.default_rng(1)
    close = price * np.exp(np.cumsum(rng.normal(0, 0.01, rows)))
    lines = ["time,open,high,low,close,Volume"]
    cell = lambda x: repr(float(x))  # every digit, so a test can compare what Kronos is given with the file
    lines += [f"{start + i * step},{cell(c * 0.999)},{cell(c * 1.01)},{cell(c * 0.99)},{cell(c)},{cell(volume * (1 + i / 1000))}"
              for i, c in enumerate(close)]
    return "\n".join(lines)


@pytest.fixture
def bot(tmp_path, monkeypatch):
    calls = []

    def fake_tg(ctx, method, files=None, timeout=60, **params):
        calls.append((method, params, files))
        return {"message_id": len(calls), "file_path": "docs/file.csv"}

    def fake_forecast(model, rows, ts, future_ts, n_paths, **sampling):
        b.given, b.sampling = rows, sampling
        rng = np.random.default_rng(0)
        last = rows[-1][3]
        paths = last * np.exp(np.cumsum(rng.normal(0, 0.01, (n_paths, len(future_ts))), axis=1))
        return {"paths": paths.tolist(), "seconds": 0.1, "device": "test", "history": len(rows)}

    monkeypatch.setattr(core, "tg", fake_tg)
    monkeypatch.setattr(core.time, "sleep", lambda s: None)
    ctx = core.Ctx(token="123456:SECRET-token", data_dir=tmp_path, base_url="https://bot.test", forecast=fake_forecast)

    class Bot:
        pass

    b = Bot()
    b.ctx, b.calls, b.dir, b.given = ctx, calls, tmp_path, None
    # What the owner reads: every message as plain text, whether it went out rich (as all should) or the old way
    body = lambda p: (p.get("rich_message") or {}).get("html") or ""
    said = lambda p: rich.plain(body(p)) if "rich_message" in p else p.get("text") or p.get("caption") or ""
    b.texts = lambda: [said(p) for m, p, f in calls if m in ("sendRichMessage", "sendMessage", "editMessageText", "sendPhoto")]
    b.photos = lambda: [{"caption": said(p), "html": body(p), "buttons": rich.labels(body(p))} for m, p, f in calls if f]
    b.html = lambda: [body(p) for m, p, f in calls if "rich_message" in p]
    b.plain_calls = lambda: [m for m, p, f in calls if m in ("sendMessage", "sendPhoto") or (m == "editMessageText" and "text" in p)]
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
    assert len(bot.calls) == 1 and "chưa đọc được" in bot.texts()[0]      # told to try again; nothing else happens
    assert (bot.dir / "state.json").read_text() == '{"owner_id": 11'


def failing(times: int = 10 ** 9, error: Exception | None = None):
    """A storage call that fails the first `times` times it is made."""
    left = [times]

    def call():
        if left[0] > 0:
            left[0] -= 1
            raise error or OSError("volume unavailable")
    return call


def test_storage_that_cannot_be_read_is_retried_then_reported(bot):
    claim(bot)
    bot.ctx.reload = failing(2)
    core.handle_update(bot.ctx, message("/help"))
    assert "Kronos Forecast" in bot.texts()[0]                             # third try worked
    bot.calls.clear()
    bot.ctx.reload = failing()
    with pytest.raises(OSError):
        core.handle_update(bot.ctx, message("/help"))
    assert len(bot.calls) == 1 and "chưa đọc được" in bot.texts()[0]


def test_an_owner_that_could_not_be_stored_is_not_half_remembered(bot):
    bot.ctx.commit = failing(1)
    with pytest.raises(OSError):
        core.handle_update(bot.ctx, message("/start"))
    assert "Chưa lưu được chủ bot" in bot.texts()[-1] and store.read_state(bot.dir) == {}
    core.handle_update(bot.ctx, message("/start", STRANGER))                # storage works again: whoever asks next gets it
    assert store.read_state(bot.dir) == {"owner_id": STRANGER}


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
    assert photo["buttons"] == ["📈 Biểu đồ tương tác"] and bot.plain_calls() == []   # a file has no timeframe buttons


def test_csv_whose_last_candle_is_still_forming_is_forecast_from_the_one_before(bot):
    claim(bot)
    now = int(pd.Timestamp.now("UTC").timestamp())
    forming = now - now % 3600                          # the hour in progress: a TradingView export includes it
    bot.csv = csv_text(rows=120, step=3600, start=forming - 119 * 3600)
    core.handle_update(bot.ctx, document())
    result = bot.ctx.sent[-1]
    assert result["last_t"] == forming - 3600 and result["future"][0] == forming
    assert len(bot.given) == 119
    bot.csv = csv_text(rows=64, step=3600, start=forming - 63 * 3600)     # without that candle the file is too short
    bot.calls.clear()
    core.handle_update(bot.ctx, document())
    assert bot.photos() == [] and "63 nến đã đóng" in bot.texts()[-1]


def test_csv_trading_hours_come_from_the_whole_file_not_only_the_candles_the_model_reads(bot):
    claim(bot)
    bot.csv = csv_text(rows=3000, step=60, start=1_700_000_040)   # Tuesday 22:14 to Thursday 00:13 UTC, one-minute candles
    core.handle_update(bot.ctx, document())
    result = bot.ctx.sent[-1]
    assert len(bot.given) == 512                                  # 512 candles cover 8.5 hours of the day...
    assert result["future"][0] - result["last_t"] == 60           # ...the file covers all of it: the next minute is next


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
    monkeypatch.setattr(core, "parse", lambda text, defaults=None: (_ for _ in ()).throw(RuntimeError("boom")))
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


# ---------------------------------------------------------------- prices Kronos cannot read as they are

def test_ordinary_prices_reach_kronos_untouched(bot):
    claim(bot)
    core.handle_update(bot.ctx, document())
    rows = [[float(v) for v in line.split(",")[1:]] for line in bot.csv.splitlines()[1:]]
    assert bot.given == rows
    assert core.unit_scale(np.array(rows)) == (1.0, 1.0)


@pytest.mark.parametrize("price, volume", [(1.234e-6, 5e9), (3e-9, 1000.0), (0.0004, 0.0)])
def test_tiny_prices_reach_kronos_in_bigger_units_and_come_back_in_their_own(bot, price, volume):
    claim(bot)
    bot.csv = csv_text(price=price, volume=volume)
    core.handle_update(bot.ctx, document())
    raw = np.array([[float(v) for v in line.split(",")[1:]] for line in bot.csv.splitlines()[1:]])
    given = np.array(bot.given)
    k = given[0, 3] / raw[0, 3]
    assert k > 1 and abs(np.log10(k) - round(np.log10(k))) < 1e-9        # a power of ten: the same market per 10^n coins
    assert np.allclose(given[:, :4], raw[:, :4] * k, rtol=1e-12) and 1e-2 <= given[:, 3].std() < 1e-1
    r = bot.ctx.sent[-1]
    assert r["last"] == raw[-1, 3]                                        # the result is in the market's own prices
    assert 0.8 * r["last"] < r["p50"][-1] < 1.25 * r["last"] and r["p10"][-1] < r["p50"][-1] < r["p90"][-1]
    shown = render_price(bot.photos()[0]["caption"], "Giá đóng cửa gần nhất")
    assert abs(shown / r["last"] - 1) < 1e-3                              # enough digits are shown to read the price


def render_price(caption: str, label: str) -> float:
    line = next(l for l in caption.splitlines() if l.startswith(label))
    return float(line.split(":", 1)[1].replace(",", ""))


def test_unit_scale_handles_small_volumes_and_leaves_zero_volume_alone():
    rng = np.random.default_rng(3)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    rows = lambda vol: np.column_stack([close, close * 1.01, close * 0.99, close, vol])
    assert core.unit_scale(rows(np.zeros(300))) == (1.0, 1.0)             # forex and indices: no volume at all
    v = rng.random(300) * 1e-6                                            # volume counted in very large units
    kp, kv = core.unit_scale(rows(v))
    assert kp == 1.0 and 1e-2 <= (v * kv).std() < 1e-1 and 1e-2 <= (v * kv * close).std()
    flat = np.column_stack([np.full(300, 2.0)] * 4 + [np.ones(300)])
    assert core.unit_scale(flat) == (1.0, 1.0)                            # nothing moves: nothing to rescale by


def test_prices_that_cannot_be_forecast_are_refused(bot):
    claim(bot)
    lines = csv_text().splitlines()
    bot.csv = "\n".join([lines[0]] + [",".join([l.split(",")[0], "5", "5", "5", "5", "10"]) for l in lines[1:]])
    core.handle_update(bot.ctx, document())
    assert bot.photos() == [] and "không đổi" in bot.texts()[-1]
    bot.calls.clear()
    cells = lines[40].split(",")
    bot.csv = "\n".join(lines[:40] + [",".join([cells[0], "0", cells[2], "0", cells[4], cells[5]])] + lines[41:])
    core.handle_update(bot.ctx, document())
    assert bot.photos() == [] and "bằng 0 hoặc âm" in bot.texts()[-1]


def test_paths_below_zero_are_counted_as_zero_not_dropped(bot):
    claim(bot)

    def forecast(share):
        def run(model, rows, ts, future_ts, n_paths, **sampling):
            last = rows[-1][3]
            paths = np.full((n_paths, len(future_ts)), last * 1.01)
            paths[: int(n_paths * share), -1] = -last                     # the model's linear scale went below zero
            return {"paths": paths.tolist(), "seconds": 0.1, "device": "test"}
        return run

    bot.ctx.forecast = forecast(0.2)
    core.handle_update(bot.ctx, document())
    r = bot.ctx.sent[-1]
    assert r["floored_pct"] == 20.0 and r["p10"][-1] == 0.0 and r["up_pct"] == 80.0 and r["paths_n"] == 500
    assert "20% paths bị model cho giá ≤ 0" in bot.photos()[0]["caption"]
    bot.calls.clear()
    bot.ctx.forecast = forecast(0.6)
    core.handle_update(bot.ctx, document())
    assert bot.photos() == [] and "giá âm" in bot.texts()[-1]


def test_a_forecast_far_beyond_what_the_market_does_is_delivered_with_a_warning_instead_of_a_lean(bot):
    claim(bot)
    bot.ctx.forecast = lambda model, rows, ts, future_ts, n, **sampling: {"paths": [[rows[-1][3] * 0.45] * len(future_ts)] * n, "seconds": 0.1, "device": "test"}
    core.handle_update(bot.ctx, document())                               # -55% in six hourly candles of a 1%-a-candle market
    r, cap = bot.ctx.sent[-1], bot.photos()[0]["caption"]
    assert r["odd"] and r["leans"] == 0 and "⚠️ Dự báo bất thường" in cap and "Nghiêng" not in cap and "-55.00%" in cap
    stored = store.read_json(store.result_path(bot.dir, r["id"], "json"))
    assert stored["odd"] is True and stored["usual_pct"] == pytest.approx(r["usual_pct"])


def test_a_broken_sampler_result_is_an_error_not_a_chart(bot):
    claim(bot)
    bot.ctx.forecast = lambda model, rows, ts, future_ts, n, **sampling: {"paths": [[float("nan")] * len(future_ts)] * n}
    core.handle_update(bot.ctx, document())
    assert bot.photos() == [] and "❌" in bot.texts()[-1]


# ---------------------------------------------------------------- things going wrong around a forecast

def test_a_forecast_that_cannot_be_stored_is_still_delivered(bot):
    claim(bot)
    bot.ctx.commit = failing()
    core.handle_update(bot.ctx, document())
    photo = bot.photos()[0]
    assert "Median" in photo["caption"] and "không có link" in photo["caption"] and "/c/" not in photo["caption"]
    assert photo["buttons"] == []                                         # buttons would point at a result that is not there


def test_an_interrupted_worker_says_so_instead_of_leaving_the_status_message(bot):
    claim(bot)

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    bot.ctx.forecast = interrupted
    with pytest.raises(KeyboardInterrupt):
        core.handle_update(bot.ctx, document())
    method, params, _ = bot.calls[-1]
    assert method == "editMessageText" and "ngắt giữa chừng" in params["rich_message"]["html"]


def test_unexpected_errors_are_kept_for_diag_without_the_token(bot, monkeypatch):
    claim(bot)

    def broken(*a, **k):
        raise RuntimeError(f"POST https://api.telegram.org/bot{bot.ctx.token}/sendPhoto failed")

    bot.ctx.forecast = broken
    core.handle_update(bot.ctx, document())
    assert "❌" in bot.texts()[-1] and bot.ctx.token not in "".join(bot.texts())
    kept = store.read_errors(bot.dir)
    assert len(kept) == 1 and "RuntimeError" in kept[0]["error"] and bot.ctx.token not in json.dumps(kept)
    monkeypatch.setattr(core, "diag_lines", lambda ctx: ["máy chủ: thử"])
    bot.calls.clear()
    core.handle_update(bot.ctx, message("/diag"))
    report = bot.texts()[-1]
    assert "RuntimeError" in report and f"ID Telegram {OWNER}" in report and "người đầu tiên gõ /start" in report
    for _ in range(40):
        store.add_error(bot.dir, "x", "y")
    assert len(store.read_errors(bot.dir)) == 30                           # the list does not grow without end


def test_a_failed_telegram_request_does_not_print_the_token(bot, monkeypatch, capsys):
    def post(url, **kw):
        raise ConnectionError(f"Max retries exceeded with url: {url}")

    monkeypatch.setattr(core.requests, "post", post)
    assert REAL_TG(bot.ctx, "sendMessage", chat_id=1, text="x") == {}
    out = capsys.readouterr().out
    assert "sendMessage failed" in out and bot.ctx.token not in out and "<token>" in out


def test_a_coin_found_under_another_reading_keeps_that_reading_for_its_buttons(bot, monkeypatch):
    claim(bot)
    asked = []

    def load_crypto(base, quote, perp, preferred, tf, n, alts=None):
        asked.append((base, quote, perp, alts))
        df = market.load_csv(io.StringIO(csv_text(rows=200)), 512)
        found = (alts or [[base, quote, perp]])[-1]
        return market.Market(df, "OKX", "UTC", True, f"{found[0]}/{found[1]} spot", reading=len(alts or []))

    monkeypatch.setattr(market, "load_crypto", load_crypto)
    core.handle_update(bot.ctx, message("ethbtc h1"))
    assert asked[0] == ("ETHBTC", "USDT", True, [["ETHBTC", "USDT", False], ["ETH", "BTC", False]])
    r = bot.ctx.sent[-1]
    assert (r["req"]["base"], r["req"]["quote"], r["req"]["perp"], r["req"]["alts"]) == ("ETH", "BTC", False, None)
    core.handle_update(bot.ctx, button(f"p:{r['id']}:200"))
    assert asked[1] == ("ETH", "BTC", False, None) and bot.ctx.sent[-1]["paths_n"] == 200


# ---------------------------------------------------------------- regression checks added by the flow review

def test_an_error_outside_a_forecast_is_shown_and_kept_without_the_token(bot, monkeypatch):
    claim(bot)
    monkeypatch.setattr(core, "parse", lambda text, defaults=None: (_ for _ in ()).throw(RuntimeError(f"GET /bot{bot.ctx.token}/x failed")))
    core.handle_update(bot.ctx, message("btc h4"))
    kept = store.read_errors(bot.dir)
    assert "ngoài dự kiến" in bot.texts()[-1] and bot.ctx.token not in "".join(bot.texts())
    assert len(kept) == 1 and "<token>" in kept[0]["error"] and bot.ctx.token not in json.dumps(kept)


def test_the_owner_is_answered_before_the_error_is_committed(bot):
    claim(bot)
    bot.ctx.forecast = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    bot.ctx.commit = lambda: bot.calls.append(("COMMIT", {}, None))
    core.handle_update(bot.ctx, document())
    assert bot.calls[-1][0] == "COMMIT" and "❌" in bot.calls[-2][1]["rich_message"]["html"]
    bot.ctx.forecast = lambda model, rows, ts, fut, n, **sampling: {"paths": [[rows[-1][3] * (1 + i / 1000)] * len(fut) for i in range(n)]}
    bot.ctx.commit = failing()
    bot.calls.clear()
    core.handle_update(bot.ctx, document())
    assert bot.photos() and "lưu kết quả" in store.read_errors(bot.dir)[-1]["what"]


def test_a_rollback_that_fails_too_still_answers_and_raises_the_first_error(bot, monkeypatch):
    store.write_json(bot.dir / "state.json", {})
    monkeypatch.setattr(store, "write_bytes", lambda path, data: (_ for _ in ()).throw(OSError(5, "write")))
    monkeypatch.setattr(core.Path, "unlink", lambda self, missing_ok=False: (_ for _ in ()).throw(OSError(30, "unlink")))
    with pytest.raises(OSError, match="write"):
        core.handle_update(bot.ctx, message("/start"))
    assert "Chưa lưu được chủ bot" in bot.texts()[-1]


def test_a_sampler_result_with_the_wrong_number_of_candles_is_an_error(bot):
    claim(bot)
    bot.ctx.forecast = lambda model, rows, ts, fut, n, **sampling: {"paths": [[rows[-1][3]] * (len(fut) + 1)] * n}
    core.handle_update(bot.ctx, document())
    assert bot.photos() == [] and "kết quả không hợp lệ" in bot.texts()[-1]


def test_tiny_volumes_reach_kronos_in_bigger_units(bot):
    claim(bot)
    bot.csv = csv_text(volume=1e-7)
    core.handle_update(bot.ctx, document())
    raw = np.array([[float(v) for v in line.split(",")[1:]] for line in bot.csv.splitlines()[1:]])
    kp, kv = core.unit_scale(raw)
    assert kv > 1 and np.allclose(np.array(bot.given)[:, 4], raw[:, 4] * kv, rtol=1e-12)


def test_the_real_tg_clips_long_text(bot, monkeypatch):
    sent = {}

    class R:
        def json(self): return {"ok": True, "result": {}}

    monkeypatch.setattr(core.requests, "post", lambda url, data=None, **kw: sent.update(data) or R())
    REAL_TG(bot.ctx, "sendMessage", chat_id=1, text="x" * 9000)
    assert len(sent["text"]) <= 4096


def test_a_photo_that_cannot_be_sent_is_replaced_by_a_message(bot, monkeypatch):
    claim(bot)
    fake = core.tg

    def no_photos(ctx, method, **kw):  # neither the rich message with the chart nor a plain photo gets through
        out = fake(ctx, method, **kw)
        return {} if kw.get("files") else out

    monkeypatch.setattr(core, "tg", no_photos)
    core.handle_update(bot.ctx, document())
    assert "không gửi được ảnh" in bot.texts()[-1] and "/c/" in bot.texts()[-1]


def test_web_endpoint_follows_an_owner_reset(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    testclient = pytest.importorskip("fastapi.testclient")
    monkeypatch.setenv("TELEGRAM_TOKEN", "123456:SECRET")
    monkeypatch.delenv("OWNER_ID", raising=False)
    import bot.modal_app as M
    from bot.util import webhook_secret

    class Aio:
        def __init__(self, f): self.f = f
        async def aio(self, *a, **k): return self.f(*a, **k)

    spawned, clock = [], [1000.0]
    monkeypatch.setattr(M, "DATA", tmp_path)
    monkeypatch.setattr(M, "vol", type("V", (), {"reload": lambda self: None})())
    monkeypatch.setattr(M, "seen", type("S", (), {"put": Aio(lambda k, v, skip_if_exists=False: True), "pop": Aio(lambda k: None)}))
    monkeypatch.setattr(M, "process", type("P", (), {"spawn": Aio(lambda u, b, received: spawned.append(u))}))
    monkeypatch.setattr(M.time, "monotonic", lambda: clock[0])
    client = testclient.TestClient(M.web_app())
    n = [0]

    def send(text, who):
        n[0] += 1
        before = len(spawned)
        r = client.post("/tg", headers={"x-telegram-bot-api-secret-token": webhook_secret("123456:SECRET")},
                        json={"update_id": n[0], "message": {"chat": {"id": who, "type": "private"}, "from": {"id": who}, "text": text}})
        return len(spawned) > before, rich.plain((r.json().get("rich_message") or {}).get("html", ""))

    store.write_json(tmp_path / "state.json", {"owner_id": OWNER})
    assert send("btc", OWNER)[0] and not send("btc", STRANGER)[0]
    store.write_json(tmp_path / "state.json", {})                          # reset_owner
    clock[0] += 31
    assert send("btc", OWNER) == (False, "Gõ /start để bắt đầu.")           # the former owner starts no worker any more
    assert send("/start", STRANGER)[0]
    store.write_json(tmp_path / "state.json", {"owner_id": STRANGER})      # what the worker does with that /start
    assert send("btc", STRANGER)[0] and not send("btc", OWNER)[0]
    pressed = client.post("/tg", headers={"x-telegram-bot-api-secret-token": webhook_secret("123456:SECRET")}, json={
        "update_id": 99, "callback_query": {"id": "q9", "data": "re:abc", "from": {"id": OWNER}, "message": {"chat": {"id": OWNER, "type": "private"}}}}).json()
    assert pressed["method"] == "answerCallbackQuery" and "bot riêng" in pressed["text"]   # a forwarded result's button, pressed by someone else
