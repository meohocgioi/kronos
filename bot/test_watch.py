"""/watch: the list of watches, when each is due, and what a scheduled run does (no network, no torch).

Run with: python -m pytest bot/test_watch.py
"""
import io
import time

import pandas as pd
import pytest

from bot import core, market, rich, store, usage
from bot import watch as W
from bot.test_core import OWNER, bot, button, claim, csv_text, message  # noqa: F401  (bot is a fixture)
from bot.test_rich import check

H = 3600


def crypto(monkeypatch, last_open: list, iv: int = H):
    """Stand in for the exchange: 200 candles of `iv` seconds, the newest one opening at last_open[0] (UTC epoch)."""
    def load_crypto(base, quote, perp, preferred, tf, n, alts=None):
        if base == "NOPE":
            raise market.DataError("Không tìm thấy NOPE/USDT trên sàn nào.")
        step = market.seconds(tf)
        df = market.load_csv(io.StringIO(csv_text(rows=200, step=step, start=int(last_open[0]) - 199 * step)), 512)
        return market.Market(df, "Binance", "UTC", True, f"{base}/{quote} {'perp' if perp else 'spot'}")

    monkeypatch.setattr(market, "load_crypto", load_crypto)


def closed_hour(now: float | None = None) -> int:
    """Opening time of the last finished one-hour candle."""
    return int((now or time.time()) // H) * H - H


def records(bot):
    return W.read_all(bot.dir)


# ---------------------------------------------------------------- the pieces

def test_a_watch_is_one_market_and_timeframe_whatever_else_is_asked():
    a = core.Req(base="BTC", interval="4h", paths=500, steps=6).to_dict()
    b = core.Req(base="BTC", interval="4h", paths=200, steps=30, model="base").to_dict()
    assert W.watch_id(a) == W.watch_id(b) and W.watch_id(a).isalnum()
    others = [core.Req(base="BTC", interval="1h"), core.Req(base="BTC", interval="4h", perp=False), core.Req(base="ETH", interval="4h"),
              core.Req(base="BTC", interval="4h", exchange="okx"), core.Req(kind="yahoo", symbol="HOSE:HPG", interval="4h")]
    assert len({W.watch_id(r.to_dict()) for r in others} | {W.watch_id(a)}) == 6


def test_due_retry_and_candle_arithmetic():
    recs = [{"id": "a", "next": 100.0}, {"id": "b", "next": 103.0}, {"id": "c", "next": 200.0}, {"id": "d", "next": 0.0, "paused": "x"}]
    assert [r["id"] for r in W.due(recs, 100.0)] == ["a", "b"]          # a few seconds early still counts
    assert [W.retry_after(n) for n in (1, 2, 3, 4, 5, 6, 40)] == [300, 600, 1200, 2400, 4800, 7200, 7200]
    monday = 1765756800                                                  # Monday 2025-12-15 00:00 UTC
    assert time.gmtime(monday).tm_wday == 0
    assert W.crypto_close(604800, monday + 3 * 86400) == monday + 604800  # weeks close on Monday, not on a Thursday
    assert W.crypto_close(14400, monday + 5 * H) == monday + 8 * H
    assert W.per_month(14400, True) == 180 and W.per_month(900, True) == 2880
    days = [monday + d * 86400 for d in range(60) if time.gmtime(monday + d * 86400).tm_wday < 5]
    assert 20 <= W.per_month(86400, False, days) <= 23                    # trading days, not calendar days


def test_bad_ids_never_reach_the_disk(tmp_path):
    for wid in ("../state", "a/b", "", "x" * 30, None):
        with pytest.raises(ValueError):
            W.path(tmp_path, wid)
    assert W.read(tmp_path, "../state") is None and W.remove(tmp_path, "../state") is False


def naive(s):
    return pd.Series(pd.to_datetime(s))


def stock_hours(days: int = 15) -> pd.Series:
    """Hourly candles of a market open 09:00-15:00 local, Monday to Friday, ending on Friday 2025-12-12 at 14:00."""
    out = [d + pd.Timedelta(hours=h) for d in pd.date_range("2025-11-24", "2025-12-12", freq="B") for h in (9, 10, 11, 13, 14)]
    return naive(out)


def test_next_close_around_the_clock_and_with_trading_hours():
    epoch = lambda s: pd.Timestamp(s).timestamp()
    ts = naive(pd.date_range("2025-12-01", periods=100, freq="4h"))
    mk = market.Market(pd.DataFrame({"timestamps": ts}), "Binance", "UTC", True)
    assert market.next_close(mk, 14400) == epoch(ts.iloc[-1]) + 2 * 14400

    hours = stock_hours()
    plus7 = lambda s: epoch(s) - 7 * H                                    # the exchange's clock is seven hours ahead of UTC
    mk = market.Market(pd.DataFrame({"timestamps": hours}), "Yahoo", "UTC+07:00", False, seen=hours,
                       session_end=pd.Timestamp("2025-12-12 14:45"))
    # after Friday's last hour comes Monday 09:00, done at 10:00 local
    assert market.next_close(mk, H) == plus7("2025-12-15 10:00")
    # the 14:00 hour is over at the 14:45 close, not at 15:00
    mk.df = pd.DataFrame({"timestamps": hours.iloc[:-1]})
    mk.seen = hours.iloc[:-1]
    assert market.next_close(mk, H) == plus7("2025-12-12 14:45")

    daily = naive(pd.date_range("2025-10-01", "2025-12-12", freq="B"))
    mk = market.Market(pd.DataFrame({"timestamps": daily}), "Yahoo", "UTC+07:00", False, seen=daily, session_end=pd.Timestamp("2025-12-12 14:45"))
    assert market.next_close(mk, 86400) == plus7("2025-12-15 14:45")       # Monday's candle is done at Monday's close
    mk.session_end = None
    assert market.next_close(mk, 86400) == plus7("2025-12-16 00:00")       # unknown close: late rather than early

    weekly = naive(pd.date_range("2025-06-02", "2025-12-08", freq="7D"))    # Mondays
    mk = market.Market(pd.DataFrame({"timestamps": weekly}), "Yahoo", "UTC+07:00", False, seen=weekly, session_end=pd.Timestamp("2025-12-12 14:45"))
    assert market.next_close(mk, 604800) == plus7("2025-12-19 14:45")      # next week's candle is done at its Friday close
    assert market.utc_offset("UTC-05:00") == -5 * H and market.utc_offset("UTC") == 0 and market.utc_offset("?") == 0


# ---------------------------------------------------------------- setting a watch up

def test_watch_forecasts_now_then_waits_for_the_candle_that_is_forming(bot, monkeypatch):
    claim(bot)
    last = [closed_hour()]
    crypto(monkeypatch, last)
    core.handle_update(bot.ctx, message("/watch btc h1 200"))
    [photo] = bot.photos()
    assert "BTC/USDT perp" in photo["caption"] and "🔕 Dừng theo dõi" in photo["buttons"] and "🔔 Theo dõi" not in photo["buttons"]
    [rec] = records(bot)
    assert rec["chat_id"] == OWNER and rec["base_url"] == "https://bot.test" and rec["req"]["paths"] == 200
    assert rec["last"] == last[0] and rec["next"] == last[0] + 2 * H > time.time()   # when the hour now forming is over
    assert rec["runs"] == 0 and rec["per_month"] == 720
    said = bot.texts()[-1]
    assert "Đã bật theo dõi BTC/USDT perp · H1" in said and core.clock(rec["next"]) in said and "giờ VN" in said
    check(bot.html()[-1])


def test_asking_again_updates_the_watch_instead_of_adding_one(bot, monkeypatch):
    claim(bot)
    crypto(monkeypatch, [closed_hour()])
    core.handle_update(bot.ctx, message("/watch btc h1 200"))
    rec = records(bot)[0]
    W.write(bot.dir, {**rec, "runs": 7, "usd": 0.014, "paused": "lỗi cũ", "fails": 12})
    core.handle_update(bot.ctx, message("/watch btc h1 300 base"))
    [again] = records(bot)
    assert (again["req"]["paths"], again["req"]["model"], again["runs"], again["usd"]) == (300, "base", 7, 0.014)
    assert again["paused"] is None and again["fails"] == 0 and "Đã cập nhật theo dõi" in bot.texts()[-1]   # and it runs again


@pytest.mark.parametrize("text, said", [("/watch btc m5", "nhỏ nhất theo dõi được là M15"), ("/watch", "Chưa theo dõi mã nào"),
                                        ("/watch btc h9", "⚠️"), ("/unwatch", "Chưa theo dõi mã nào")])
def test_what_cannot_be_watched_says_why_and_stores_nothing(bot, monkeypatch, text, said):
    claim(bot)
    crypto(monkeypatch, [closed_hour()])
    core.handle_update(bot.ctx, message(text))
    assert said in "\n".join(bot.texts()) and records(bot) == [] and bot.photos() == []


def test_a_symbol_that_gives_no_forecast_is_not_watched(bot, monkeypatch):
    claim(bot)
    crypto(monkeypatch, [closed_hour()])
    core.handle_update(bot.ctx, message("/watch nope h1"))
    assert records(bot) == [] and "Chưa bật theo dõi" in bot.texts()[-1] and "Không tìm thấy NOPE" in "\n".join(bot.texts())


def test_no_more_than_the_limit(bot, monkeypatch):
    claim(bot)
    crypto(monkeypatch, [closed_hour()])
    for i in range(W.MAX_WATCHES):
        W.write(bot.dir, W.new(core.Req(base=f"C{i}", interval="1h").to_dict(), OWNER, "", now=i))
    core.handle_update(bot.ctx, message("/watch btc h1"))
    assert len(records(bot)) == W.MAX_WATCHES and "mức tối đa" in bot.texts()[-1] and bot.photos() == []
    core.handle_update(bot.ctx, message("/watch c3 h1"))                  # one already on the list can still be changed
    assert len(records(bot)) == W.MAX_WATCHES and "Đã cập nhật theo dõi" in bot.texts()[-1]


def test_the_button_under_a_result_watches_it_without_forecasting_again(bot, monkeypatch):
    claim(bot)
    last = [closed_hour()]
    crypto(monkeypatch, last)
    core.handle_update(bot.ctx, message("eth h1"))
    [photo] = bot.photos()
    assert "🔔 Theo dõi" in photo["buttons"]
    rid = bot.ctx.sent[-1]["id"]
    bot.calls.clear()
    core.handle_update(bot.ctx, button(f"w:{rid}"))
    [rec] = records(bot)
    assert bot.photos() == [] and rec["req"]["base"] == "ETH" and rec["last"] == last[0] and rec["next"] == last[0] + 2 * H
    assert "Đã bật theo dõi ETH/USDT perp · H1" in bot.texts()[-1]
    bot.calls.clear()
    core.handle_update(bot.ctx, message("eth h1"))                        # from now on its results offer to stop it
    assert "🔕 Dừng theo dõi" in bot.photos()[0]["buttons"]
    core.handle_update(bot.ctx, button("w:missing"))
    assert "đã cũ" in bot.texts()[-1] and len(records(bot)) == 1
    core.handle_update(bot.ctx, document_result(bot))                     # a CSV result has no such button and cannot be watched
    assert "🔔 Theo dõi" not in bot.photos()[-1]["buttons"]
    core.handle_update(bot.ctx, button(f"w:{bot.ctx.sent[-1]['id']}"))
    assert "File CSV không theo dõi" in bot.texts()[-1] and len(records(bot)) == 1


def document_result(bot):
    from bot.test_core import document
    return document()


def test_a_result_whose_candle_has_since_closed_is_run_at_the_next_look(bot, monkeypatch):
    claim(bot)
    crypto(monkeypatch, [closed_hour() - 5 * H])                          # an old result: its next close is long past
    core.handle_update(bot.ctx, message("eth h1"))
    core.handle_update(bot.ctx, button(f"w:{bot.ctx.sent[-1]['id']}"))
    [rec] = records(bot)
    assert rec["next"] == 0 and W.due([rec]) == [rec] and "trong khoảng 5 phút tới" in bot.texts()[-1]


# ---------------------------------------------------------------- stopping

def test_stopping_from_a_result_from_the_list_and_by_typing(bot, monkeypatch):
    claim(bot)
    crypto(monkeypatch, [closed_hour()])
    for cmd in ("/watch btc h1", "/watch btc h4", "/watch eth h4", "/watch ltc h4"):
        core.handle_update(bot.ctx, message(cmd))
    ids = {f"{r['req']['base']} {r['req']['interval']}": r["id"] for r in records(bot)}
    assert len(ids) == 4
    listing = bot.html()[-1]
    check(listing)
    assert {"🔕 BTC H1", "🔕 BTC H4", "🔕 ETH H4", "🔕 LTC H4", "🔕 Dừng tất cả", "🔄 Cập nhật"} <= set(rich.labels(listing))

    bot.calls.clear()
    core.handle_update(bot.ctx, button(f"uw:{ids['BTC 1h']}"))            # under a result: the list arrives as a new message
    assert [m for m, p, f in bot.calls if m != "answerCallbackQuery"] == ["sendRichMessage"]
    assert "Đã dừng theo dõi BTC/USDT perp · H1" in bot.texts()[-1]
    bot.calls.clear()
    press = button(f"uwl:{ids['ETH 4h']}")
    press["callback_query"]["message"]["message_id"] = 77                 # on the list: the list is replaced where it is
    core.handle_update(bot.ctx, press)
    assert [(m, p.get("message_id")) for m, p, f in bot.calls if m != "answerCallbackQuery"] == [("editMessageText", 77)]
    assert sorted(f"{r['req']['base']} {r['req']['interval']}" for r in records(bot)) == ["BTC 4h", "LTC 4h"]
    core.handle_update(bot.ctx, button(f"uw:{ids['ETH 4h']}"))            # pressed twice
    assert "đã dừng từ trước" in bot.texts()[-1] and len(records(bot)) == 2

    core.handle_update(bot.ctx, message("/unwatch doge"))
    assert "Không có mục theo dõi nào khớp" in bot.texts()[-1] and len(records(bot)) == 2
    core.handle_update(bot.ctx, message("/watch btc h1"))
    core.handle_update(bot.ctx, message("/unwatch btc"))                  # two timeframes of BTC: which one?
    assert "Có 2 mục khớp" in bot.texts()[-1] and len(records(bot)) == 3
    core.handle_update(bot.ctx, message("/unwatch btc h4"))
    assert sorted(f"{r['req']['base']} {r['req']['interval']}" for r in records(bot)) == ["BTC 1h", "LTC 4h"]
    core.handle_update(bot.ctx, message("/unwatch 1"))                    # by its place in the list
    assert [r["req"]["base"] for r in records(bot)] == ["BTC"]
    core.handle_update(bot.ctx, message("/watch eth h4"))
    core.handle_update(bot.ctx, message("/unwatch all"))
    assert records(bot) == [] and "Chưa theo dõi mã nào" in bot.texts()[-1]


# ---------------------------------------------------------------- the scheduled run

def scheduled(bot, ids=None, **ctx):
    """What the watch worker does when the scheduler starts it."""
    bot.calls.clear()
    bot.ctx.sent.clear()
    for k, v in ctx.items():
        setattr(bot.ctx, k, v)
    return core.run_watches(bot.ctx, ids if ids is not None else [r["id"] for r in records(bot)])


def test_a_due_watch_forecasts_the_new_candle_and_says_nothing_until_then(bot, monkeypatch):
    claim(bot)
    last = [closed_hour()]
    crypto(monkeypatch, last)
    core.handle_update(bot.ctx, message("/watch btc h1 200"))
    [rec] = records(bot)
    wid = rec["id"]

    assert scheduled(bot) == [(wid, "skipped")] and bot.calls == []       # not due: the worker was started for nothing
    W.write(bot.dir, {**rec, "next": time.time() - 1})
    assert scheduled(bot) == [(wid, "same")] and bot.calls == []          # due, but the exchange has no new candle yet
    [rec] = records(bot)
    assert rec["misses"] == 1 and 290 < rec["next"] - time.time() <= 300 and rec["runs"] == 0

    last[0] += H                                                          # the candle has closed
    W.write(bot.dir, {**rec, "next": time.time() - 1})
    assert scheduled(bot, cost=usage.prices(2, 3072, "ap", 2, 0), started=time.time(), boot=12.0) == [(wid, "sent")]
    [photo] = bot.photos()
    assert photo["caption"].startswith("🔔 Theo dõi tự động: nến H1 vừa đóng.") and "🔕 Dừng theo dõi" in photo["buttons"]
    assert [m for m, p, f in bot.calls] == ["sendRichMessage"]            # no "đang lấy dữ liệu" before it, nothing after
    check(photo["html"])
    assert "https://bot.test/c/" in photo["html"]
    [rec] = records(bot)
    assert rec["last"] == last[0] and rec["next"] == last[0] + 2 * H and (rec["misses"], rec["runs"]) == (0, 1)
    assert 0 < rec["usd"] == bot.ctx.sent[-1]["cost"] < 0.01
    [event] = store.read_usage(bot.dir, time.time() - 60)                 # /status counts it as a result of that day
    assert event["n"] == 1 and event["watch"] and event["w"]["idle"] == 2


def test_errors_are_retried_then_reported_then_the_watch_is_paused(bot, monkeypatch):
    claim(bot)
    crypto(monkeypatch, [closed_hour()])
    core.handle_update(bot.ctx, message("/watch btc h1"))
    monkeypatch.setattr(market, "load_crypto", lambda *a, **k: (_ for _ in ()).throw(market.DataError("Sàn không trả lời.")))
    said = []
    for n in range(1, W.PAUSE_AT + 2):
        [rec] = records(bot)
        W.write(bot.dir, {**rec, "next": 0})
        out = scheduled(bot)
        said.append(bot.texts())
        if n <= W.PAUSE_AT:
            assert out[0][1] == "error" and records(bot)[0]["fails"] == n
    assert [n + 1 for n, t in enumerate(said) if t] == [W.WARN_AT, W.PAUSE_AT]   # told twice, not twelve times
    assert "3 lần liên tiếp" in said[W.WARN_AT - 1][0] and "Sàn không trả lời." in said[W.WARN_AT - 1][0]
    assert "Đã tạm dừng theo dõi BTC/USDT perp · H1" in said[W.PAUSE_AT - 1][0]
    [rec] = records(bot)
    assert rec["paused"] == "Sàn không trả lời." and W.due([rec], time.time() + 10 ** 6) == [] and out == [(rec["id"], "skipped")]
    core.handle_update(bot.ctx, message("/watch"))
    assert "⏸ tạm dừng" in bot.texts()[-1]


def test_a_batch_pays_its_start_up_once_and_keeps_going_past_a_failure(bot, monkeypatch):
    claim(bot)
    last = [closed_hour()]
    crypto(monkeypatch, last)
    for cmd in ("/watch btc h1", "/watch nope2 h1", "/watch eth h1"):
        core.handle_update(bot.ctx, message(cmd))
    ids = [r["id"] for r in records(bot)]
    for rec in records(bot):
        W.write(bot.dir, {**rec, "next": 0, "req": {**rec["req"], "base": "NOPE"} if rec["req"]["base"] == "NOPE2" else rec["req"]})
    last[0] += H
    out = scheduled(bot, cost=usage.prices(2, 3072, "ap", 2, 0), started=time.time() - 30, boot=20.0)
    assert [what for _, what in out] == ["sent", "error", "sent"] and len(bot.photos()) == 2
    first, second = bot.ctx.sent
    assert first["cost"] > 2 * second["cost"]                             # the 20 s start-up and the 30 s before are the first one's


def test_a_watch_stopped_during_its_forecast_stays_stopped_and_an_old_owners_is_not_run(bot, monkeypatch):
    claim(bot)
    last = [closed_hour()]
    crypto(monkeypatch, last)
    core.handle_update(bot.ctx, message("/watch btc h1"))
    [rec] = records(bot)
    W.write(bot.dir, {**rec, "next": 0})
    last[0] += H
    reload = lambda: W.remove(bot.dir, rec["id"]) if bot.ctx.sent else None   # the owner presses 🔕 while it runs
    assert scheduled(bot, reload=reload) == [(rec["id"], "sent")] and records(bot) == []

    bot.ctx.reload = lambda: None
    W.write(bot.dir, {**rec, "next": 0, "chat_id": 999})                   # set up by someone who no longer owns the bot
    assert scheduled(bot) == [(rec["id"], "skipped")] and bot.calls == []
    assert scheduled(bot, ids=["gone", "../state"]) == [("gone", "skipped"), ("../state", "skipped")]


# ---------------------------------------------------------------- what the owner sees

def test_the_list_shows_when_how_often_and_what_it_costs(bot):
    now = 1_766_000_000.0
    recs = [{**W.new(core.Req(base="BTC", interval="4h", steps=6).to_dict(), OWNER, "", now), "next": now + 3600, "runs": 10, "usd": 0.02,
             "per_month": 180.0},
            {**W.new(core.Req(kind="yahoo", symbol="HOSE:HPG", interval="1d", horizon="1w").to_dict(), OWNER, "", now), "next": now - 5,
             "per_month": 21.7, "seconds": 4.0}]
    bot.ctx.watch_cost = usage.prices(2, 3072, "ap", 2, 0)
    html = core.watch_html(bot.ctx, recs, now=now)
    text = rich.plain(html)
    check(html)
    assert "BTC/USDT perp · H4 · 6 nến" in text and core.clock(now + 3600) in text and "≈ $0.36" in text     # 180 runs at $0.002
    assert "HOSE:HPG · D1 · tới 1w" in text and "trong ít phút" in text
    each = usage.one(bot.ctx.watch_cost, 4.0 + usage.OVERHEAD_GUESS, usage.BOOT_GUESS)                          # no runs yet: a guess
    assert f"Tổng cộng ≈ {usage.money(0.36 + 21.7 * each)}" in text
    assert rich.labels(html)[:2] == ["🔕 BTC H4", "🔕 HPG D1"]
    bot.ctx.watch_cost = None
    assert "—" in rich.plain(core.watch_html(bot.ctx, recs[1:], now=now)) and "Tổng cộng" not in rich.plain(core.watch_html(bot.ctx, recs[1:], now=now))


def test_help_and_diag_know_about_watch(bot):
    claim(bot)
    core.handle_update(bot.ctx, message("/help"))
    assert "/watch btc h4" in bot.texts()[-1] and "🔔 Theo dõi" in rich.labels(bot.html()[-1])
    core.handle_update(bot.ctx, button("cmd:watch"))
    assert "Chưa theo dõi mã nào" in bot.texts()[-1]
    now = 1_766_000_000.0
    assert "chưa thấy chạy" in core.heartbeat_line(bot.ctx, now)
    bot.ctx.heartbeat = lambda: {"t": now - 120}
    assert core.heartbeat_line(bot.ctx, now).startswith("✅") and "2 phút" in core.heartbeat_line(bot.ctx, now)
    bot.ctx.heartbeat = lambda: {"t": now - 3600}
    assert core.heartbeat_line(bot.ctx, now).startswith("❌")
    bot.ctx.heartbeat = lambda: 1 / 0
    assert "không đọc được" in core.heartbeat_line(bot.ctx, now)


# ---------------------------------------------------------------- the scheduler itself

def test_the_scheduler_starts_one_worker_for_all_due_watches_and_none_otherwise(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    monkeypatch.setenv("BOT_COMMIT", "abc123")
    import bot.modal_app as M

    spawned, beat = [], {}
    monkeypatch.setattr(M, "DATA", tmp_path)
    monkeypatch.setattr(M, "vol", type("V", (), {"reload": lambda self: None})())
    monkeypatch.setattr(M, "seen", type("S", (), {"put": lambda self, k, v: beat.update({k: v}), "get": lambda self, k: beat.get(k)})())
    monkeypatch.setattr(M, "watch_run", type("R", (), {"spawn": lambda self, ids, now: spawned.append(ids)})())
    assert M._look(True) == {"watches": 0, "due": 0} and spawned == [] and beat["tick"]["commit"] == "abc123"
    now = time.time()
    mk = lambda base, nxt, **more: W.write(tmp_path, {**W.new(core.Req(base=base, interval="1h").to_dict(), OWNER, "", now), "next": nxt, **more})
    mk("BTC", now - 1), mk("ETH", now + 900), mk("LTC", 0.0), mk("SOL", 0.0, paused="lỗi")
    assert M._look(False) == {"watches": 4, "due": 2} and spawned == []    # the check after a deploy starts nothing
    assert M._look(True) == {"watches": 4, "due": 2}
    [ids] = spawned
    assert sorted(ids) == sorted(W.watch_id(core.Req(base=b, interval="1h").to_dict()) for b in ("BTC", "LTC"))
    assert M._heartbeat()["due"] == 2 and abs(M._heartbeat()["t"] - now) < 5
    monkeypatch.setattr(M, "seen", type("S", (), {"put": lambda self, k, v: 1 / 0})())
    assert M._look(True)["due"] == 2 and len(spawned) == 2                 # a heartbeat that cannot be written stops nothing


def test_a_result_records_how_far_the_price_is_from_what_kronos_was_shown(bot, monkeypatch):
    claim(bot)
    crypto(monkeypatch, [closed_hour()])
    core.handle_update(bot.ctx, message("btc h1 200"))
    r = bot.ctx.sent[-1]
    closes = [row[3] for row in bot.given]
    assert len(closes) == r["history"] and abs(r["wmean"] - sum(closes) / len(closes)) < 1e-6 and abs(r["wz"]) < 5
