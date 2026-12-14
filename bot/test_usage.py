"""What a result costs and the /status report.

Run with: python -m pytest bot/test_usage.py
"""
import time

import pytest

from bot import core, rich, store, usage
from bot.test_core import OWNER, bot, button, claim, document, message  # noqa: F401  (bot is a fixture)
from bot.test_rich import check

COST = usage.prices(2, 3072, "ap", 60, 120)
NOW = 1_797_250_000.0  # 14 Dec 2026, 13:26 UTC


def test_prices_follow_modals_public_rates():
    assert COST["worker"] == pytest.approx((2 * 0.0000131 + 3 * 0.00000222) * 1.15) and COST["worker"] * 3600 == pytest.approx(0.136, abs=0.001)
    assert usage.prices(2, 3072, "ap-southeast", 60, 120)["worker"] == pytest.approx(COST["worker"] / 1.15 * 1.75)
    assert usage.prices(2, 3072, None, 60, 120)["worker"] == pytest.approx(COST["worker"] / 1.15)
    # an 88-second forecast on a worker that had to start: start-up + work + the minute it then waits
    assert usage.one(COST, 88, boot=15) == pytest.approx((15 + 88 + 60) * COST["worker"] + 121 * COST["web"])
    assert [usage.money(x) for x in (0.00416, 0.0999, 0.1, 12.4)] == ["$0.0042", "$0.0999", "$0.10", "$12.40"]


def test_the_wait_after_a_message_is_billed_only_until_the_next_one():
    alone = usage.priced([{"t0": NOW - 1000, "t1": NOW - 990, "boot": 10, "n": 1}], COST, NOW)[0]["usd"]
    assert alone == pytest.approx(usage.one(COST, 10, boot=10))
    a, b = usage.priced([{"t0": NOW - 500, "t1": NOW - 490, "n": 1}, {"t0": NOW - 480, "t1": NOW - 470, "n": 1}], COST, NOW)
    assert a["usd"] == pytest.approx((10 + 10) * COST["worker"] + (1 + 20) * COST["web"]) and b["usd"] == pytest.approx(usage.one(COST, 10))
    running = usage.priced([{"t0": NOW - 20, "t1": NOW - 15, "n": 1}], COST, NOW)[0]["usd"]      # still inside its wait
    assert running == pytest.approx((5 + 15) * COST["worker"] + 21 * COST["web"])
    old = usage.priced([{"t0": NOW - 500, "t1": NOW - 490, "n": 1, "w": {**COST, "worker": 1.0, "web": 0.0}}], COST, NOW)[0]["usd"]
    assert old == pytest.approx(70.0)                                                           # priced as recorded at the time


def test_days_are_utc_and_empty_days_are_listed():
    events = usage.priced([{"t0": NOW - 86400 * 2, "t1": NOW - 86400 * 2 + 5, "n": 2}, {"t0": NOW - 60, "t1": NOW - 50, "n": 1},
                           {"t0": NOW - 86400 * 40, "t1": NOW - 86400 * 40 + 5, "n": 9}], COST, NOW)
    days = usage.by_day(events, 10, NOW)
    assert [d["day"] for d in days[:3]] == ["2026-12-14", "2026-12-13", "2026-12-12"] and len(days) == 10
    assert [d["n"] for d in days] == [1, 0, 2, 0, 0, 0, 0, 0, 0, 0] and days[1]["usd"] == 0
    assert usage.month_total(events, NOW) == pytest.approx(events[1]["usd"] + events[2]["usd"])  # 40 days ago was November


def test_forecasts_made_before_records_existed_are_estimated_from_the_stored_results():
    got = usage.from_results([{"at": NOW - 5000, "seconds": 3.0}, {"at": NOW - 4990, "seconds": 3.0}, {"at": NOW - 10, "seconds": 3.0}], NOW - 100)
    assert [(e["n"], e["boot"], e["guess"]) for e in got] == [(1, usage.BOOT_GUESS, True), (1, 0.0, True)]
    assert got[0]["t1"] - got[0]["t0"] == pytest.approx(3.0 + usage.OVERHEAD_GUESS)


@pytest.fixture
def paid(bot, monkeypatch):
    """The bot as it runs on Modal: costs are tracked."""
    bot.ctx.cost = COST
    claim(bot)
    bot.calls.clear()
    return bot


def test_a_result_says_what_it_cost_and_every_update_is_recorded(paid):
    paid.ctx.started, paid.ctx.boot = time.time() - 30, 12.0             # the worker started 12 s late and has run for 30 s
    core.handle_update(paid.ctx, document())
    r = paid.ctx.sent[-1]
    assert r["cost"] == pytest.approx(usage.one(COST, 32, boot=12), rel=0.02)
    assert f"chi phí ≈ {usage.money(r['cost'])}" in paid.texts()[-1] and store.read_json(store.result_path(paid.dir, r["id"], "json"))["cost"] == r["cost"]
    core.handle_update(paid.ctx, message("/help"))
    kept = sorted(store.read_usage(paid.dir, time.time() - 3600), key=lambda e: e["t1"])
    assert len(kept) == 3 and kept[-2]["n"] == 1 and kept[-2]["boot"] == 12.0 and kept[-2]["w"] == COST


def test_without_cost_tracking_nothing_is_recorded_or_shown(bot):
    claim(bot)
    core.handle_update(bot.ctx, document())
    assert "chi phí" not in bot.texts()[-1] and "cost" not in bot.ctx.sent[-1] and store.read_usage(bot.dir, 0) == []
    core.handle_update(bot.ctx, message("/status"))
    assert "không theo dõi chi phí" in bot.texts()[-1]


def test_a_record_that_cannot_be_written_does_not_lose_the_answer(paid, monkeypatch):
    monkeypatch.setattr(store, "add_usage", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    core.handle_update(paid.ctx, message("/help"))
    assert "Kronos Forecast" in paid.texts()[-1]


def events():
    return usage.priced([{"t0": NOW - 86400 * 2, "t1": NOW - 86400 * 2 + 5, "n": 2}, {"t0": NOW - 600, "t1": NOW - 510, "boot": 15, "n": 1}], COST, NOW)


def test_status_without_modals_figures_is_an_estimate_and_says_so():
    body = core.status_html(COST, events(), {"month_error": "PermissionDenied: Team plan required <x>"}, NOW)
    check(body)
    text = rich.plain(body)
    spent = sum(e["usd"] for e in events())
    assert "Credit miễn phí mỗi tháng: $30.00" in text and f"Đã dùng tháng 12 (bot ước tính): {usage.money(spent)}" in text
    assert f"Credit còn lại: ${30 - spent:.2f}" in text and "Credit làm mới: 01/01/2027" in text and "Phải trả thêm tháng này: $0.00" in text
    assert "Ngày: Số kết quả: Chi tiêu" in text and f"14/12: 1: ≈ {usage.money(events()[1]['usd'])}" in text and "13/12: 0: –" in text
    assert f"Tổng: 3: {usage.money(spent)}" in text and "không cho bot đọc số dư thật (PermissionDenied: Team plan required <x>)" in text
    assert text.count("/12:") + text.count("/11:") == 10 and rich.labels(body) == ["🔄 Cập nhật", "⚙️ Cài đặt", "❓ Hướng dẫn"]


def test_status_prefers_modals_own_figures():
    daily = {time.strftime("%Y-%m-%d", time.gmtime(NOW - 86400 * i)): 0.25 for i in range(1, 11)}
    body = core.status_html(COST, events(), {"month": {"metered": 31.5, "billed": 1.5, "adjustments": {"credits": -30.0}}, "daily": daily}, NOW)
    text = rich.plain(check(body) and body)
    assert "Đã dùng tháng 12 (số của Modal): $31.50" in text and "Credit còn lại: $0.00" in text and "Phải trả thêm tháng này: $1.50" in text
    assert "13/12: 0: $0.25" in text and "12/12: 2: $0.25" in text and f"14/12: 1: ≈ {usage.money(events()[1]['usd'])}" in text
    empty = rich.plain(core.status_html(COST, events(), {"month": {"metered": 0.4, "billed": 0.0, "adjustments": {}}, "daily": dict.fromkeys(daily, 0.0)}, NOW))
    assert "12/12: 2: ≈" in empty and "không có báo cáo theo ngày" in empty   # an empty report is not taken for "nothing was spent"
    only_month = rich.plain(core.status_html(COST, events(), {"month": {"metered": 0.4, "billed": 0.0, "adjustments": {}}, "daily_error": "x"}, NOW))
    assert "Đã dùng tháng 12 (số của Modal): $0.40" in only_month and "Credit còn lại: $29.60" in only_month and "12/12: 2: ≈" in only_month


def test_status_command_reads_records_and_older_results(paid):
    old = store.result_path(paid.dir, "old1", "json")
    store.write_json(old, {"seconds": 4.0})
    import os
    os.utime(old, (time.time() - 86400 * 3, time.time() - 86400 * 3))
    store.write_json(store.result_path(paid.dir, "selfcheck-1", "json"), {"seconds": 4.0})
    core.handle_update(paid.ctx, document())
    paid.ctx.billing = lambda: {"month_error": "Forbidden"}
    paid.calls.clear()
    core.handle_update(paid.ctx, message("/status"))
    text = paid.texts()[-1]
    three_days_ago = time.strftime("%d/%m", time.gmtime(time.time() - 86400 * 3))
    assert f"{three_days_ago}: 1: ≈ $" in text and "Tổng: 2:" in text and "ước tính lại từ các kết quả đã lưu" in text
    paid.ctx.billing = lambda: (_ for _ in ()).throw(RuntimeError("down"))
    core.handle_update(paid.ctx, button("cmd:status"))
    assert "bot ước tính" in paid.texts()[-1] and "RuntimeError" in paid.texts()[-1]


# ---------------------------------------------------------------- versions in /status

class Reply:
    def __init__(self, body, code=200): self.body, self.status_code = body, code
    def json(self): return self.body


def test_versions_table_says_what_runs_and_whether_newer_exists(monkeypatch, tmp_path):
    from bot import upstream, versions

    monkeypatch.setenv("BOT_VERSION", "14")
    monkeypatch.setenv("BOT_COMMIT", "45fb17b9aa00")
    monkeypatch.setenv("BOT_DEPLOYED", "2026-12-14T05:19:37Z")
    assert upstream.bot_row()["version"] == "bản 14 · 45fb17b" and upstream.bot_row()["updated"] == "14/12/2026"
    for repo in upstream.WEIGHTS:
        ref = tmp_path / "hub" / ("models--" + repo.replace("/", "--")) / "refs" / "main"
        ref.parent.mkdir(parents=True)
        ref.write_text("aaa" if repo.endswith("small") else "same")
    asked = []

    def get(url, **kw):
        asked.append(url)
        if "api.github.com" in url:
            return Reply({"ahead_by": 2, "base_commit": {"commit": {"committer": {"date": "2026-04-13T08:00:00Z"}}},
                          "commits": [{"commit": {"committer": {"date": "2026-11-01T00:00:00Z"}}}, {"commit": {"committer": {"date": "2026-12-01T00:00:00Z"}}}]})
        return Reply({"sha": "same", "lastModified": "2025-09-09T14:10:26.000Z"})

    monkeypatch.setattr(upstream.requests, "get", get)
    k = upstream.kronos_row()
    assert k["version"] == versions.KRONOS_COMMIT[:7] and k["updated"] == "13/04/2026" and "2 thay đổi mới hơn (gần nhất 01/12/2026)" in k["state"]
    assert asked[0].endswith(f"/repos/shiyu-coder/Kronos/compare/{versions.KRONOS_COMMIT}...master")
    w = upstream.weights_row(str(tmp_path))
    assert w["state"] == "Hugging Face có bản mới hơn cho: Kronos-small. Bot giữ bản đã kiểm chứng." and w["updated"] == ""
    (tmp_path / "hub" / "models--NeoQuasar--Kronos-small" / "refs" / "main").write_text("same")
    w = upstream.weights_row(str(tmp_path))
    assert w["state"] == "Đang là bản mới nhất trên Hugging Face." and w["updated"] == "09/09/2025"

    monkeypatch.setattr(upstream.requests, "get", lambda url, **kw: Reply({"ahead_by": 0, "base_commit": {"commit": {"committer": {"date": "2026-04-13T08:00:00Z"}}}, "commits": []}))
    assert upstream.kronos_row()["state"] == "Đang là bản mới nhất của Kronos gốc."
    monkeypatch.setattr(upstream.requests, "get", lambda url, **kw: Reply({"message": "rate limit"}, 403))
    assert upstream.kronos_row()["state"] == upstream.UNKNOWN and upstream.kronos_row()["updated"] == ""
    monkeypatch.setattr(upstream.requests, "get", lambda url, **kw: (_ for _ in ()).throw(OSError("offline")))
    assert upstream.kronos_row()["state"] == upstream.UNKNOWN and upstream.weights_row(str(tmp_path))["state"] == upstream.UNKNOWN
    assert len(upstream.rows()) == 3


def test_status_shows_the_versions_table(paid):
    rows = [{"name": "Bot", "version": "bản 14 · 45fb17b", "updated": "14/12/2026", "state": "Tự cập nhật <khi> có thay đổi."},
            {"name": "Kronos (mã nguồn)", "version": "67b630e", "updated": "", "state": "Đang là bản mới nhất của Kronos gốc."}]
    paid.ctx.versions = lambda: rows
    core.handle_update(paid.ctx, message("/status"))
    text = rich.plain(check(paid.html()[-1]) and paid.html()[-1])
    assert "Phiên bản\nThành phần: Phiên bản: Cập nhật lần cuối\nBot: bản 14 · 45fb17b: 14/12/2026\nKronos (mã nguồn): 67b630e: –" in text
    assert "• Bot: Tự cập nhật <khi> có thay đổi." in text
    paid.ctx.versions = lambda: (_ for _ in ()).throw(RuntimeError("x"))
    core.handle_update(paid.ctx, message("/status"))
    assert "Credit và chi phí" in paid.texts()[-1] and "Phiên bản" not in paid.texts()[-1]
