"""Rich messages: every message the bot builds must be HTML that Telegram's "Rich HTML style" accepts, and /setting.

Run with: python -m pytest bot/test_rich.py
"""
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest

from bot import core, market, render, rich, store
from bot import settings as cfg
from bot.parse import Req, parse
from bot.test_core import OWNER, bot, button, claim, document, message  # noqa: F401  (bot is a fixture)

# https://core.telegram.org/bots/api#rich-html-style — "Only the tags mentioned above are currently supported."
INLINE = {"b", "strong", "i", "em", "u", "ins", "s", "strike", "del", "code", "mark", "sub", "sup", "tg-spoiler", "a", "tg-reference",
          "tg-emoji", "tg-time", "tg-math", "br", "tg-button", "cite"}
BLOCK = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "pre", "footer", "hr", "ul", "ol", "li", "blockquote", "aside", "img", "video", "audio",
         "tg-document", "figure", "figcaption", "tg-map", "tg-collage", "tg-slideshow", "table", "caption", "tr", "th", "td", "details",
         "summary", "tg-math-block", "tg-button-row", "input"}
VOID = {"br", "hr", "img", "input", "tg-map"}
ENTITIES = {"lt", "gt", "amp", "quot", "apos", "nbsp", "hellip", "mdash", "ndash", "lsquo", "rsquo", "ldquo", "rdquo"}
TEXT_ONLY_IN = {"table", "tr", "ul", "ol", "tg-button-row"}  # containers that hold other tags, never bare text


class Checker(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.stack, self.problems, self.buttons, self.chars = [], [], [], 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag not in INLINE | BLOCK:
            self.problems.append(f"<{tag}> is not a rich message tag")
        if tag in BLOCK - {"li", "tr", "td", "th", "summary", "caption", "figcaption"} and any(t in ("p", "td", "th", "li", "h3", "h4", "footer", "tg-button")
                                                                                             for t in self.stack) and tag not in ("ul", "ol"):
            self.problems.append(f"block <{tag}> inside {self.stack}")
        if tag in ("td", "th") and "tr" not in self.stack or tag == "tr" and "table" not in self.stack:
            self.problems.append(f"<{tag}> outside its table")
        if tag == "img" and self.stack:
            self.problems.append("media must be a block of its own")
        if tag == "tg-button":
            kind = a.get("type")
            if kind == "callback_data":
                if not 1 <= len((a.get("data") or "").encode()) <= 64:
                    self.problems.append(f"callback data must be 1-64 bytes: {a.get('data')!r}")
            elif kind == "url":
                if not (a.get("url") or "").startswith(("https://", "http://", "tg://")):
                    self.problems.append(f"bad button url {a.get('url')!r}")
            else:
                self.problems.append(f"button type {kind!r}")
            if a.get("style") not in (None, "danger", "success", "primary", "link") or (a.get("style") == "link" and kind != "callback_data"):
                self.problems.append(f"button style {a.get('style')!r}")
            self.buttons.append(a)
            if self.stack[-1:] == ["tg-button-row"]:
                self.row += 1
                if self.row > 8:
                    self.problems.append("more than 8 buttons in a row")
        if tag == "tg-button-row":
            self.row = 0
            if self.stack:
                self.problems.append("a button row must be a block of its own")
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.stack.pop()

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.problems.append(f"</{tag}> closes {self.stack[-1:] or 'nothing'}")
        else:
            self.stack.pop()

    def handle_data(self, data):
        self.chars += len(data)
        if data.strip() and (not self.stack or self.stack[-1] in TEXT_ONLY_IN):
            self.problems.append(f"bare text {data.strip()[:30]!r} in {self.stack[-1:] or 'the top level'}")

    def handle_entityref(self, name):
        if name not in ENTITIES:
            self.problems.append(f"&{name}; is not supported")

    def handle_charref(self, name):
        pass  # all numerical entities are supported


def check(body: str) -> Checker:
    c = Checker()
    c.feed(body)
    c.close()
    assert not c.stack, f"unclosed {c.stack}"
    assert not c.problems, c.problems
    assert 0 < c.chars and len(body) <= rich.LIMIT
    return c


def a_result(odd: bool = False, floored: bool = False) -> dict:
    rng = np.random.default_rng(0)
    n = 300
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = pd.DataFrame({"timestamps": pd.to_datetime(1_700_000_000 + 14400 * np.arange(n), unit="s"), "open": close, "high": close * 1.01,
                       "low": close * 0.99, "close": close, "volume": 1000.0})
    mk = market.Market(df, "Binance", "UTC", True, 'A&B <"perp">')
    future = market.future_index(df["timestamps"], 14400, True, steps=6)
    paths = close[-1] * np.exp(np.cumsum(rng.normal(-0.2 if odd else 0, 0.01, (200, 6)), axis=1))
    if floored:
        paths[:20, -1] = -1
    req = Req(base="A&B", interval="4h", steps=6, paths=200, temp=0.8, top_k=50)
    r = render.summarize("abc", req.to_dict(), mk, future, paths, 2.0, "test")
    r["history"] = 294
    return r


def test_every_kind_of_message_is_valid_rich_html():
    s = cfg.load({})
    check(core.help_html(s))
    check(core.help_html(s, "✅ Bot đã khóa theo tài khoản của bạn."))
    check(cfg.view(s))
    check(cfg.view({**s, "paths": 1000, "steps": 200, "temp": 0.35, "history": 77, "interval": "30m"}, 'Đã đổi: <x> & "y".'))
    check(core.diag_html(["✅ Binance perp: 70 nến (0.4s)", "❌ <lỗi> & thế"], [{"at": "x", "what": "<b>", "error": "a & b"}]))
    check(core.diag_html([], []))
    check(rich.p("một\nhai\n\nba <b> & c"))
    for r in (a_result(), a_result(odd=True), a_result(floored=True)):
        req = Req.from_dict(r["req"])
        c = check(render.rich_result(r, "https://bot.test/c/abc", 14400, core.buttons("abc", req, "https://bot.test/c/abc")))
        assert [b.get("url") for b in c.buttons][0] == "https://bot.test/c/abc" and len(c.buttons) == 10
        check(render.rich_result(r, None, 14400, ""))


def test_the_result_message_says_what_the_caption_said():
    r = a_result(odd=True, floored=True)
    body = render.rich_result(r, "https://bot.test/c/abc", 14400, "")
    text = rich.plain(body)
    assert 'A&B <"perp"> · Binance · H4' in text and "Dự báo bất thường" in text and "paths bị model cho giá ≤ 0" in text
    assert f"Median: {render.fmt(r['p50'][-1], r['dec'])}" in text and "Paths kết thúc cao hơn" in text
    assert "T 0.8 · top-k 50" in text and "294 nến lịch sử" in text and render.DISCLAIMER in text
    assert body.count('<img src="tg://photo?id=chart"/>') == 1 and "tg-button" not in text


def test_plain_drops_buttons_and_keeps_the_words():
    body = "<h3>Tiêu đề</h3><p>a &amp; b<br>c</p>" + rich.table([("x", "<b>1</b>")]) + rich.row([rich.button("Nút", data="d")]) + "<footer>hết</footer>"
    assert rich.plain(body) == "Tiêu đề\na & b\nc\nx: 1\n\nhết" and rich.labels(body) == ["Nút"]


def test_forecasts_go_out_as_one_rich_message_with_the_chart_attached(bot):
    claim(bot)
    bot.calls.clear()
    core.handle_update(bot.ctx, document())
    methods = [m for m, p, f in bot.calls]
    assert methods == ["getFile", "sendRichMessage", "editMessageText", "sendRichMessage", "deleteMessage"] and bot.plain_calls() == []
    _, params, files = bot.calls[3]
    assert params["rich_message"]["media"] == [{"id": "chart", "media": {"type": "photo", "media": "attach://chart"}}]
    assert files["chart"][1][:8] == b"\x89PNG\r\n\x1a\n" and params["rich_message"]["skip_entity_detection"] is True
    check(params["rich_message"]["html"])
    for m, p, f in bot.calls:
        if "rich_message" in p:
            check(p["rich_message"]["html"])


def test_a_refused_rich_message_is_sent_the_plain_way_and_noted(bot, monkeypatch):
    claim(bot)
    fake = core.tg

    def refuses_rich(ctx, method, **kw):
        out = fake(ctx, method, **kw)
        if "rich_message" in kw:
            ctx.refused.append((method, "Bad Request: can't parse rich message"))
            return {}
        return out

    monkeypatch.setattr(core, "tg", refuses_rich)
    bot.calls.clear()
    core.handle_update(bot.ctx, document())
    plain = [(m, p) for m, p, f in bot.calls if "rich_message" not in p and m.startswith(("send", "edit"))]
    assert [m for m, p in plain] == ["sendMessage", "editMessageText", "sendPhoto"]
    assert "Median" in plain[-1][1]["caption"] and plain[-1][1]["reply_markup"]["inline_keyboard"]
    assert "can't parse rich message" in store.read_errors(bot.dir)[-1]["error"]
    bot.calls.clear()
    core.handle_update(bot.ctx, message("/help"))
    assert [m for m, p, f in bot.calls if "rich_message" not in p] == ["sendMessage"] and "Kronos Forecast" in bot.calls[-1][1]["text"]


def test_an_edit_that_changes_nothing_is_not_a_failure(bot, monkeypatch):
    claim(bot)
    fake = core.tg

    def not_modified(ctx, method, **kw):
        fake(ctx, method, **kw)
        ctx.refused.append((method, "Bad Request: message is not modified"))
        return {}

    monkeypatch.setattr(core, "tg", not_modified)
    bot.calls.clear()
    core.handle_update(bot.ctx, {"callback_query": {"id": "q", "data": "set:model:small", "from": {"id": OWNER},
                                                    "message": {"message_id": 7, "chat": {"id": OWNER, "type": "private"}}}})
    assert [m for m, p, f in bot.calls] == ["answerCallbackQuery", "editMessageText"] and store.read_errors(bot.dir) == []


# ---------------------------------------------------------------- /setting

def test_setting_shows_the_values_and_buttons_change_them_in_place(bot):
    claim(bot)
    bot.calls.clear()
    core.handle_update(bot.ctx, message("/setting"))
    method, params, _ = bot.calls[-1]
    c = check(params["rich_message"]["html"])
    assert method == "sendRichMessage" and {"set:model:base", "set:paths:1000", "set:temp:0.8", "set:history:0", "set:reset"} <= {b.get("data") for b in c.buttons}
    for spec in cfg.SPECS:  # every button's value is one its own setting accepts
        for choice in spec.choices:
            assert spec.read(str(choice)) == choice
    press = lambda data: core.handle_update(bot.ctx, {"callback_query": {"id": "q", "data": data, "from": {"id": OWNER},
                                                                         "message": {"message_id": 42, "chat": {"id": OWNER, "type": "private"}}}})
    press("set:model:base")
    press("set:temp:0.8")
    method, params, _ = bot.calls[-1]
    assert method == "editMessageText" and params["message_id"] == 42 and "Temperature (T) → 0.8" in rich.plain(params["rich_message"]["html"])
    assert store.read_state(bot.dir) == {"owner_id": OWNER, "settings": {"model": "base", "temp": 0.8}}
    press("set:reset")
    assert store.read_state(bot.dir) == {"owner_id": OWNER, "settings": {}} and "về mặc định" in bot.texts()[-1]
    press("set:paths:99999")
    assert "⚠️" in bot.texts()[-1] and store.read_state(bot.dir)["settings"] == {}


@pytest.mark.parametrize("text, stored", [
    ("/setting paths 300", {"paths": 300}),
    ("/setting t 0,8 model base", {"temp": 0.8, "model": "base"}),
    ("/settings khung H1 nen 18", {"interval": "1h", "steps": 18}),
    ("/setting top_k=50 top-p=0.95", {"top_k": 50, "top_p": 0.95}),
    ("/setting san okx market spot lichsu 300", {"exchange": "okx", "market": "spot", "history": 300}),
    ("/setting history max paths 500", {}),
])
def test_setting_values_can_be_typed(bot, text, stored):
    claim(bot)
    core.handle_update(bot.ctx, message(text))
    assert store.read_state(bot.dir).get("settings", {}) == stored and "⚠️" not in bot.texts()[-1]
    check(bot.html()[-1])


@pytest.mark.parametrize("text, said", [
    ("/setting paths", "cần một giá trị"), ("/setting paths 3", "từ 4 đến 1000"), ("/setting xyz 3", "Không có thông số"),
    ("/setting t 9", "từ 0.1 đến 2"), ("/setting model huge", "một trong"), ("/setting khung 7h", "Khung nến phải"),
    ("/setting lichsu 10", "từ 64 đến 512"), ("/setting paths 300 nen 0", "từ 1 đến 200"),
])
def test_a_bad_setting_changes_nothing_and_says_why(bot, text, said):
    claim(bot)
    core.handle_update(bot.ctx, message(text))
    assert said in bot.texts()[-1] and "settings" not in store.read_state(bot.dir)


def test_settings_are_the_defaults_of_a_forecast_and_the_message_still_wins(bot, monkeypatch):
    claim(bot)
    core.handle_update(bot.ctx, message("/setting model base paths 120 nen 9 khung d1 t 0.7 top_p 1 top_k 30 lichsu 100 san okx market spot"))
    asked = []
    monkeypatch.setattr(core, "run", lambda ctx, chat_id, req, csv_text=None: asked.append(req))
    core.handle_update(bot.ctx, message("ltc"))
    q = asked[-1]
    assert (q.model, q.paths, q.steps, q.interval, q.exchange, q.perp) == ("base", 120, 9, "1d", "okx", False)
    assert (q.temp, q.top_p, q.top_k, q.history, q.paths_given, q.interval_given) == (0.7, 1.0, 30, 100, False, False)
    core.handle_update(bot.ctx, message("#LTC:Binance H4 500 mini perp 30 nến"))
    q = asked[-1]
    assert (q.model, q.paths, q.steps, q.interval, q.exchange, q.perp, q.temp) == ("mini", 500, 30, "4h", "binance", True, 0.7)
    core.handle_update(bot.ctx, message("HOSE:HPG"))
    assert (asked[-1].kind, asked[-1].interval, asked[-1].exchange) == ("yahoo", "1d", None)
    core.handle_update(bot.ctx, button("ex:btc h4"))                      # the examples under /help use the settings too
    assert (asked[-1].base, asked[-1].interval, asked[-1].model) == ("BTC", "4h", "base")


def test_sampling_settings_and_the_shorter_history_reach_kronos(bot):
    claim(bot)
    core.handle_update(bot.ctx, message("/setting t 0.7 top_p 0.95 top_k 20 lichsu 80"))
    core.handle_update(bot.ctx, document())
    assert bot.sampling == {"T": 0.7, "top_p": 0.95, "top_k": 20} and len(bot.given) == 80
    r = bot.ctx.sent[-1]
    assert r["history"] == 80 and len(r["candles"]) > 80                  # the chart still shows the whole history
    assert "T 0.7 · top-k 20" in bot.texts()[-1] and "80 nến lịch sử" in bot.texts()[-1]


def test_without_settings_a_message_is_read_exactly_as_before():
    plain, with_defaults = parse("#LTC:Binance H4 500"), parse("#LTC:Binance H4 500", cfg.load({}))
    assert plain == with_defaults and parse("btc") == parse("btc", cfg.load({"settings": {"paths": "nonsense", "unknown": 1}}))


def test_default_paths_that_do_not_fit_are_lowered_and_the_setting_says_so(bot):
    claim(bot)
    core.handle_update(bot.ctx, message("/setting paths 1000 nen 60"))
    assert "tự giảm còn 500 paths" in bot.texts()[-1]
    core.handle_update(bot.ctx, document())
    assert bot.ctx.sent[-1]["paths_n"] == 500 and bot.ctx.sent[-1]["steps"] == 60


def test_help_shows_the_defaults_in_force(bot):
    claim(bot)
    core.handle_update(bot.ctx, message("/setting model base khung d1 san bybit"))
    core.handle_update(bot.ctx, message("/help"))
    assert "nến D1 · 6 nến tới · 500 paths · model base · sàn Bybit trước" in bot.texts()[-1]
    core.handle_update(bot.ctx, button("cmd:setting"))
    assert "Cài đặt Kronos" in bot.texts()[-1]


def test_selftest_reports_what_telegram_refused_and_cleans_up(bot, monkeypatch):
    r = a_result()
    img = render.png(r, 14400)
    bot.ctx.strict = True
    out = core.rich_selftest(bot.ctx, OWNER, r, img, 14400)
    assert [why for _, why in out] == [""] * 9 and len(out) == 9
    assert sum(m == "deleteMessage" for m, p, f in bot.calls) == 8 and bot.plain_calls() == []
    assert all(p.get("disable_notification") for m, p, f in bot.calls if m == "sendRichMessage")
    fake = core.tg

    def refuses_photos(ctx, method, **kw):
        if kw.get("files"):
            ctx.refused.append((method, "Bad Request: wrong media"))
            return {}
        return fake(ctx, method, **kw)

    monkeypatch.setattr(core, "tg", refuses_photos)
    out = core.rich_selftest(bot.ctx, OWNER, r, img, 14400)
    assert [what for what, why in out if why] == ["kết quả kèm ảnh và nút bấm", "kết quả của theo dõi tự động"]
    assert out[-1][1] == "Bad Request: wrong media"
