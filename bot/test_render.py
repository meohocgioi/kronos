"""The numbers, the chart image and the page made from a set of sampled paths (no network, no torch).

Run with: python -m pytest bot/test_render.py
"""
import re

import numpy as np
import pandas as pd
import pytest

from bot import market, page, render

HOUR, DAY = 3600, 86400


def result(price=100.0, steps=6, iv=4 * HOUR, vol=0.01, label="BTC/USDT perp", source="Binance", paths=200, drift=0.0, n=300):
    rng = np.random.default_rng(5)
    close = price * np.exp(np.cumsum(rng.normal(0, vol, n)))
    ts = pd.date_range("2026-03-02", periods=n, freq=f"{iv}s")
    df = pd.DataFrame({"timestamps": ts, "open": close * 0.999, "high": close * 1.004, "low": close * 0.996, "close": close, "volume": 5.0})
    future = pd.date_range(ts[-1] + pd.Timedelta(seconds=iv), periods=steps, freq=f"{iv}s")
    sampled = close[-1] * np.exp(np.cumsum(rng.normal(drift, vol, (paths, steps)), axis=1))
    mk = market.Market(df, source, "UTC", True, label)
    tf = {4 * HOUR: "4h", HOUR: "1h", DAY: "1d", 7 * DAY: "1w"}[iv]
    return render.summarize("abc", {"interval": tf, "model": "small"}, mk, future, sampled.tolist(), 1.2, "CPU")


@pytest.mark.parametrize("price, spread, places", [
    (81746.0, 500.0, 1), (251.3, 4.0, 2), (20.95, 0.6, 3), (0.42, 0.01, 4),
    (0.00001234, 4e-7, 8),            # four significant digits, however small the price
    (1.234e-7, 4e-9, 10), (3e-11, 1e-12, 14),
    (1.0845, 0.0011, 4),              # forex: the two ends of the band must not print the same
    (1.0001, 0.0002, 5),              # a stablecoin pair
    (100.0, 1e-9, 5),                 # a degenerate band adds three places at most
    (0.0, 0.0, 2), (float("nan"), 0.0, 2),
])
def test_decimal_places(price, spread, places):
    assert render.decimals(price, spread) == places


def test_tiny_prices_keep_their_digits_everywhere():
    r = result(price=1.234e-7)
    shown = [float(x) for x in re.findall(r"0\.0000\d+", render.caption(r, None, 4 * HOUR))]
    assert shown and all(abs(v / r["last"] - 1) < 0.5 for v in shown) and len({f"{v:.3e}" for v in shown}) >= 4
    html = page.build(r, "https://bot.test", 4 * HOUR)
    assert render.fmt(r["last"], r["dec"]) in html and f'"dec":{r["dec"]}' in html
    assert render.png(r, 4 * HOUR)[:8] == b"\x89PNG\r\n\x1a\n"


def test_forecast_end_is_the_close_of_the_last_candle():
    r = result(iv=4 * HOUR)                                   # last forecast candle opens 2026-04-21 20:00 + ...
    opens = pd.Timestamp(r["future"][-1], unit="s")
    assert render.until(r, 4 * HOUR) == (opens + pd.Timedelta(hours=4)).strftime("%d/%m %H:%M")
    daily = result(iv=DAY)
    assert render.until(daily, DAY) == "hết ngày " + pd.Timestamp(daily["future"][-1], unit="s").strftime("%d/%m/%Y")
    weekly = result(iv=7 * DAY)
    assert render.until(weekly, 7 * DAY).startswith("hết tuần bắt đầu ")
    assert f"→ {render.until(r, 4 * HOUR)} (UTC)" in render.caption(r, None, 4 * HOUR)


@pytest.mark.parametrize("values", [[101.0, 100.0, 99.0], [100.2, 100.0, 99.9], [100.0, 100.0, 100.0], [109.9, 109.8, 109.7],
                                    [90.3, 90.2, 90.1]])
def test_end_labels_never_sit_on_top_of_each_other(values):
    lo, hi, gap = 90.0, 110.0, 0.8
    ys = render._spread_labels(values, lo, hi, gap)
    assert ys[0] - ys[1] >= gap - 1e-9 and ys[1] - ys[2] >= gap - 1e-9 and lo - 1e-9 <= ys[2] and ys[0] <= hi + 1e-9
    if values[0] - values[1] >= gap and values[1] - values[2] >= gap:
        assert ys == values                                   # already apart: left where they belong


def test_a_long_title_is_fitted_next_to_the_verdict():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    renderer = fig.canvas.get_renderer()
    long = "OANDA:XAUUSD · Yahoo Finance GC=F (gold futures, standing in for XAUUSD) · D1 · thêm một đoạn rất dài nữa cho chắc"
    head = fig.text(0.035, 0.945, long, fontsize=17, fontweight="bold")
    render._fit(head, renderer, 900)
    assert head.get_window_extent(renderer).x1 <= 900 and head.get_fontsize() < 17
    tiny = fig.text(0.035, 0.5, long * 3, fontsize=17)
    render._fit(tiny, renderer, 400)
    assert tiny.get_window_extent(renderer).x1 <= 400 and tiny.get_text().endswith("…")
    short = fig.text(0.035, 0.3, "BTC/USDT perp · Binance · H4", fontsize=17)
    render._fit(short, renderer, 900)
    assert short.get_fontsize() == 17 and short.get_text() == "BTC/USDT perp · Binance · H4"
    plt.close(fig)
    r = result(label="OANDA:XAUUSD", source="Yahoo Finance GC=F (gold futures, standing in for XAUUSD)", iv=DAY)
    assert len(render.png(r, DAY)) > 10_000


def test_paths_below_zero_are_floored_and_reported():
    r = result()
    assert r["floored_pct"] == 0 and render.floored_note(r) is None
    fell = pd.DataFrame({"timestamps": pd.date_range("2026-01-01", periods=3, freq="1h"), "open": [4.0, 3.0, 2.0], "high": [4.0, 3.0, 2.0],
                         "low": [3.0, 2.0, 1.0], "close": [3.0, 2.0, 1.0], "volume": 1.0})
    mk = market.Market(fell, "x", "UTC", True, "X")
    future = pd.date_range("2026-01-01 03:00", periods=2, freq="1h")
    paths = [[0.9, -0.5], [0.8, 0.7], [1.2, 1.3], [1.1, 0.9]]
    r = render.summarize("abc", {"interval": "1h", "model": "small"}, mk, future, paths, 1.0, "CPU")
    assert r["floored_pct"] == 25.0 and r["paths_n"] == 4 and r["up_pct"] == 25.0
    assert min(r["p10"]) >= 0 and min(min(p) for p in r["sample_paths"]) == 0.0
    assert "25% paths" in render.floored_note(r) and "25% paths" in page.build({**r, "history": 3}, "https://bot.test", HOUR)


def test_usual_move_is_about_what_nine_in_ten_past_moves_stayed_under():
    steady = 100 * 1.01 ** np.arange(200)                      # +1% every candle: every six-candle move is the same
    assert render.usual_move(steady, 6) == 6.2                 # 1.01^6 - 1 = 6.15%: measured over every six-candle stretch
    assert render.usual_move(steady[:105], 6) == 2.4           # too few stretches: 1% x sqrt(6), from single candles
    rng = np.random.default_rng(3)
    walk = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500)))   # no trend: both estimates agree, about 1.645 x 1% x sqrt(6)
    assert 3.2 < render.usual_move(walk, 6) < 5.0 and 3.2 < render.usual_move(walk[:100], 6) < 5.0
    still = np.r_[np.full(150, 100.0), 150.0]                  # nine in ten moves were nothing: nothing to compare with
    assert render.usual_move(still, 1) is None and render.usual_move(still[:2], 1) is None
    peg = 1 + rng.normal(0, 2e-6, 500)                         # a stablecoin pair that moves 0.0002% a candle
    assert render.usual_move(peg, 6) is None


def test_a_forecast_no_market_like_this_one_makes_is_called_out_not_labelled_a_lean():
    import matplotlib.pyplot as plt

    r = result(drift=-0.15)                                    # paths lose about 60% in six candles of a 1%-a-candle market
    assert r["odd"] and r["verdict"] == "Dự báo bất thường" and r["leans"] == 0 and r["up_pct"] == 0
    assert 2 < r["usual_pct"] < 8                              # ~4%: 1.645 x 1% x sqrt(6)
    cap = render.caption(r, "https://bot.test/c/abc", 4 * HOUR)
    assert "⚠️ <b>Dự báo bất thường</b>" in cap and "Nghiêng" not in cap
    assert f"mã này hiếm khi đi quá ±{r['usual_pct']:.1f}% trong 6 nến" in cap and "đừng coi đây là tín hiệu" in cap
    html = page.build(r, "https://bot.test", 4 * HOUR)
    assert 'class="pill warn"' in html and 'class="alert">⚠️ Median' in html and 'content="Dự báo bất thường: median' in html
    for kw in ({"drift": -0.15}, {"drift": 0.15}, {"drift": -0.02, "steps": 60, "n": 400}):   # the note covers no candle and no forecast
        odd = result(**kw)
        fig = render.figure(odd, 4 * HOUR)
        renderer, ax = fig.canvas.get_renderer(), fig.axes[0]
        note = [t for t in fig.texts if "bất thường" in t.get_text() and "Median" in t.get_text()]
        assert odd["odd"] and len(note) == 1 and "đừng coi đây là tín hiệu" in note[0].get_text()
        box, plot = note[0].get_window_extent(renderer), ax.get_window_extent(renderer)
        assert box.y0 >= plot.y1 and box.x1 <= fig.bbox.width and not [t for t in ax.texts if "bất thường" in t.get_text()]
        heads = [t.get_window_extent(renderer) for t in fig.texts if t is not note[0] and t.get_window_extent(renderer).y0 > plot.y1]
        assert len(heads) == 4 and all(box.y1 <= h.y0 for h in heads)         # under the title, subtitle, verdict and share lines
        plt.close(fig)
    up = result(drift=0.15)
    assert up["odd"] and up["up_pct"] == 100 and "⚠️" in render.caption(up, None, 4 * HOUR)
    short = result(drift=-0.15, n=80)                          # 74 six-candle stretches: judged from its single candles
    assert short["odd"] and short["verdict"] == "Dự báo bất thường"
    quiet = result(drift=0.0005, vol=1e-6)                     # a market that does not move is not judged
    assert quiet["usual_pct"] is None and not quiet["odd"]
    absurd = result(drift=-0.1, vol=1e-6)                      # ... unless the forecast is a move it has plainly never made
    assert absurd["usual_pct"] is None and absurd["odd"] and absurd["leans"] == 0 and absurd["verdict"] == "Dự báo bất thường"
    note = render.odd_note(absurd)
    assert "gần như đứng yên" in note and "±" not in note and note in page.build(absurd, "https://bot.test", 4 * HOUR)
    assert "gần như đứng yên" in render.caption(absurd, None, 4 * HOUR) and render.png(absurd, 4 * HOUR)[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_warning_never_shows_the_same_number_for_the_forecast_and_for_the_usual_move():
    rng = np.random.default_rng(5)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    ts = pd.date_range("2026-03-02", periods=300, freq="4h")
    df = pd.DataFrame({"timestamps": ts, "open": close, "high": close, "low": close, "close": close, "volume": 1.0})
    mk = market.Market(df, "Binance", "UTC", True, "BTC/USDT perp")
    future = pd.date_range(ts[-1] + pd.Timedelta(hours=4), periods=6, freq="4h")
    u = render.usual_move(close, 6)
    at = lambda move: render.summarize("abc", {"interval": "4h", "model": "small"}, mk, future,
                                       [[close[-1] * (1 + move / 100)] * 6] * 4, 1.0, "CPU")
    assert u == round(u, 1) and 2 < u < 8
    assert not at(u + 0.004)["odd"] and not at(-u - 0.004)["odd"]        # would read "+4.10%" against "±4.1%"
    for r in (at(u + 0.02), at(-u - 0.02)):
        assert r["odd"] and f"{abs(r['p50'][-1] / r['last'] - 1) * 100:.2f}%" != f"{u:.1f}0%"
        assert f"±{u:.1f}% trong 6 nến" in render.odd_note(r)


def test_an_ordinary_forecast_keeps_its_label():
    r = result(drift=0.004)                                    # median about +2.4%, inside what this market does in six candles
    assert not r["odd"] and r["verdict"] == "Nghiêng TĂNG" and r["leans"] == 1 and render.odd_note(r) is None
    cap = render.caption(r, None, 4 * HOUR)
    assert "🟢 <b>Nghiêng TĂNG</b>" in cap and "bất thường" not in cap
    html = page.build(r, "https://bot.test", 4 * HOUR)
    assert 'class="pill up"' in html and "alert\">" not in html
    old = {k: v for k, v in r.items() if k not in ("odd", "usual_pct")}      # a result stored before this check existed
    assert "Nghiêng TĂNG" in render.caption(old, None, 4 * HOUR) and 'class="pill up"' in page.build(old, "https://bot.test", 4 * HOUR)
    assert render.png(old, 4 * HOUR)[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_longest_caption_fits_a_telegram_photo():
    r = result(drift=-0.15, label="OANDA:XAUUSD", source="Yahoo Finance GC=F (gold futures, standing in for XAUUSD)", iv=7 * DAY, price=1.234e-7)
    r["floored_pct"] = 0.2
    cap = render.caption(r, "https://meohocgioi--kronos-bot-web.us-east.modal.run/c/abcdefghijkl", 7 * DAY)
    assert "Dưới 1% paths" in cap and "bất thường" in cap
    assert len(re.sub(r"<[^>]+>", "", cap)) <= 1024            # Telegram's limit for a photo caption, counted after the markup


@pytest.mark.parametrize("kw", [
    {}, {"price": 3.653e-6, "label": "PEPE/USDT perp"},                  # eleven-character prices on the axis
    {"price": 1.234e-9, "drift": 0.2, "label": "BABYDOGE/USDT perp"},      # ... and an end label of forty characters
    {"price": 123456.7}, {"drift": -0.15, "iv": DAY}, {"steps": 1}, {"steps": 120},
    {"label": "OANDA:XAUUSD", "source": "Yahoo Finance GC=F (gold futures, standing in for XAUUSD)", "iv": DAY},
])
def test_nothing_written_on_the_chart_is_cut_off_at_its_edges(kw):
    import matplotlib.pyplot as plt

    fig = render.figure(result(**kw), kw.get("iv", 4 * HOUR))
    renderer, ax = fig.canvas.get_renderer(), fig.axes[0]
    (y0, y1), (x0, x1) = ax.get_ylim(), ax.get_xlim()
    ticks = [t for t in ax.get_yticklabels() if y0 <= t.get_position()[1] <= y1] + [t for t in ax.get_xticklabels() if x0 <= t.get_position()[0] <= x1]
    written = [t for t in [*fig.texts, *ax.texts, *ticks] if t.get_text().strip()]
    assert len(written) > 12
    for t in written:
        box = t.get_window_extent(renderer)
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width and box.y0 >= 0 and box.y1 <= fig.bbox.height, t.get_text()
    plt.close(fig)


def test_page_escapes_what_it_shows():
    r = result(label="<script>alert(1)</script>")
    html = page.build(r, "https://bot.test", 4 * HOUR)
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html


# ---------------------------------------------------------------- the reason given with an unusual forecast

def odd_result(model="base", last=44_000.0, mean=70_800.0, z=-2.0, median=54_000.0):
    return {"odd": True, "steps": 18, "usual_pct": 7.7, "last": last, "p50": [last, median], "dec": 1, "history": 494, "model": f"Kronos-{model}",
            "wmean": mean, "wz": z}


def test_an_unusual_forecast_names_the_distance_from_the_average_when_that_explains_it():
    lines = render.odd_lines(odd_result())
    assert len(lines) == 4 and "thấp hơn 38% so với mức trung bình (70,800.0) của 494 nến" in lines[2] and "small ít bị" in lines[3]
    assert len(render.odd_lines(odd_result(), cause=False)) == 2                      # the chart image keeps the short form
    assert len(render.odd_lines(odd_result(model="small"))) == 3                      # nothing to switch to
    assert "cao hơn 50%" in render.odd_lines(odd_result(last=90_000.0, mean=60_000.0, z=2.1, median=75_000.0))[2]
    # not the explanation: near the average, pointing away from it, or nothing known about the window
    assert len(render.odd_lines(odd_result(z=-0.8))) == 2
    assert len(render.odd_lines(odd_result(median=30_000.0))) == 2
    assert len(render.odd_lines({k: v for k, v in odd_result().items() if k not in ("wmean", "wz")})) == 2
    assert render.odd_lines({**odd_result(), "odd": False}) == [] and render.odd_cause({**odd_result(), "odd": False}) == []


def test_far_from_the_average_a_pull_back_toward_it_is_not_called_a_lean():
    base = {"last": 44_000.0, "p50": [44_000.0, 46_500.0], "dec": 1, "history": 494, "wmean": 70_800.0, "wz": -2.0, "leans": 1,
            "verdict": "Nghiêng TĂNG", "odd": False}
    r = dict(base)
    render.mark_far(r)
    assert (r["leans"], r["verdict"], r["far"]) == (0, "Không rõ hướng", True)
    assert "thấp hơn 38% so với mức trung bình (70,800.0) của 494 nến" in render.far_note(r) and "không ghi hướng" in render.far_note(r)
    for change in ({"wz": -1.2}, {"p50": [44_000.0, 42_000.0], "leans": -1, "verdict": "Nghiêng GIẢM"}, {"odd": True}, {"wz": None}):
        r = {**base, **change}                                  # near the average, pointing away from it, already marked odd, unknown
        render.mark_far(r)
        assert "far" not in r and r["verdict"] == {**base, **change}["verdict"] and render.far_note(r) is None
