"""The owner's own defaults for a forecast (/setting): what a message means when it does not say.

Stored in the bot's state file under "settings"; only values that differ from DEFAULTS are kept.
Standard library only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import rich

INTERVALS = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d", "1w"]  # the same list as parse.INTERVALS
TF = {"1m": "M1", "3m": "M3", "5m": "M5", "15m": "M15", "30m": "M30", "1h": "H1", "2h": "H2", "4h": "H4", "6h": "H6",
      "12h": "H12", "1d": "D1", "1w": "W1"}
EXCHANGES = {"auto": "Tự động", "binance": "Binance", "okx": "OKX", "bybit": "Bybit"}
MAX_PATHS, MAX_STEPS = 1000, 200
MIN_HISTORY, MAX_HISTORY = 64, 512

DEFAULTS = {"model": "small", "paths": 500, "steps": 6, "interval": "4h", "market": "perp", "exchange": "auto",
            "temp": 1.0, "top_p": 0.9, "top_k": 0, "history": 0}


class SettingError(Exception):
    """A value that cannot be used; the text is shown to the user."""


def _number(text: str) -> float:
    try:
        return float(text.replace(",", "."))
    except ValueError:
        raise SettingError(f"“{text[:30]}” không phải là số.")


def _whole(lo: int, hi: int, what: str, zero: str | None = None) -> Callable[[str], int]:
    def read(text: str) -> int:
        if zero and text.lower() in ("0", "off", "tắt", "tat", "max", "tối đa", "toi da", "toida", "auto"):
            return 0
        x = _number(text)
        if x != int(x) or not lo <= x <= hi:
            raise SettingError(f"{what} phải là số nguyên từ {lo} đến {hi}" + (f", hoặc 0 để {zero}." if zero else "."))
        return int(x)
    return read


def _real(lo: float, hi: float, what: str) -> Callable[[str], float]:
    def read(text: str) -> float:
        x = round(_number(text), 2)
        if not lo <= x <= hi:
            raise SettingError(f"{what} phải từ {lo:g} đến {hi:g}.")
        return x
    return read


def _choice(options: dict, what: str) -> Callable[[str], str]:
    def read(text: str) -> str:
        t = text.lower()
        for value, names in options.items():
            if t == value or t in names:
                return value
        raise SettingError(f"{what} phải là một trong: {', '.join(options)}.")
    return read


def _interval(text: str) -> str:
    t = text.lower()
    flipped = t[1:] + t[0] if t[:1] in "mhdw" and t[1:].isdigit() else t  # H4 -> 4h
    for cand in (t, flipped):
        if cand in INTERVALS:
            return cand
    raise SettingError("Khung nến phải là một trong: " + ", ".join(TF.values()) + ".")


@dataclass(frozen=True)
class Spec:
    key: str
    label: str                 # shown in the table
    names: tuple               # what the owner may type after /setting
    read: Callable             # text -> value, raises SettingError
    show: Callable             # value -> text
    choices: tuple             # values offered as buttons
    note: str                  # one line under the buttons


SPECS = [
    Spec("model", "Model", ("model", "mohinh"),
         _choice({"mini": (), "small": (), "base": ()}, "Model"), str, ("mini", "small", "base"),
         "mini nhanh nhất và nhìn được lịch sử dài hơn; base lớn nhất, chậm hơn khoảng 4 lần."),
    Spec("paths", "Số paths", ("paths", "path", "duong"),
         _whole(4, MAX_PATHS, "Số paths"), str, (100, 200, 500, 1000),
         "Số đường giá Kronos vẽ cho mỗi dự báo. Nhiều hơn thì các con số ổn định hơn, không chính xác hơn."),
    Spec("steps", "Số nến dự báo", ("steps", "nen", "candles", "sonen"),
         _whole(1, MAX_STEPS, "Số nến dự báo"), str, (6, 12, 24, 30, 60),
         "Dự báo bao nhiêu nến tới khi tin nhắn không ghi."),
    Spec("interval", "Khung nến", ("interval", "tf", "khung", "timeframe"),
         _interval, lambda v: TF.get(v, v), ("15m", "1h", "4h", "1d", "1w"),
         "Khung nến dùng khi tin nhắn không ghi. Khung khác: /setting khung M30"),
    Spec("market", "Thị trường crypto", ("market", "thitruong", "loai"),
         _choice({"perp": ("perps", "futures", "future", "swap"), "spot": ()}, "Thị trường"), str, ("perp", "spot"),
         "Loại thị trường cho cặp USDT/USDC khi tin nhắn không ghi perp hay spot."),
    Spec("exchange", "Sàn crypto", ("exchange", "san"),
         _choice({"auto": ("tudong", "tự động", "0"), "binance": (), "okx": ("okex",), "bybit": ()}, "Sàn"),
         lambda v: EXCHANGES.get(v, v), ("auto", "binance", "okx", "bybit"),
         "Sàn lấy dữ liệu khi tin nhắn không ghi. Tự động: Binance → OKX → Bybit, sàn nào có thì dùng."),
    Spec("temp", "Temperature (T)", ("t", "temp", "temperature", "nhietdo"),
         _real(0.1, 2.0, "Temperature"), lambda v: f"{v:g}", (0.6, 0.8, 1.0, 1.2),
         "Độ ngẫu nhiên khi Kronos chọn nến tiếp theo. Thấp: các path giống nhau hơn, dải hẹp hơn. Kronos gốc dùng 1."),
    Spec("top_p", "Top-p", ("top_p", "topp", "p"),
         _real(0.1, 1.0, "Top-p"), lambda v: f"{v:g}", (0.8, 0.9, 0.95, 1.0),
         "Chỉ chọn trong nhóm khả năng cao nhất cộng lại bằng mức này. 1 = không cắt. Kronos gốc dùng 0.9."),
    Spec("top_k", "Top-k", ("top_k", "topk", "k"),
         _whole(1, 1024, "Top-k", zero="tắt"), lambda v: str(v) if v else "tắt", (0, 20, 50, 100),
         "Chỉ chọn trong k khả năng cao nhất. Tắt = không giới hạn (như Kronos gốc). Khi bật Top-k, Kronos bỏ qua Top-p."),
    Spec("history", "Số nến lịch sử", ("history", "lichsu", "lookback", "context"),
         _whole(MIN_HISTORY, MAX_HISTORY, "Số nến lịch sử", zero="dùng tối đa"), lambda v: str(v) if v else "tối đa",
         (0, 384, 256, 128),
         "Kronos nhìn bao nhiêu nến gần nhất (tối đa khoảng 500). Kết quả có thể đổi nhiều khi đổi số này."),
]
BY_KEY = {s.key: s for s in SPECS}
BY_NAME = {n: s for s in SPECS for n in (s.key, *s.names)}


def load(state: dict) -> dict:
    """The settings in force: DEFAULTS, overridden by whatever valid values the state holds."""
    out = dict(DEFAULTS)
    stored = state.get("settings") if isinstance(state, dict) else None
    for key, value in (stored.items() if isinstance(stored, dict) else ()):
        spec = BY_KEY.get(key)
        if spec:
            try:
                out[key] = spec.read(str(value))
            except SettingError:
                pass  # a value from an older version that no longer fits: the default applies
    return out


def changed(settings: dict) -> dict:
    return {k: v for k, v in settings.items() if k in DEFAULTS and v != DEFAULTS[k]}


def set_value(settings: dict, name: str, text: str) -> tuple[dict, Spec]:
    """A copy of the settings with one value replaced. name is what the owner typed or a key from a button."""
    spec = BY_NAME.get(name.lower().replace("-", "_"))
    if not spec:
        raise SettingError(f"Không có thông số “{name[:30]}”. Các thông số: " + ", ".join(s.names[0] for s in SPECS) + ".")
    return {**settings, spec.key: spec.read(text.strip())}, spec


def summary(settings: dict) -> str:
    """One line for /help: the defaults a message gets."""
    s = settings
    ex = "Binance → OKX → Bybit" if s["exchange"] == "auto" else EXCHANGES[s["exchange"]] + " trước"
    return (f"{s['market']} · nến {TF[s['interval']]} · {s['steps']} nến tới · {s['paths']} paths · model {s['model']} · sàn {ex}")


def view(settings: dict, note: str | None = None) -> str:
    """The /setting message: current values, then one row of buttons per setting."""
    out = ["<h3>⚙️ Cài đặt Kronos</h3>"]
    if note:
        out.append(f"<p>{rich.esc(note)}</p>")
    out.append("<p>Đây là giá trị mặc định cho mọi dự báo. Thứ gì ghi trong tin nhắn (ví dụ <code>btc d1 300 base</code>) vẫn được ưu tiên.</p>")
    out.append(rich.table([(rich.esc(s.label), f"<b>{rich.esc(s.show(settings[s.key]))}</b>" + ("" if settings[s.key] == DEFAULTS[s.key] else " ✎"))
                           for s in SPECS], head=("Thông số", "Đang dùng")))
    for s in SPECS:
        out.append(f"<p><b>{rich.esc(s.label)}</b><br>{rich.esc(s.note)}</p>")
        out.append(rich.row([rich.button(("✓ " if settings[s.key] == c else "") + s.show(c), data=f"set:{s.key}:{c}",
                                         style="primary" if settings[s.key] == c else None) for c in s.choices]))
    out.append("<p>Giá trị khác thì gõ, ví dụ: <code>/setting paths 300</code> · <code>/setting t 0.8</code> · "
               "<code>/setting nen 18</code> · <code>/setting lichsu 300</code></p>")
    out.append(rich.row([rich.button("↺ Về mặc định", data="set:reset", style="danger"), rich.button("❓ Hướng dẫn", data="cmd:help")]))
    out.append("<footer>✎ = bạn đã đổi so với mặc định. Temperature, Top-p, Top-k và số nến lịch sử thay đổi cách Kronos lấy mẫu; "
               "các kiểm tra độ tin cậy của bot được làm với giá trị mặc định.</footer>")
    return "".join(out)
