"""Telegram rich messages (Bot API "Rich HTML style"): small builders for the HTML the bot sends.

Standard library only, so the web endpoint can use it without loading the worker's libraries.
"""
from __future__ import annotations

import html
import re

LIMIT = 32000  # Telegram allows 32768 characters of rich text


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def p(text: str) -> str:
    """Plain text as paragraphs: a blank line starts a new paragraph, a single newline a new line."""
    parts = [x.strip("\n") for x in re.split(r"\n\s*\n", str(text)) if x.strip()]
    return "".join(f"<p>{esc(x).replace(chr(10), '<br>')}</p>" for x in parts) or "<p>…</p>"


def button(text: str, data: str | None = None, url: str | None = None, style: str | None = None) -> str:
    """A callback button (data) or a link button (url). Callback data is limited to 64 bytes by Telegram."""
    look = f' style="{style}"' if style else ""
    if url:
        return f'<tg-button type="url"{look} url="{esc(url)}">{esc(text)}</tg-button>'
    return f'<tg-button type="callback_data"{look} data="{esc(data)}">{esc(text)}</tg-button>'


def row(buttons: list[str], align: str | None = None) -> str:
    """One row of buttons; Telegram shows at most eight in a row."""
    if not buttons:
        return ""
    return f"<tg-button-row{f' align={chr(34)}{align}{chr(34)}' if align else ''}>{''.join(buttons[:8])}</tg-button-row>"


def table(rows: list[tuple], head: tuple | None = None) -> str:
    """rows of already-escaped cells; every cell after the first is right-aligned (they hold the numbers)."""
    def tr(cells, tag):
        return "<tr>" + "".join(f"<{tag}{' align=' + chr(34) + 'right' + chr(34) if i else ''}>{c}</{tag}>" for i, c in enumerate(cells)) + "</tr>"

    return "<table bordered striped compact>" + (tr(head, "th") if head else "") + "".join(tr(r, "td") for r in rows) + "</table>"


def ul(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


_BREAK = re.compile(r"<br\s*/?>|</(?:p|h[1-6]|tr|li|blockquote|footer|summary|table|details|ul|ol|pre)>", re.I)


def plain(rich_html: str) -> str:
    """The same message as plain text, without its buttons: for a client or a server that refuses the rich form."""
    s = re.sub(r"<tg-button-row.*?</tg-button-row>", "", rich_html, flags=re.S)
    s = re.sub(r"<img[^>]*>", "", s)
    s = re.sub(r"<li>", "• ", s)
    s = re.sub(r"</t[dh]>\s*(?=<t[dh])", ": ", s)
    s = _BREAK.sub("\n", s)
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line.strip() for line in s.splitlines())).strip()


def labels(rich_html: str) -> list[str]:
    """The texts of all buttons in a message, in order."""
    return [html.unescape(t) for t in re.findall(r"<tg-button(?:\s[^>]*)?>(.*?)</tg-button>", rich_html, flags=re.S)]
