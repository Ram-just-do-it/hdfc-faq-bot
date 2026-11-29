"""
Guardrail 3 — Output validator.

  - strips <think> blocks, URLs and any "Source:" lines the LLM adds
  - keeps at most 3 sentences
  - detects NOT_FOUND and advice / performance language
  - formats the final answer with ONE source link + "Last updated from sources: <date>"
"""

from __future__ import annotations

import re
from datetime import date, datetime

MAX_SENTENCES = 3

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_SOURCE_LINE = re.compile(r"^\s*(sources?|citation|reference|last updated)[^\n]*$", re.I | re.M)
_MD = re.compile(r"[*_`#>]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z₹\"'(])")

BANNED_RX = re.compile(
    r"\b(i\s+(would\s+)?recommend|we\s+recommend|you\s+should|you\s+must\s+invest|"
    r"good\s+(investment|choice|option|fund)|best\s+fund|great\s+fund|worth\s+investing|"
    r"will\s+give|expected\s+returns?|guarantee\w*|assured\s+returns?|safe\s+bet|"
    r"(is|are)\s+(ideal|suitable)\s+for\s+you)\b", re.I)


def strip_think(text: str) -> str:
    text = _THINK.sub("", text or "")
    # unterminated <think> (model cut off) -> drop everything up to the last </think> or all
    if "<think>" in text.lower():
        text = text.split("</think>")[-1] if "</think>" in text else ""
    return text


def clean(text: str) -> str:
    text = strip_think(text)
    text = _SOURCE_LINE.sub("", text)
    text = _MD.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Remove URLs. A sentence that only existed to carry a link ("See … for more.")
    # is dropped entirely once its URL is gone.
    kept = []
    for sent in split_sentences(text):
        if _URL.search(sent):
            sent = _URL.sub("", sent)
            sent = re.sub(r"\(\s*\)|\[\s*\]", "", sent)
            sent = re.sub(r"\s+([.,!?])", r"\1", sent)
            if len(re.findall(r"\w+", sent)) <= 6:
                continue
        kept.append(re.sub(r"\s+", " ", sent).strip())
    return " ".join(s for s in kept if s)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def limit_sentences(text: str, n: int = MAX_SENTENCES) -> str:
    return " ".join(split_sentences(text)[:n])


def is_not_found(text: str) -> bool:
    t = (text or "").strip()
    return not t or "NOT_FOUND" in t.upper().replace(" ", "_")


def has_banned_language(text: str) -> bool:
    return bool(BANNED_RX.search(text or ""))


def format_date(iso: str | None) -> str | None:
    """'2026-11-29' -> '29 Nov 2026'."""
    if not iso:
        return None
    try:
        d = datetime.fromisoformat(iso[:10]).date()
    except ValueError:
        return iso
    return f"{d.day} {d.strftime('%b %Y')}"


def compose(answer: str, source_title: str | None, source_url: str | None,
            last_updated: str | None) -> str:
    """Full plain-text answer (for CLI / eval). The UI renders these parts separately."""
    parts = [answer.strip()]
    if source_url:
        parts.append(f"Source: {source_title} — {source_url}" if source_title else f"Source: {source_url}")
    if last_updated:
        parts.append(f"Last updated from sources: {last_updated}")
    return "\n".join([parts[0], ""] + parts[1:]) if len(parts) > 1 else parts[0]


def today_str() -> str:
    return format_date(date.today().isoformat())
