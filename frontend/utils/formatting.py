"""Formatting helpers for UI display."""

from __future__ import annotations

from typing import Any, Optional


def format_score(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def format_optional_int(value: Any) -> str:
    if value is None or value == "":
        return "N/A"
    try:
        return str(int(value))
    except Exception:
        return str(value)


def short_text(text: str, limit: int = 280) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def format_latency(ms: Optional[float]) -> str:
    if ms is None:
        return "N/A"
    try:
        return f"{float(ms):.0f} ms"
    except Exception:
        return "N/A"


def format_bool(value: Any) -> str:
    return "Yes" if bool(value) else "No"
