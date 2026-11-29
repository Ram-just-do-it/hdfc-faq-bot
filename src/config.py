"""Shared config: loads .env and config/sources.yaml (Phase 0)."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

SOURCES_FILE = Path(os.getenv("SOURCES_FILE") or ROOT / "config" / "sources.yaml")


def load_sources(path: Path | str | None = None) -> list[dict]:
    p = Path(path or SOURCES_FILE)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    sources = data.get("sources", []) if isinstance(data, dict) else data
    for s in sources:
        for key in ("id", "name", "type", "url"):
            if not s.get(key):
                raise ValueError(f"{p}: source is missing '{key}': {s}")
    return sources


def data_dir() -> Path:
    return Path(os.getenv("DATA_DIR") or "data")


SOURCES = load_sources() if SOURCES_FILE.exists() else []
ALLOWED_URLS = frozenset(s["url"] for s in SOURCES)
