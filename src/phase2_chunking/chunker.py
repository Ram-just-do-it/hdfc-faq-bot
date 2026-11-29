"""
Phase 2 — CHUNKING
==================

Input : <DATA_DIR>/clean/*.json      (written by Phase 1 — Loading)
Output: <DATA_DIR>/chunks/chunks.jsonl

Strategy: structure-aware hybrid chunking
  1. Fact chunks    – one per non-empty field (expense ratio, exit load, ...),
                      written as a sentence that includes the scheme name + synonyms.
  2. Section chunks – each page section split into <=150-word pieces with a
                      30-word overlap, prefixed with "<Scheme> — <Heading>: ".
  3. Summary chunk  – one per source: key facts in a single line.

Every chunk carries metadata (source_id, scheme_name, url, fetched_at, ...)
so later phases can filter by scheme and cite the exact source page.

Run:
    python -m src.phase2_chunking.chunker
    python -m src.phase2_chunking.chunker --data-dir store --samples 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #

MAX_WORDS = 150          # MiniLM's limit is 256 tokens (~1.3 tokens/word); 150 words is safe
OVERLAP_WORDS = 30
HARD_LIMIT_WORDS = 170   # absolute ceiling for any chunk (prefix included)
MIN_WORDS = 5            # drop tiny/noisy chunks

# Human-readable label + synonyms for each field. Synonyms help the embedder
# match how users actually phrase questions.
FIELD_LABELS: dict[str, tuple[str, str]] = {
    # scheme fields
    "expense_ratio":        ("Expense ratio", "also called TER / total expense ratio / annual fee"),
    "exit_load":            ("Exit load", "charge on redemption / withdrawal fee"),
    "min_sip":              ("Minimum SIP amount", "minimum monthly SIP investment"),
    "min_lumpsum":          ("Minimum lump sum investment", "minimum one-time investment"),
    "lock_in":              ("Lock-in period", "lock in / minimum holding period"),
    "riskometer":           ("Riskometer", "risk level / risk rating"),
    "benchmark":            ("Benchmark", "benchmark index"),
    "fund_manager":         ("Fund manager", "managed by / fund managers"),
    "aum":                  ("AUM", "assets under management / fund size"),
    "launch_date":          ("Launch date", "inception date / start date"),
    "nav_date":             ("NAV date", "NAV as of"),
    "fund_category":        ("Fund category", "category / scheme type"),
    "investment_objective": ("Investment objective", "fund objective / aim of the scheme"),
    "stamp_duty":           ("Stamp duty", "stamp duty on investment"),
    "tax_implication":      ("Tax implication", "taxation / capital gains tax"),
    # AMC fields
    "amc_name":             ("AMC name", "asset management company"),
    "total_schemes":        ("Number of schemes", "total funds offered"),
    "ceo":                  ("CEO", "chief executive officer"),
    "cio":                  ("CIO", "chief investment officer"),
    "about":                ("About", "overview / about the AMC"),
}

# Fields used in the one-line summary chunk (in this order)
SUMMARY_FIELDS = [
    "fund_category", "riskometer", "benchmark", "expense_ratio",
    "exit_load", "min_sip", "lock_in", "aum",
]
AMC_SUMMARY_FIELDS = ["amc_name", "total_schemes", "aum", "ceo", "cio"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _clean(text) -> str:
    """Collapse whitespace; return '' for None / non-strings."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return re.sub(r"\s+", " ", text).strip()


def _words(text: str) -> list[str]:
    return text.split()


def _word_count(text: str) -> int:
    return len(_words(text))


def _slug(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:max_len] or "section"


def _short_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:8]


def _sentences(text: str) -> list[str]:
    """Light sentence splitter (good enough for scheme-page prose)."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9₹(])", text)
    return [p.strip() for p in parts if p.strip()]


def split_text(text: str, max_words: int = MAX_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """
    Recursive-style splitter: paragraph -> sentence -> word.

    Packs whole sentences into pieces of <= max_words. Consecutive pieces share
    ~`overlap` words of trailing context. A single sentence longer than
    max_words is cut by words.
    """
    text = _clean(text)
    if not text:
        return []
    if _word_count(text) <= max_words:
        return [text]

    # Break into sentence-sized units; cut any oversized sentence by words
    units: list[str] = []
    for sent in _sentences(text):
        w = _words(sent)
        if len(w) <= max_words:
            units.append(sent)
        else:
            step = max_words - overlap
            for i in range(0, len(w), step):
                units.append(" ".join(w[i:i + max_words]))
                if i + max_words >= len(w):
                    break

    pieces: list[str] = []
    current: list[str] = []
    for unit in units:
        candidate = current + _words(unit)
        if current and len(candidate) > max_words:
            pieces.append(" ".join(current))
            tail = current[-overlap:] if overlap else []
            current = tail + _words(unit)
            # if the overlap tail + unit is still too long, drop the tail
            if len(current) > max_words:
                current = _words(unit)
        else:
            current = candidate
    if current:
        pieces.append(" ".join(current))
    return pieces


def _base_meta(doc: dict) -> dict:
    """Metadata shared by every chunk of a document. Chroma needs str/int/float/bool."""
    return {
        "source_id":   doc["id"],
        "scheme_name": doc.get("name", ""),
        "scheme_type": doc.get("type", ""),
        "url":         doc["url"],
        "fetched_at":  doc.get("fetched_at", ""),
    }


def _make_chunk(doc: dict, chunk_id: str, text: str, chunk_type: str,
                field: str = "", section: str = "") -> dict:
    meta = _base_meta(doc)
    meta.update({
        "chunk_id":   chunk_id,
        "chunk_type": chunk_type,
        "field":      field or "",
        "section":    section or "",
    })
    return {"id": chunk_id, "text": text, "metadata": meta}


# --------------------------------------------------------------------------- #
# Chunk builders
# --------------------------------------------------------------------------- #

def make_fact_chunks(doc: dict) -> list[dict]:
    """One chunk per non-empty field."""
    chunks = []
    name = doc.get("name", doc["id"])
    for field, raw_value in (doc.get("fields") or {}).items():
        value = _clean(raw_value)
        if not value:
            continue
        label, synonyms = FIELD_LABELS.get(field, (field.replace("_", " ").capitalize(), ""))
        syn = f" ({label}: {synonyms})" if synonyms else ""
        text = f"{name} — {label}: {value}.{syn}"
        text = re.sub(r"\.\.+", ".", text)  # avoid double periods if value ends with '.'
        # Long free-text fields (e.g. objective/about) are split like sections
        if _word_count(text) > HARD_LIMIT_WORDS:
            prefix = f"{name} — {label}: "
            budget = MAX_WORDS - _word_count(prefix)
            for i, piece in enumerate(split_text(value, max_words=budget)):
                chunks.append(_make_chunk(
                    doc, f"{doc['id']}::fact::{field}::{i}", prefix + piece, "fact", field=field))
        else:
            chunks.append(_make_chunk(doc, f"{doc['id']}::fact::{field}", text, "fact", field=field))
    return chunks


def make_section_chunks(doc: dict) -> list[dict]:
    """Split each page section into <=200-word overlapping pieces."""
    chunks = []
    name = doc.get("name", doc["id"])
    seen_slugs: Counter = Counter()
    for sec in doc.get("sections") or []:
        heading = _clean(sec.get("heading")) or "Details"
        body = _clean(sec.get("text"))
        if not body:
            continue
        slug = _slug(heading)
        seen_slugs[slug] += 1
        if seen_slugs[slug] > 1:                    # repeated headings stay unique
            slug = f"{slug}_{seen_slugs[slug]}"
        prefix = f"{name} — {heading}: "
        budget = max(MAX_WORDS - _word_count(prefix), 50)
        for i, piece in enumerate(split_text(body, max_words=budget)):
            chunks.append(_make_chunk(
                doc, f"{doc['id']}::section::{slug}::{i}", prefix + piece, "section", section=heading))
    return chunks


def make_summary_chunk(doc: dict) -> list[dict]:
    """One line with the key facts, for broad questions ("tell me about X")."""
    fields = doc.get("fields") or {}
    keys = AMC_SUMMARY_FIELDS if doc.get("type") == "amc_overview" else SUMMARY_FIELDS
    parts = []
    for k in keys:
        v = _clean(fields.get(k))
        if v:
            parts.append(f"{FIELD_LABELS.get(k, (k, ''))[0]}: {v}")
    if not parts:
        return []
    name = doc.get("name", doc["id"])
    text = f"{name} — Summary. " + "; ".join(parts) + "."
    return [_make_chunk(doc, f"{doc['id']}::summary", text, "summary")]


def chunk_document(doc: dict) -> list[dict]:
    for key in ("id", "url"):
        if not doc.get(key):
            raise ValueError(f"Clean document is missing required key '{key}'")
    return make_summary_chunk(doc) + make_fact_chunks(doc) + make_section_chunks(doc)


def finalize(chunks: list[dict]) -> list[dict]:
    """Drop tiny chunks, de-duplicate identical text, enforce unique ids & size."""
    out, seen_text, seen_ids = [], set(), set()
    for c in chunks:
        text = _clean(c["text"])
        if _word_count(text) < MIN_WORDS:
            continue
        key = (c["metadata"]["source_id"], text.lower())
        if key in seen_text:
            continue
        seen_text.add(key)
        if _word_count(text) > HARD_LIMIT_WORDS:           # safety net
            text = " ".join(_words(text)[:HARD_LIMIT_WORDS])
        cid = c["id"]
        if cid in seen_ids:                                 # deterministic tie-break
            cid = f"{cid}::{_short_hash(text)}"
            c["metadata"]["chunk_id"] = cid
        seen_ids.add(cid)
        c["id"], c["text"] = cid, text
        c["metadata"]["word_count"] = _word_count(text)
        out.append(c)
    return out


# --------------------------------------------------------------------------- #
# I/O + CLI
# --------------------------------------------------------------------------- #

def load_clean_docs(clean_dir: Path) -> list[dict]:
    files = sorted(clean_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(
            f"No clean JSON files in {clean_dir}. Run Phase 1 (Loading) first.")
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def build_chunks(docs: list[dict]) -> list[dict]:
    all_chunks: list[dict] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc))
    return finalize(all_chunks)


def write_jsonl(chunks: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def print_stats(chunks: list[dict], samples: int = 3) -> None:
    by_source = Counter(c["metadata"]["source_id"] for c in chunks)
    by_type = Counter(c["metadata"]["chunk_type"] for c in chunks)
    words = [c["metadata"]["word_count"] for c in chunks]

    print(f"\nTotal chunks: {len(chunks)}")
    print(f"Words per chunk: min {min(words)}, avg {sum(words)//len(words)}, max {max(words)}")
    print("\nBy type:   " + ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())))
    print("\nBy source:")
    for sid, n in sorted(by_source.items()):
        t = Counter(c["metadata"]["chunk_type"] for c in chunks if c["metadata"]["source_id"] == sid)
        print(f"  {sid:<18} {n:>4}  (summary {t['summary']}, fact {t['fact']}, section {t['section']})")

    if samples:
        print(f"\n{samples} sample chunks:")
        rng = random.Random(42)
        for c in rng.sample(chunks, min(samples, len(chunks))):
            print(f"  [{c['id']}]\n    {c['text'][:220]}{'…' if len(c['text']) > 220 else ''}")


def run(data_dir: str | None = None, samples: int = 3) -> list[dict]:
    data_dir = Path(data_dir or os.getenv("DATA_DIR", "data"))
    docs = load_clean_docs(data_dir / "clean")
    chunks = build_chunks(docs)
    out_path = data_dir / "chunks" / "chunks.jsonl"
    write_jsonl(chunks, out_path)
    print(f"Loaded {len(docs)} clean docs from {data_dir / 'clean'}")
    print_stats(chunks, samples)
    print(f"\nWrote {out_path}")
    return chunks


def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    p = argparse.ArgumentParser(description="Phase 2 — Chunking")
    p.add_argument("--data-dir", default=None, help="Defaults to $DATA_DIR or 'data'")
    p.add_argument("--samples", type=int, default=3, help="Sample chunks to print")
    args = p.parse_args()
    run(args.data_dir, args.samples)


if __name__ == "__main__":
    main()
