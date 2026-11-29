"""Tests for Phase 2 — Chunking. Run: pytest tests/test_phase2.py -v"""

import json
from pathlib import Path

import pytest

from src.phase2_chunking.chunker import (
    HARD_LIMIT_WORDS, build_chunks, chunk_document, run, split_text,
)

FIXTURES = Path(__file__).parent / "fixtures" / "clean"
REQUIRED_META = {"chunk_id", "source_id", "scheme_name", "scheme_type", "chunk_type",
                 "field", "section", "url", "fetched_at", "word_count"}


@pytest.fixture(scope="module")
def docs():
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(FIXTURES.glob("*.json"))]


@pytest.fixture(scope="module")
def chunks(docs):
    return build_chunks(docs)


def test_fixtures_present(docs):
    assert len(docs) == 5


def test_no_chunk_too_long(chunks):
    assert all(len(c["text"].split()) <= HARD_LIMIT_WORDS for c in chunks)


def test_ids_unique(chunks):
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_ids_deterministic(docs):
    assert [c["id"] for c in build_chunks(docs)] == [c["id"] for c in build_chunks(docs)]


def test_metadata_complete_and_chroma_safe(chunks):
    for c in chunks:
        assert REQUIRED_META <= set(c["metadata"])
        assert c["metadata"]["url"].startswith("https://groww.in/")
        assert c["metadata"]["fetched_at"]
        for v in c["metadata"].values():
            assert isinstance(v, (str, int, float, bool)), f"bad meta type in {c['id']}"


def test_fact_chunk_contains_scheme_and_value(docs, chunks):
    mid = next(d for d in docs if d["id"] == "hdfc_mid_cap")
    fact = next(c for c in chunks if c["id"] == "hdfc_mid_cap::fact::exit_load")
    assert mid["name"] in fact["text"]
    assert mid["fields"]["exit_load"] in fact["text"]


def test_elss_has_lock_in_fact(chunks):
    assert any(c["id"] == "hdfc_elss::fact::lock_in" for c in chunks)


def test_empty_fields_skipped(chunks):
    # lock_in is null for non-ELSS schemes in the fixtures
    assert not any(c["id"] == "hdfc_mid_cap::fact::lock_in" for c in chunks)


def test_one_summary_per_source(chunks):
    summaries = [c for c in chunks if c["metadata"]["chunk_type"] == "summary"]
    assert len(summaries) == 5


def test_url_matches_source(docs, chunks):
    url_by_id = {d["id"]: d["url"] for d in docs}
    for c in chunks:
        assert c["metadata"]["url"] == url_by_id[c["metadata"]["source_id"]]


def test_split_text_overlap_and_limits():
    text = " ".join(f"Sentence number {i} has some words in it." for i in range(120))
    pieces = split_text(text, max_words=100, overlap=20)
    assert len(pieces) > 1
    assert all(len(p.split()) <= 100 for p in pieces)
    # overlap: end of one piece appears at the start of the next
    assert pieces[0].split()[-5:] == pieces[1].split()[15:20] or \
        set(pieces[0].split()[-20:]) & set(pieces[1].split()[:20])


def test_long_section_is_split():
    doc = {"id": "x", "name": "Test Fund", "type": "mid_cap", "url": "https://groww.in/x",
           "fetched_at": "2026-11-29", "fields": {},
           "sections": [{"heading": "About", "text": "word " * 900}]}
    secs = [c for c in chunk_document(doc) if c["metadata"]["chunk_type"] == "section"]
    assert len(secs) >= 5


def test_missing_url_raises():
    with pytest.raises(ValueError):
        chunk_document({"id": "x", "fields": {}, "sections": []})


def test_run_writes_jsonl(tmp_path):
    (tmp_path / "clean").mkdir()
    for p in FIXTURES.glob("*.json"):
        (tmp_path / "clean" / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    chunks = run(str(tmp_path), samples=0)
    out = tmp_path / "chunks" / "chunks.jsonl"
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(chunks)
    assert json.loads(lines[0])["metadata"]["chunk_id"]
