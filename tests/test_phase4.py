"""
Tests for Phase 4 — Retrieval. Run: pytest tests/test_phase4.py -v

Uses the offline bag-of-words embedder from test_phase3 so it runs without the
MiniLM download. Thresholds that depend on the real model are tuned in Phase 7.
"""

from pathlib import Path

import pytest

from src.phase2_chunking.chunker import run as run_chunker
from src.phase3_embedding import embedder
from src.phase4_retrieval.retriever import (
    Retriever, detect_field, detect_scheme, matched_schemes, scheme_url,
)
from tests.test_phase3 import fake_embed

FIXTURES = Path(__file__).parent / "fixtures" / "clean"
URL = {
    "hdfc_large_cap": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
    "hdfc_elss": "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
    "hdfc_mid_cap": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
    "hdfc_amc": "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
}


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p4")
    (tmp / "clean").mkdir()
    for p in FIXTURES.glob("*.json"):
        (tmp / "clean" / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    run_chunker(str(tmp), samples=0)
    embedder.run(str(tmp), embed_fn=fake_embed, model_label="fake-bow")
    # The bag-of-words stand-in over-scores filler words ("the", "s"), so the
    # test uses a stricter threshold. With real MiniLM the default is 0.35 —
    # tune MIN_SIMILARITY in Phase 7 against the golden set.
    return Retriever(embed_fn=fake_embed, data_dir=str(tmp), k=5, threshold=0.5)


# ---------- detection (no index needed) ---------- #

@pytest.mark.parametrize("q,sid", [
    ("Exit load of HDFC Large Cap?", "hdfc_large_cap"),
    ("What is the lock-in for tax saver?", "hdfc_elss"),
    ("ELSS lock in", "hdfc_elss"),
    ("Minimum SIP for HDFC Flexi Cap Fund?", "hdfc_flexi_cap"),
    ("expense ratio of hdfc midcap", "hdfc_mid_cap"),
    ("HDFC Mid Cap Fund Direct Growth benchmark", "hdfc_mid_cap"),
    ("How many schemes does HDFC Mutual Fund have?", "hdfc_amc"),
    ("HDFC Mutual Fund mid cap scheme riskometer", "hdfc_mid_cap"),   # scheme beats AMC
    ("Compare large cap and mid cap expense ratio", None),             # several schemes
    ("What is an expense ratio?", None),
])
def test_detect_scheme(q, sid):
    assert detect_scheme(q) == sid


def test_follow_up_uses_last_scheme():
    assert detect_scheme("and its benchmark?", last_scheme="hdfc_mid_cap") == "hdfc_mid_cap"
    assert detect_scheme("exit load?", last_scheme="hdfc_elss") == "hdfc_elss"      # short
    assert detect_scheme("what about large cap?", last_scheme="hdfc_elss") == "hdfc_large_cap"


def test_no_follow_up_for_long_unrelated_question():
    q = "Can you explain what a mutual fund riskometer means in general terms please"
    assert detect_scheme(q, last_scheme="hdfc_elss") is None


@pytest.mark.parametrize("q,fld", [
    ("Expense ratio of mid cap?", "expense_ratio"),
    ("What's the TER?", "expense_ratio"),
    ("exit load on large cap", "exit_load"),
    ("ELSS lock-in?", "lock_in"),
    ("Minimum SIP amount?", "min_sip"),
    ("minimum lump sum?", "min_lumpsum"),
    ("riskometer of flexi cap", "riskometer"),
    ("What is the benchmark index?", "benchmark"),
    ("who is the fund manager", "fund_manager"),
    ("Tell me about the fund", None),
])
def test_detect_field(q, fld):
    assert detect_field(q) == fld


def test_scheme_url_fallback_to_amc():
    assert scheme_url("hdfc_mid_cap") == URL["hdfc_mid_cap"]
    assert scheme_url(None) == URL["hdfc_amc"]
    assert scheme_url("unknown") == URL["hdfc_amc"]


def test_matched_schemes_multiple():
    assert set(matched_schemes("large cap vs mid cap")) == {"hdfc_large_cap", "hdfc_mid_cap"}


# ---------- search (with index) ---------- #

def test_exit_load_large_cap(retriever):
    r = retriever.search("Exit load of HDFC Large Cap?")
    assert r.found
    assert r.chunks[0]["id"] == "hdfc_large_cap::fact::exit_load"
    assert r.citation_url == URL["hdfc_large_cap"]
    assert r.citation_title == "HDFC Large Cap Fund Direct Growth"
    assert r.last_updated == "2026-11-29"


def test_lock_in_tax_saver(retriever):
    r = retriever.search("What is the lock-in for tax saver?")
    assert r.found and r.citation_url == URL["hdfc_elss"]
    assert r.chunks[0]["id"] == "hdfc_elss::fact::lock_in"


def test_follow_up_benchmark(retriever):
    r = retriever.search("and its benchmark?", last_scheme="hdfc_mid_cap")
    assert r.found
    assert r.chunks[0]["id"] == "hdfc_mid_cap::fact::benchmark"
    assert r.citation_url == URL["hdfc_mid_cap"]


def test_scheme_filter_applied(retriever):
    r = retriever.search("expense ratio of HDFC Mid Cap")
    assert all(c["metadata"]["source_id"] == "hdfc_mid_cap" for c in r.chunks)


def test_boost_fetches_fact_outside_top_k(retriever):
    # even if the fact wasn't in the raw top-k, the boost fetches it by id
    r = retriever.search("HDFC Large Cap stamp duty")   # stamp_duty is null in fixtures
    assert not any(c["id"].endswith("::stamp_duty") for c in r.chunks)
    r = retriever.search("HDFC Large Cap AUM")
    assert r.chunks[0]["id"] == "hdfc_large_cap::fact::aum"


def test_citation_is_always_corpus_url(retriever):
    for q in ["Exit load of HDFC Large Cap?", "ELSS lock-in", "AMC overview of HDFC Mutual Fund",
              "riskometer flexi cap", "minimum sip mid cap"]:
        r = retriever.search(q)
        if r.found:
            assert r.citation_url in {s for s in URL.values()} | {
                "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth"}


def test_unrelated_question_not_found(retriever):
    r = retriever.search("What's the weather today?")
    assert not r.found
    assert r.citation_url is None


def test_empty_question(retriever):
    assert not retriever.search("   ").found
