"""
Tests for Phase 1 — Loading. Run: pytest tests/test_phase1.py -v

Network is never used: fetch() is replaced with a stub that serves synthetic
HTML fixtures (tests/fixtures/html, marked TEST FIXTURE — not real data).
"""

import json
from pathlib import Path

import pytest

from src.config import load_sources
from src.phase1_loading import loader

HTML = Path(__file__).parent / "fixtures" / "html"
SOURCES = load_sources()
BY_ID = {s["id"]: s for s in SOURCES}

PAGE_FOR = {                      # which fixture each corpus URL returns
    "hdfc_amc": "amc.html",
    "hdfc_large_cap": "scheme_text.html",
    "hdfc_flexi_cap": "scheme_text.html",
    "hdfc_mid_cap": "scheme_text.html",
    "hdfc_elss": "scheme_json.html",
}


@pytest.fixture()
def stub_fetch(monkeypatch):
    requested = []
    url_to_file = {BY_ID[i]["url"]: HTML / f for i, f in PAGE_FOR.items()}

    def fake_fetch(url, allowed):
        if url not in allowed:
            raise loader.NotAllowedError(url)
        requested.append(url)
        return url_to_file[url].read_text(encoding="utf-8")

    monkeypatch.setattr(loader, "fetch", fake_fetch)
    monkeypatch.setattr(loader, "delay_seconds", lambda: 0)
    return requested


@pytest.fixture()
def loaded(tmp_path, stub_fetch):
    docs = loader.run(str(tmp_path), use_browser=False)
    return tmp_path, {d["id"]: d for d in docs}, stub_fetch


# ---------------- crawling rules ---------------- #

def test_sources_yaml_has_five_urls():
    assert len(SOURCES) == 5
    assert all(s["url"].startswith("https://groww.in/mutual-funds/") for s in SOURCES)


def test_only_corpus_urls_requested(loaded):
    _, _, requested = loaded
    assert sorted(requested) == sorted(s["url"] for s in SOURCES)    # each exactly once


def test_fetch_refuses_other_urls():
    with pytest.raises(loader.NotAllowedError):
        loader.fetch("https://groww.in/mutual-funds/some-other-fund", {s["url"] for s in SOURCES})
    with pytest.raises(loader.NotAllowedError):
        loader.render_with_browser("https://example.com", {s["url"] for s in SOURCES})


# ---------------- outputs ---------------- #

def test_files_written_with_schema(loaded):
    tmp, docs, _ = loaded
    for sid in BY_ID:
        assert (tmp / "raw" / f"{sid}.html").exists()
        d = json.loads((tmp / "clean" / f"{sid}.json").read_text(encoding="utf-8"))
        assert {"id", "name", "type", "url", "fetched_at", "fields", "sections", "field_sources"} <= set(d)
        assert d["url"] == BY_ID[sid]["url"]
    assert set(docs["hdfc_mid_cap"]["fields"]) == set(loader.SCHEME_FIELDS)
    assert set(docs["hdfc_amc"]["fields"]) == set(loader.AMC_FIELDS)


# ---------------- visible-text extraction ---------------- #

def test_text_fields(loaded):
    f = loaded[1]["hdfc_mid_cap"]["fields"]
    assert f["expense_ratio"] == "0.71%"
    assert f["exit_load"] == "1% if redeemed within 1 year"
    assert f["min_sip"] == "₹100"
    assert f["min_lumpsum"] == "₹100"
    assert f["aum"] == "₹79,000.00 Cr"
    assert f["riskometer"] == "Very High"
    assert f["benchmark"] == "NIFTY Midcap 150 Total Return Index"
    assert f["fund_manager"] == "Test Manager A"
    assert f["launch_date"] == "01 Jan 2013"
    assert f["stamp_duty"].startswith("0.005%")
    assert loaded[1]["hdfc_mid_cap"]["field_sources"]["expense_ratio"] == "text"


def test_similar_funds_and_footer_ignored(loaded):
    d = loaded[1]["hdfc_mid_cap"]
    assert d["fields"]["expense_ratio"] not in {"1.50%", "9.99%"}
    headings = [s["heading"] for s in d["sections"]]
    assert "Similar funds" not in headings and "Download the app" not in headings
    assert any("objective" in h.lower() for h in headings)


def test_non_elss_has_no_lock_in(loaded):
    assert loaded[1]["hdfc_mid_cap"]["fields"]["lock_in"] is None


# ---------------- page-JSON extraction ---------------- #

def test_json_fields(loaded):
    d = loaded[1]["hdfc_elss"]
    f = d["fields"]
    assert f["expense_ratio"] == "0.68%"                     # camelCase key, number -> %
    assert f["exit_load"] == "Nil"
    assert f["min_sip"] == "₹500"
    assert f["lock_in"] == "3 years"                         # {"years": 3}
    assert f["riskometer"] == "Very High"
    assert f["benchmark"] == "NIFTY 500 Total Return Index"  # not "WRONG" from similar_funds
    assert f["fund_manager"] == "Test Manager B, Test Manager C"
    assert f["aum"] is None                                  # numeric AUM: unit unknown -> not guessed
    assert "Section 80C" in f["investment_objective"] and "<p>" not in f["investment_objective"]
    assert d["field_sources"]["expense_ratio"] == "json"


def test_json_ignores_other_subtrees(loaded):
    f = loaded[1]["hdfc_elss"]["fields"]
    assert f["expense_ratio"] not in {"5.55%", "7.77%", "1.99%"}


# ---------------- AMC page ---------------- #

def test_amc_fields(loaded):
    d = loaded[1]["hdfc_amc"]
    f = d["fields"]
    assert f["amc_name"] == "HDFC Mutual Fund"
    assert f["total_schemes"] == "45 mutual funds"
    assert f["aum"] == "₹7,00,000 Cr"
    assert f["ceo"] == "Test CEO Name"
    assert "asset management" in f["about"]
    assert not any("Popular" in s["heading"] for s in d["sections"])


# ---------------- modes ---------------- #

def test_from_raw_uses_no_network(loaded, monkeypatch):
    tmp, _, _ = loaded

    def boom(*a, **k):
        raise AssertionError("network used in --from-raw mode")
    monkeypatch.setattr(loader, "fetch", boom)
    docs = loader.run(str(tmp), from_raw=True)
    assert all(d["fetch_method"] == "raw-cache" for d in docs)
    assert docs[0]["fields"]


def test_browser_fallback_on_empty_shell(tmp_path, monkeypatch):
    src = BY_ID["hdfc_mid_cap"]
    calls = []
    monkeypatch.setattr(loader, "fetch", lambda url, allowed: (HTML / "empty_shell.html").read_text())

    def fake_render(url, allowed):
        calls.append(url)
        return (HTML / "scheme_text.html").read_text()
    monkeypatch.setattr(loader, "render_with_browser", fake_render)
    (tmp_path / "raw").mkdir()
    doc = loader.load_source(src, {src["url"]}, tmp_path / "raw", use_browser=True)
    assert calls == [src["url"]]
    assert doc["fetch_method"] == "browser" and doc["fields"]["expense_ratio"] == "0.71%"


# ---------------- end to end: loader -> chunker -> index -> answer ---------------- #

def test_end_to_end_pipeline(loaded):
    from eval.run_eval import offline_embed, offline_llm
    from src.phase2_chunking.chunker import run as run_chunker
    from src.phase3_embedding import embedder
    from src.phase4_retrieval.retriever import Retriever
    from src.phase5_generation.pipeline import answer_question

    tmp, _, _ = loaded
    run_chunker(str(tmp), samples=0)
    embedder.run(str(tmp), embed_fn=offline_embed, model_label="offline")
    r = Retriever(embed_fn=offline_embed, data_dir=str(tmp), threshold=0.5)

    resp = answer_question("What is the expense ratio of HDFC Mid Cap Fund?", {}, retriever=r, llm=offline_llm)
    assert resp.type == "answer" and "0.71%" in resp.answer
    assert resp.source_url == BY_ID["hdfc_mid_cap"]["url"]

    resp = answer_question("ELSS lock-in?", {}, retriever=r, llm=offline_llm)
    assert resp.type == "answer" and "3 years" in resp.answer
