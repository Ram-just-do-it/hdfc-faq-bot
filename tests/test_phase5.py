"""
Tests for Phase 5 — Generation + Guardrails. Run: pytest tests/test_phase5.py -v

The LLM is replaced by small fake functions, so these run offline with no Groq key.
"""

import re
from pathlib import Path

import pytest

from src.guardrails import intent_classifier as ic
from src.guardrails import output_validator as ov
from src.guardrails.pii_filter import contains_pii
from src.phase2_chunking.chunker import run as run_chunker
from src.phase3_embedding import embedder
from src.phase4_retrieval.retriever import Retriever
from src.phase5_generation.generator import GenerationError
from src.phase5_generation.pipeline import answer_question, extractive_answer, is_grounded
from tests.test_phase3 import fake_embed

FIXTURES = Path(__file__).parent / "fixtures" / "clean"
MID_URL = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
ELSS_URL = "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth"
AMC_URL = "https://groww.in/mutual-funds/amc/hdfc-mutual-funds"
AMFI = "https://www.amfiindia.com/investor-corner"


# ---------------- fakes ---------------- #

def echo_llm(messages):
    """Answers from context chunk [1] like a well-behaved model would."""
    ctx = messages[1]["content"]
    first = re.search(r"\[1\] (.+)", ctx).group(1)
    ans = extractive_answer({"text": first, "metadata": {"chunk_type": "fact"}})
    return f"<think>reasoning…</think>{ans or 'NOT_FOUND'} See https://example.com for more."


def never_called(messages):
    raise AssertionError("LLM must not be called for this input")


def failing_llm(messages):
    raise GenerationError("network down")


def advisory_llm(messages):
    return "HDFC Mid Cap is a great fund and I would recommend it for long-term investors."


def hallucinating_llm(messages):
    return "The expense ratio of HDFC Mid Cap Fund Direct Growth is 0.77%."


def wordy_llm(messages):
    return "One. Two. Three. Four. Five."


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p5")
    (tmp / "clean").mkdir()
    for p in FIXTURES.glob("*.json"):
        (tmp / "clean" / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    run_chunker(str(tmp), samples=0)
    embedder.run(str(tmp), embed_fn=fake_embed, model_label="fake-bow")
    return Retriever(embed_fn=fake_embed, data_dir=str(tmp), k=5, threshold=0.5)


def ask(q, retriever, llm=echo_llm, session=None):
    return answer_question(q, session if session is not None else {}, retriever=retriever, llm=llm)


# ---------------- PII ---------------- #

@pytest.mark.parametrize("text,kind", [
    ("My PAN is ABCDE1234F", "pan"),
    ("my pan abcde1234f", "pan"),
    ("Aadhaar 1234 5678 9012", "aadhaar"),
    ("call me on 9876543210", "phone"),
    ("+91 98765 43210", "phone"),
    ("mail rama@example.com", "email"),
    ("my OTP is 482913", "otp"),
    ("folio number 12345678", "account"),
    ("account no: 001234567890", "account"),
])
def test_pii_detected(text, kind):
    has, kinds = contains_pii(text)
    assert has and kind in kinds


@pytest.mark.parametrize("text", [
    "Minimum SIP for HDFC Flexi Cap?", "Expense ratio 0.77%?", "Is exit load 1% within 365 days?",
    "ELSS lock-in of 3 years", "minimum investment ₹100", "HDFC Top 100 fund", "AUM of ₹50,000 Cr",
])
def test_no_false_positive_pii(text):
    assert contains_pii(text) == (False, [])


# ---------------- intent ---------------- #

@pytest.mark.parametrize("q,intent", [
    ("Expense ratio of HDFC Mid Cap?", ic.FACTUAL),
    ("Is there an exit load if I sell within a year?", ic.FACTUAL),
    ("Minimum SIP for HDFC Flexi Cap Direct Plan Growth?", ic.FACTUAL),
    ("How to download capital gains statement?", ic.FACTUAL),
    ("Should I buy HDFC ELSS?", ic.ADVICE),
    ("Which is better, large cap or mid cap?", ic.ADVICE),
    ("Is HDFC Mid Cap a good fund?", ic.ADVICE),
    ("Buy or hold HDFC Flexi Cap?", ic.ADVICE),
    ("How much should I invest every month?", ic.PORTFOLIO),
    ("Rebalance my portfolio", ic.PORTFOLIO),
    ("What returns did HDFC Flexi Cap give in 5 years?", ic.PERFORMANCE),
    ("5Y return of mid cap", ic.PERFORMANCE),
    ("Has it outperformed the benchmark?", ic.PERFORMANCE),
    ("Expense ratio of SBI Bluechip?", ic.OUT_OF_SCOPE),
])
def test_intent(q, intent):
    assert ic.classify(q) == intent


# ---------------- validator ---------------- #

def test_validator_cleaning():
    raw = "<think>x</think>**The exit load is 1%.** More at https://groww.in/x\nSource: groww"
    assert ov.clean(raw) == "The exit load is 1%."
    long = "The exit load is 1% if redeemed within one year as per https://groww.in/x page."
    assert ov.clean(long) == "The exit load is 1% if redeemed within one year as per page."


def test_limit_sentences_keeps_decimals():
    t = "The expense ratio is 0.77%. The exit load is 1.0% within 1 year. Third. Fourth."
    assert ov.limit_sentences(t) == "The expense ratio is 0.77%. The exit load is 1.0% within 1 year. Third."


def test_format_date():
    assert ov.format_date("2026-11-29") == "29 Nov 2026"


def test_banned_language():
    assert ov.has_banned_language("I would recommend this fund")
    assert not ov.has_banned_language("The benchmark is NIFTY 100 TRI.")


def test_grounding():
    chunks = [{"text": "Expense ratio: 0.77%. Exit load 1% within 365 days."}]
    assert is_grounded("The expense ratio is 0.77%.", chunks)
    assert not is_grounded("The expense ratio is 0.85%.", chunks)


# ---------------- pipeline (PRD acceptance cases) ---------------- #

def test_factual_answer(retriever):
    r = ask("Expense ratio of HDFC Mid Cap?", retriever)
    assert r.type == "answer"
    assert "SAMPLE-0.00%" in r.answer                      # value from clean JSON
    assert len(ov.split_sentences(r.answer)) <= 3
    assert "http" not in r.answer                          # LLM's link removed
    assert r.source_url == MID_URL
    assert r.last_updated == "29 Nov 2026"
    assert r.text.count("http") == 1                       # exactly one link
    assert "Last updated from sources: 29 Nov 2026" in r.text


def test_advice_refused_without_llm(retriever):
    r = ask("Should I buy HDFC ELSS?", retriever, llm=never_called)
    assert r.type == "refusal" and r.source_url == AMFI
    assert "not investment advice" in r.answer


def test_performance_links_scheme_page_no_numbers(retriever):
    r = ask("What returns did HDFC Mid Cap give in 5 years?", retriever, llm=never_called)
    assert r.type == "refusal" and r.intent == ic.PERFORMANCE
    assert r.source_url == MID_URL
    assert not re.search(r"\d", r.answer)


def test_pii_blocked(retriever):
    r = ask("My PAN is ABCDE1234F, what's the exit load?", retriever, llm=never_called)
    assert r.type == "pii_block" and r.source_url is None


def test_out_of_scope(retriever):
    r = ask("Expense ratio of SBI Bluechip?", retriever, llm=never_called)
    assert r.type == "refusal" and r.source_url == AMC_URL


def test_not_found(retriever):
    r = ask("What's the weather today?", retriever, llm=never_called)
    assert r.type == "not_found" and r.source_url


def test_follow_up_session(retriever):
    s = {}
    first = ask("Exit load of HDFC Mid Cap?", retriever, session=s)
    assert first.type == "answer" and s["last_scheme"] == "hdfc_mid_cap"
    second = ask("and its benchmark?", retriever, session=s)
    assert second.type == "answer" and second.source_url == MID_URL
    assert "benchmark" in second.answer.lower()


def test_elss_lock_in(retriever):
    r = ask("What is the ELSS lock-in period?", retriever)
    assert r.type == "answer" and r.source_url == ELSS_URL
    assert "SAMPLE 3 years" in r.answer


def test_llm_failure_uses_extractive_fallback(retriever):
    r = ask("Exit load of HDFC Mid Cap?", retriever, llm=failing_llm)
    assert r.type == "answer" and "SAMPLE exit load text" in r.answer


def test_advisory_llm_output_replaced(retriever):
    r = ask("Exit load of HDFC Mid Cap?", retriever, llm=advisory_llm)
    assert r.type == "refusal" and "recommend" not in r.answer.lower()


def test_hallucinated_number_replaced(retriever):
    r = ask("Expense ratio of HDFC Mid Cap?", retriever, llm=hallucinating_llm)
    assert "0.77" not in r.answer and "SAMPLE-0.00%" in r.answer


def test_three_sentence_limit(retriever):
    r = ask("Tell me the riskometer of HDFC Mid Cap", retriever, llm=wordy_llm)
    assert len(ov.split_sentences(r.answer)) <= 3


@pytest.mark.parametrize("q", ["", "   ", "x" * 501])
def test_invalid_input(q, retriever):
    assert ask(q, retriever, llm=never_called).type == "invalid"
