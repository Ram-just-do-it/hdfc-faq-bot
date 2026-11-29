"""
Phase 5 — PIPELINE: answer_question(message, session) -> ChatResponse

Flow
  1. Input checks       (empty / too long)
  2. G1 PII filter      -> pii_block          (nothing logged, no LLM call)
  3. G2 intent          -> refusal            (advice / portfolio / performance / out_of_scope)
  4. Phase 4 retrieval  -> not_found          (below similarity threshold)
  5. Phase 5 LLM        -> raw answer         (Groq; extractive fallback on error)
  6. G3 validator       -> ≤3 sentences, no URLs, no advice words, numbers grounded
  7. Assemble           -> answer + ONE source link + "Last updated from sources: <date>"
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import asdict, dataclass

from src.guardrails import intent_classifier as ic
from src.guardrails import output_validator as ov
from src.guardrails.pii_filter import PII_MESSAGE, contains_pii
from src.phase4_retrieval.retriever import (
    AMC_ID, Retriever, detect_scheme, get_retriever, scheme_url, source_by_id,
)
from src.phase5_generation.generator import LLM, GenerationError, generate

log = logging.getLogger("faq")

MAX_INPUT_CHARS = 500
DEFAULT_EDU_LINK = "https://www.amfiindia.com/investor-corner"
EDU_TITLE = "AMFI Investor Corner"

COVERED = "HDFC Large Cap, HDFC Flexi Cap, HDFC ELSS Tax Saver and HDFC Mid Cap funds"


def edu_link() -> str:
    return os.getenv("EDU_LINK") or DEFAULT_EDU_LINK


@dataclass
class ChatResponse:
    answer: str                       # ≤3 sentences, plain text
    type: str                         # answer | refusal | pii_block | not_found | invalid | error
    source_url: str | None = None
    source_title: str | None = None
    last_updated: str | None = None   # "29 Nov 2026"
    intent: str | None = None
    scheme_id: str | None = None

    @property
    def text(self) -> str:
        """Full answer with source + date lines (CLI / eval)."""
        return ov.compose(self.answer, self.source_title, self.source_url, self.last_updated)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["text"] = self.text
        return d


# --------------------------------------------------------------------------- #
# Canned responses
# --------------------------------------------------------------------------- #

def _refusal(intent: str, message: str, session: dict) -> ChatResponse:
    if intent in (ic.ADVICE, ic.PORTFOLIO):
        return ChatResponse(
            answer=("I can only share factual information about HDFC Mutual Fund schemes, "
                    "not investment advice. For decisions based on your goals, please consult "
                    "a SEBI-registered investment adviser. You can learn more about mutual funds here."),
            type="refusal", intent=intent, source_url=edu_link(), source_title=EDU_TITLE)

    if intent == ic.PERFORMANCE:
        sid = detect_scheme(message, session.get("last_scheme"))
        src = source_by_id(sid) if sid else source_by_id(AMC_ID)
        return ChatResponse(
            answer=("I can't share, calculate or compare returns. "
                    "You can view the scheme's official performance details on its page."),
            type="refusal", intent=intent, scheme_id=sid,
            source_url=scheme_url(sid), source_title=(src or {}).get("name", "HDFC Mutual Fund"))

    # out_of_scope
    return ChatResponse(
        answer=f"I can only answer factual questions about the {COVERED}. "
               "You can see all HDFC Mutual Fund schemes here.",
        type="refusal", intent=intent,
        source_url=scheme_url(AMC_ID), source_title="HDFC Mutual Fund")


def _not_found(scheme_id: str | None) -> ChatResponse:
    src = source_by_id(scheme_id) if scheme_id else source_by_id(AMC_ID)
    return ChatResponse(
        answer="I couldn't find that in the official sources I use. "
               "You can check the scheme page for more details.",
        type="not_found", intent=ic.FACTUAL, scheme_id=scheme_id,
        source_url=scheme_url(scheme_id), source_title=(src or {}).get("name", "HDFC Mutual Fund"))


# --------------------------------------------------------------------------- #
# Grounding helpers
# --------------------------------------------------------------------------- #

_FACT_RX = re.compile(r"^(?P<scheme>.+?) — (?P<label>[^:]+): (?P<value>.+?)\.(?: \(.*\))?$")
_NUM_RX = re.compile(r"\d+(?:[.,]\d+)*")


def extractive_answer(chunk: dict) -> str | None:
    """Turn a fact chunk into a sentence without the LLM (fallback)."""
    if chunk.get("metadata", {}).get("chunk_type") != "fact":
        return None
    m = _FACT_RX.match(chunk["text"])
    if not m:
        return None
    label = m["label"].strip()
    label = label if label.isupper() else label[0].lower() + label[1:]
    return f"The {label} of {m['scheme'].strip()} is {m['value'].strip()}."


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM_RX.findall(text)}


def is_grounded(answer: str, chunks: list[dict]) -> bool:
    """Every number in the answer must appear in the retrieved context."""
    context = _numbers(" ".join(c["text"] for c in chunks))
    return _numbers(answer) <= context


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #

def answer_question(message: str, session: dict | None = None,
                    retriever: Retriever | None = None, llm: LLM | None = None) -> ChatResponse:
    session = session if session is not None else {}
    message = (message or "").strip()

    # 1. input checks
    if not message:
        return ChatResponse(answer="Please type a question about an HDFC Mutual Fund scheme.",
                            type="invalid")
    if len(message) > MAX_INPUT_CHARS:
        return ChatResponse(answer=f"Please keep your question under {MAX_INPUT_CHARS} characters.",
                            type="invalid")

    # 2. PII — block before anything is logged or sent anywhere
    has_pii, kinds = contains_pii(message)
    if has_pii:
        log.info("blocked: pii types=%s", kinds)          # types only, never the text
        return ChatResponse(answer=PII_MESSAGE, type="pii_block")

    log.info("question: %s", message)

    # 3. intent
    intent = ic.classify(message)
    if intent != ic.FACTUAL:
        log.info("refusal: intent=%s", intent)
        return _refusal(intent, message, session)

    # 4. retrieval
    r = (retriever or get_retriever()).search(message, session.get("last_scheme"))
    if not r.found:
        return _not_found(r.scheme_id)
    session["last_scheme"] = r.scheme_id

    # 5. generation (with extractive fallback)
    fallback = extractive_answer(r.chunks[0]) if r.chunks else None
    try:
        raw = generate(message, r.chunks, llm=llm)
    except GenerationError as e:
        log.warning("llm error: %s", e)
        if not fallback:
            return ChatResponse(answer="Sorry, I'm having trouble answering right now. Please try again.",
                                type="error", intent=intent, scheme_id=r.scheme_id)
        raw = fallback

    # 6. validation
    text = ov.limit_sentences(ov.clean(raw))
    if ov.is_not_found(text):
        if fallback and r.field:          # retrieval found the exact fact; LLM was over-cautious
            text = fallback
        else:
            return _not_found(r.scheme_id)
    if ov.has_banned_language(text):
        log.info("validator: advisory language replaced")
        return _refusal(ic.ADVICE, message, session)
    if not is_grounded(text, r.chunks):
        log.info("validator: ungrounded number, using extractive fallback")
        if not fallback:
            return _not_found(r.scheme_id)
        text = fallback

    # 7. assemble
    return ChatResponse(
        answer=text, type="answer", intent=intent, scheme_id=r.scheme_id,
        source_url=r.citation_url, source_title=r.citation_title,
        last_updated=ov.format_date(r.last_updated))
