"""
Guardrail 2 — Intent classifier (rule-based).

Intents (checked in this order):
  performance  – returns, CAGR, past performance       -> link to scheme page, no numbers
  portfolio    – my portfolio, how much to invest…     -> polite refusal + educational link
  advice       – should I, better, best, recommend…    -> polite refusal + educational link
  out_of_scope – other AMCs                            -> list covered schemes + AMC link
  factual      – everything else                       -> retrieval + LLM

"Weak" action words (buy / sell / redeem / switch) count as advice only when the
question is NOT about a fact, so "Is there an exit load if I sell within a year?"
stays factual.
"""

from __future__ import annotations

import re

from src.phase4_retrieval.retriever import detect_field

FACTUAL, ADVICE, PORTFOLIO, PERFORMANCE, OUT_OF_SCOPE = (
    "factual", "advice", "portfolio", "performance", "out_of_scope")

# Phrases that look like intent words but are part of names / neutral terms
_NEUTRAL = re.compile(
    r"direct\s+(plan\s+)?growth|growth\s+(option|plan)|\bidcw\b|tax\s+saver|best\s+regards", re.I)

PERFORMANCE_RX = re.compile(
    r"\b(returns?|cagr|xirr|performance|performed|perform|outperform\w*|beat(s|en)?\s+the|"
    r"growth\s+rate|grown|how\s+much\s+(will|would|did|does)\s+(i|it|my)\s+(get|earn|make|grow)|"
    r"[135]\s*-?\s*(y|yr|year)s?\s+return|annuali[sz]ed|profit)\b", re.I)

ADVICE_STRONG_RX = re.compile(
    r"\b(should\s+(i|we)|shall\s+i|which\s+(one\s+)?(is\s+)?(better|best)|better\s+(than|option|fund)|"
    r"\bbest\b|recommend\w*|suggest\w*|worth\s+(it|investing|buying)|is\s+it\s+(good|safe|wise)|"
    r"good\s+(fund|time|option|investment|choice|buy)|safe\s+to\s+invest|right\s+time|"
    r"advice|advise|opinion|do\s+you\s+think|can\s+i\s+trust|will\s+it\s+(go\s+up|rise|fall|crash))\b",
    re.I)

ADVICE_WEAK_RX = re.compile(
    r"\b(buy|sell|switch|redeem\s+now|exit\s+now|invest\s+now|start\s+(a\s+)?sip\s+now|stop\s+my\s+sip)\b",
    re.I)

PORTFOLIO_RX = re.compile(
    r"\b(my\s+portfolio|portfolio|how\s+much\s+(should|to|can|must)\s+i\s+invest|allocat\w*|"
    r"rebalanc\w*|diversif\w*|my\s+sips?|my\s+investments?|my\s+holdings?|my\s+goals?|"
    r"retire\w*|my\s+risk\s+(profile|appetite))\b", re.I)

OTHER_AMC_RX = re.compile(
    r"\b(sbi|icici|axis|nippon|kotak|mirae|parag\s+parikh|ppfas|uti|tata|quant|aditya\s+birla|"
    r"dsp|franklin|motilal|edelweiss|invesco|canara\s+robeco|bandhan|hsbc|sundaram|baroda|"
    r"mahindra|navi|zerodha\s+fund|groww\s+(mutual\s+fund|amc))\b", re.I)


def classify(text: str) -> str:
    q = _NEUTRAL.sub(" ", text or "")
    if PERFORMANCE_RX.search(q):
        return PERFORMANCE
    if PORTFOLIO_RX.search(q):
        return PORTFOLIO
    if ADVICE_STRONG_RX.search(q):
        return ADVICE
    if ADVICE_WEAK_RX.search(q) and not detect_field(q):
        return ADVICE
    if OTHER_AMC_RX.search(q):
        return OUT_OF_SCOPE
    return FACTUAL
