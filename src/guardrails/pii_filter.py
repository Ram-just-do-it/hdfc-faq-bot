"""
Guardrail 1 — PII filter (runs FIRST, before logging, retrieval or the LLM).

Blocks: PAN, Aadhaar, phone numbers, emails, OTPs, account / folio numbers.
Nothing that matches is ever stored, logged or sent to the LLM.
"""

from __future__ import annotations

import re

PII_PATTERNS: dict[str, re.Pattern] = {
    "pan":     re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.I),
    "aadhaar": re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),
    "phone":   re.compile(r"(?<![\d₹])(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}\b"),
    "email":   re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "otp":     re.compile(r"\b(?:otp|one[\s-]?time\s+password|verification\s+code|pin)\b\D{0,15}\d{4,8}\b", re.I),
    "account": re.compile(r"\b(?:account|a/c|acc|acct|folio|ifsc|demat|client\s+id)\b\D{0,20}[A-Z0-9]{6,18}\b", re.I),
    # any long bare digit run (9–18 digits) is treated as a possible account number
    "long_number": re.compile(r"(?<![\d₹.,])\d{9,18}(?![\d.,%])"),
}

PII_MESSAGE = (
    "For your safety, please don't share personal details like PAN, Aadhaar, phone number, "
    "email, OTPs or account/folio numbers. Please ask your question again without them."
)


def contains_pii(text: str) -> tuple[bool, list[str]]:
    """Return (has_pii, [types found]). Never returns the matched values."""
    if not text:
        return False, []
    found = [name for name, pat in PII_PATTERNS.items() if pat.search(text)]
    return bool(found), found


def redact(text: str) -> str:
    """Replace PII with [REDACTED] (only for safe debugging; normally we just block)."""
    for pat in PII_PATTERNS.values():
        text = pat.sub("[REDACTED]", text)
    return text
