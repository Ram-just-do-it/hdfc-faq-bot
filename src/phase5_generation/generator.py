"""
Phase 5 — GENERATION (Groq LLM)

generate(question, chunks) -> raw model text (validated later by output_validator).
An `llm` callable can be injected for tests: llm(messages) -> str.
"""

from __future__ import annotations

import os
from typing import Callable

from src.phase5_generation.prompts import build_messages

LLM = Callable[[list[dict]], str]

DEFAULT_MODEL = "qwen/qwen3.8-27b"   # confirm the exact ID in the Groq console


class GenerationError(RuntimeError):
    pass


_client = None


def _get_client():
    global _client
    if _client is None:
        key = os.getenv("GROQ_API_KEY")
        if not key or key == "your_key_here":
            raise GenerationError("GROQ_API_KEY is not set in .env")
        from groq import Groq
        _client = Groq(api_key=key, timeout=float(os.getenv("GROQ_TIMEOUT", "20")))
    return _client


def groq_llm(messages: list[dict]) -> str:
    """Call Groq chat completions. Temperature 0 for consistent, grounded answers."""
    model = os.getenv("GROQ_MODEL") or DEFAULT_MODEL
    try:
        resp = _get_client().chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=int(os.getenv("GROQ_MAX_TOKENS", "400")),
        )
    except GenerationError:
        raise
    except Exception as e:                      # network, auth, bad model id, rate limit…
        raise GenerationError(f"Groq call failed ({e.__class__.__name__}): {e}") from e
    return (resp.choices[0].message.content or "").strip()


def generate(question: str, chunks: list[dict], llm: LLM | None = None) -> str:
    return (llm or groq_llm)(build_messages(question, chunks))


def ping(llm: LLM | None = None) -> str:
    """Quick connectivity check used by `scripts/ask.py --ping`."""
    return (llm or groq_llm)([{"role": "user", "content": "Reply with just: OK"}])
