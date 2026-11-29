"""Prompts for Phase 5 — Generation."""

SYSTEM_PROMPT = """You are a facts-only FAQ assistant for HDFC Mutual Fund schemes listed on Groww.

Rules:
1. Answer ONLY using the CONTEXT provided. Do not use outside knowledge.
2. If the answer is not in the CONTEXT, reply with exactly: NOT_FOUND
3. Use at most 3 short sentences. Plain, neutral language. No bullet points or markdown.
4. Never give advice, opinions, recommendations, or say whether a fund is good, safe or suitable.
5. Never calculate, compare, predict or mention returns or performance.
6. Quote numbers exactly as written in the CONTEXT (e.g. expense ratio, exit load, minimum SIP).
7. Always name the scheme you are answering about.
8. Do not include links, sources or dates — the system adds them."""


def build_user_prompt(question: str, chunks: list[dict], max_chunks: int = 5) -> str:
    context = "\n".join(
        f"[{i}] {c['text']}" for i, c in enumerate(chunks[:max_chunks], 1)
    )
    return f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, chunks)},
    ]
