"""
Ask the FAQ assistant from the terminal.

    python scripts/ask.py --ping                          # check Groq key + model
    python scripts/ask.py "Expense ratio of HDFC Mid Cap?"
    python scripts/ask.py                                 # interactive chat (follow-ups work)
    python scripts/ask.py --json "ELSS lock-in?"          # raw response object
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from src.phase5_generation.generator import GenerationError, ping   # noqa: E402

DISCLAIMER = "Facts-only. No investment advice."


def show(resp, as_json: bool) -> None:
    if as_json:
        print(json.dumps(resp.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"\n[{resp.type}]\n{resp.text}\n")


def main() -> None:
    p = argparse.ArgumentParser(description="HDFC MF FAQ assistant (terminal)")
    p.add_argument("question", nargs="*")
    p.add_argument("--ping", action="store_true", help="Test the Groq connection")
    p.add_argument("--json", action="store_true", help="Print the full response object")
    p.add_argument("-v", "--verbose", action="store_true", help="Show pipeline logs")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="  · %(message)s")

    if args.ping:
        try:
            print("Groq says:", ping())
        except GenerationError as e:
            sys.exit(f"Groq ping failed: {e}")
        return

    from src.phase5_generation.pipeline import answer_question   # loads model + Chroma

    session: dict = {}
    if args.question:
        show(answer_question(" ".join(args.question), session), args.json)
        return

    print(f"HDFC Mutual Fund FAQ — {DISCLAIMER}  (type 'exit' to quit)")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit", "q"}:
            break
        if q:
            show(answer_question(q, session), args.json)


if __name__ == "__main__":
    main()
