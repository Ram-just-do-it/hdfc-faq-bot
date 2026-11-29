"""
Ingestion pipeline: Phase 1 (Loading) -> Phase 2 (Chunking) -> Phase 3 (Embedding).

Run from the project root:
    python scripts/ingest.py               # full run: fetch 5 pages, chunk, embed
    python scripts/ingest.py --skip-load   # reuse data/clean/*.json (no network)
    python scripts/ingest.py --data-dir store --skip-load
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from src.phase2_chunking import chunker          # noqa: E402
from src.phase3_embedding import embedder        # noqa: E402


def step(title: str):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def main() -> None:
    p = argparse.ArgumentParser(description="Run RAG ingestion (phases 1–3)")
    p.add_argument("--skip-load", action="store_true", help="Skip Phase 1; reuse clean JSON")
    p.add_argument("--data-dir", default=None, help="Defaults to $DATA_DIR or 'data'")
    args = p.parse_args()
    t0 = time.time()

    if args.skip_load:
        print("Skipping Phase 1 (Loading) — using existing clean JSON.")
    else:
        step("PHASE 1 — LOADING")
        try:
            from src.phase1_loading import loader
        except ImportError:
            sys.exit("Phase 1 loader not found (src/phase1_loading/loader.py). "
                     "Build it first, or run with --skip-load.")
        # loader.run() should accept data_dir like the other phases
        try:
            loader.run(data_dir=args.data_dir)
        except TypeError:
            loader.run()

    step("PHASE 2 — CHUNKING")
    chunker.run(args.data_dir, samples=0)

    step("PHASE 3 — EMBEDDING")
    meta = embedder.run(args.data_dir)

    print(f"\nDone in {time.time() - t0:.1f}s — {meta['chunk_count']} chunks indexed.")
    print('Try: python -m src.phase3_embedding.embedder --query "ELSS lock-in"')


if __name__ == "__main__":
    main()
