"""
Phase 4 — RETRIEVAL
===================

Input : a user question (+ optional last_scheme from the chat session)
Output: RetrievalResult — ranked chunks + ONE deterministic citation

Steps
  1. detect_scheme()  – alias match from config/sources.yaml (+ follow-up support)
  2. detect_field()   – "exit load" -> exit_load, "sip" -> min_sip, ...
  3. Chroma query     – top-k, filtered by source_id when a scheme is detected
  4. Field boost      – put the exact fact chunk (e.g. hdfc_mid_cap::fact::exit_load) first
  5. Threshold        – top similarity < MIN_SIMILARITY  ->  found=False
  6. Citation         – url + scheme name + fetched_at of the TOP chunk (chosen in code,
                        never by the LLM, so it is always one of the 5 corpus URLs)

Run:
    python -m src.phase4_retrieval.retriever "Exit load of HDFC Large Cap?"
    python -m src.phase4_retrieval.retriever "and its benchmark?" --last-scheme hdfc_mid_cap
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from src.phase3_embedding import embedder

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOP_K = 5
DEFAULT_MIN_SIMILARITY = 0.35


def top_k() -> int:
    return int(os.getenv("TOP_K") or DEFAULT_TOP_K)


def min_similarity() -> float:
    return float(os.getenv("MIN_SIMILARITY") or DEFAULT_MIN_SIMILARITY)


# Used if config/sources.yaml is missing or has no aliases.
FALLBACK_SOURCES = [
    {"id": "hdfc_amc", "type": "amc_overview", "name": "HDFC Mutual Fund",
     "url": "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
     "aliases": ["hdfc mutual fund", "hdfc mutual funds", "hdfc mf", "hdfc amc", "amc"]},
    {"id": "hdfc_large_cap", "type": "large_cap", "name": "HDFC Large Cap Fund Direct Growth",
     "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
     "aliases": ["large cap", "largecap", "large-cap", "top 100", "top100", "bluechip"]},
    {"id": "hdfc_flexi_cap", "type": "flexi_cap", "name": "HDFC Flexi Cap Direct Plan Growth",
     "url": "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
     "aliases": ["flexi cap", "flexicap", "flexi-cap", "equity fund", "hdfc equity"]},
    {"id": "hdfc_elss", "type": "elss", "name": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
     "url": "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
     "aliases": ["elss", "tax saver", "taxsaver", "tax saving", "tax-saver", "80c"]},
    {"id": "hdfc_mid_cap", "type": "mid_cap", "name": "HDFC Mid Cap Fund Direct Growth",
     "url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
     "aliases": ["mid cap", "midcap", "mid-cap", "mid cap opportunities", "mid cap opportunity"]},
]

AMC_ID = "hdfc_amc"

# Question keyword -> fact field (order matters: more specific first)
FIELD_PATTERNS: list[tuple[str, str]] = [
    (r"\bexpense\s*ratio\b|\bter\b|\bannual\s+(fee|charge)", "expense_ratio"),
    (r"\bexit\s*load\b|\bredemption\s+(charge|fee)|\bwithdraw(al)?\s+(charge|fee)", "exit_load"),
    (r"\block[\s-]*in\b|\bholding\s+period\b", "lock_in"),
    (r"\bsip\b", "min_sip"),
    (r"\blump\s*-?\s*sum\b|\bone[\s-]*time\b|\bminimum\s+investment\b", "min_lumpsum"),
    (r"\brisk(o-?meter)?\b|\brisk\s+level\b", "riskometer"),
    (r"\bbenchmark\b|\bindex\b", "benchmark"),
    (r"\bfund\s+manager|\bmanaged\s+by\b|\bmanager\b", "fund_manager"),
    (r"\baum\b|\bfund\s+size\b|\bassets\s+under\b", "aum"),
    (r"\blaunch(ed)?\b|\binception\b|\bstart(ed)?\s+date\b", "launch_date"),
    (r"\bstamp\s+duty\b", "stamp_duty"),
    (r"\btax(ation|ed)?\b|\bcapital\s+gains?\s+tax\b", "tax_implication"),
    (r"\bobjective\b|\baim\b", "investment_objective"),
    (r"\bcategory\b|\btype\s+of\s+fund\b", "fund_category"),
    (r"\bhow\s+many\s+(schemes|funds)\b|\bnumber\s+of\s+(schemes|funds)\b", "total_schemes"),
]

# Signals that a question continues the previous one ("and its exit load?")
FOLLOW_UP = re.compile(
    r"^\s*(and|also|what about|how about|same for)\b|\b(its|it's|it|this fund|that fund|this scheme|that scheme|the same)\b",
    re.I,
)


# --------------------------------------------------------------------------- #
# Sources / aliases
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def load_sources(path: str | None = None) -> tuple[dict, ...]:
    """Read config/sources.yaml (Phase 0). Falls back to the built-in list."""
    p = Path(path or os.getenv("SOURCES_FILE") or ROOT / "config" / "sources.yaml")
    if p.exists():
        import yaml
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        items = data.get("sources", data) if isinstance(data, dict) else data
        fallback = {s["id"]: s for s in FALLBACK_SOURCES}
        out = []
        for s in items or []:
            s = dict(s)
            if not s.get("aliases") and s.get("id") in fallback:
                s["aliases"] = fallback[s["id"]]["aliases"]
            out.append(s)
        if out:
            return tuple(out)
    return tuple(FALLBACK_SOURCES)


def source_by_id(source_id: str) -> dict | None:
    return next((s for s in load_sources() if s["id"] == source_id), None)


def scheme_url(source_id: str | None) -> str:
    """URL for a scheme (used by Phase 5 for refusals / not-found replies)."""
    s = source_by_id(source_id) if source_id else None
    return (s or source_by_id(AMC_ID) or FALLBACK_SOURCES[0])["url"]


def _norm(text: str) -> str:
    text = text.lower()
    text = re.sub(r"direct\s+(plan\s+)?growth", " ", text)   # part of every scheme name
    text = re.sub(r"[^a-z0-9₹%]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _alias_index() -> list[tuple[str, str]]:
    """(normalised alias, source_id), longest alias first."""
    pairs = []
    for s in load_sources():
        for a in s.get("aliases", []):
            pairs.append((_norm(a), s["id"]))
    return sorted(pairs, key=lambda x: -len(x[0]))


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #

def matched_schemes(question: str) -> list[str]:
    """All source_ids whose aliases appear in the question (scheme ids before AMC)."""
    q = f" {_norm(question)} "
    found: list[str] = []
    for alias, sid in _alias_index():
        if alias and f" {alias} " in q and sid not in found:
            found.append(sid)
            q = q.replace(f" {alias} ", " ")   # stop shorter aliases re-matching
    schemes = [s for s in found if s != AMC_ID]
    return schemes + ([AMC_ID] if AMC_ID in found else [])


def detect_scheme(question: str, last_scheme: str | None = None) -> str | None:
    """
    Returns the single source_id the question is about, or None (search everything).
      - exactly one scheme named         -> that scheme
      - several schemes named            -> None (comparison; search all)
      - only the AMC named               -> hdfc_amc
      - nothing named + follow-up cue    -> last_scheme
    """
    schemes = [s for s in matched_schemes(question) if s != AMC_ID]
    if len(schemes) == 1:
        return schemes[0]
    if len(schemes) > 1:
        return None
    if AMC_ID in matched_schemes(question):
        return AMC_ID
    if last_scheme and (FOLLOW_UP.search(question) or len(question.split()) <= 5):
        return last_scheme
    return None


def detect_field(question: str) -> str | None:
    q = question.lower()
    for pattern, fld in FIELD_PATTERNS:
        if re.search(pattern, q):
            return fld
    return None


# --------------------------------------------------------------------------- #
# Result type
# --------------------------------------------------------------------------- #

@dataclass
class RetrievalResult:
    found: bool
    chunks: list[dict] = field(default_factory=list)   # {id, text, metadata, similarity}
    citation_url: str | None = None
    citation_title: str | None = None
    last_updated: str | None = None                    # ISO date (YYYY-MM-DD)
    scheme_id: str | None = None                       # detected scheme (None = all)
    field: str | None = None                           # detected field
    top_similarity: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Retriever
# --------------------------------------------------------------------------- #

class Retriever:
    """Holds the Chroma collection + embedder so they load once (API startup)."""

    def __init__(self, collection=None, embed_fn=None, k: int | None = None,
                 threshold: float | None = None, data_dir: str | None = None):
        self.collection = collection or embedder.get_collection(
            embedder.get_client(embedder.chroma_path(data_dir)))
        self.embed_fn = embed_fn or embedder.embed
        if embed_fn is None:
            built_with = embedder.read_index_meta(embedder.chroma_path(data_dir)).get("embed_model")
            if built_with and built_with != embedder.backend_label():
                import logging
                logging.getLogger("faq.retrieval").warning(
                    "Index was built with %r but queries use %r — re-run `python scripts/ingest.py "
                    "--skip-load` with the same EMBED_BACKEND.", built_with, embedder.backend_label())
        self.k = k or top_k()
        self.threshold = min_similarity() if threshold is None else threshold

    # -- helpers ----------------------------------------------------------- #
    def _query(self, qvec: list[float], where: dict | None) -> list[dict]:
        n = min(self.k, self.collection.count())
        if n == 0:
            return []
        res = self.collection.query(query_embeddings=[qvec], n_results=n, where=where,
                                    include=["documents", "metadatas", "distances"])
        return [{"id": i, "text": d, "metadata": m, "similarity": round(1 - dist, 4)}
                for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                         res["metadatas"][0], res["distances"][0])]

    def _fetch_fact(self, chunk_id: str, qvec: list[float]) -> dict | None:
        """Get a fact chunk by id and score it against the query vector."""
        got = self.collection.get(ids=[chunk_id], include=["documents", "metadatas", "embeddings"])
        if not got["ids"]:
            return None
        vec = got["embeddings"][0]
        sim = float(sum(a * b for a, b in zip(qvec, vec)))      # both normalised
        return {"id": got["ids"][0], "text": got["documents"][0],
                "metadata": got["metadatas"][0], "similarity": round(sim, 4)}

    def _boost(self, hits: list[dict], sid: str | None, fld: str | None,
               qvec: list[float]) -> tuple[list[dict], bool]:
        """Move the exact fact chunk for (scheme, field) to the top."""
        if not fld:
            return hits, False
        if sid:
            target = f"{sid}::fact::{fld}"
            idx = next((i for i, h in enumerate(hits) if h["id"] == target), None)
            if idx is not None:
                hit = hits.pop(idx)
            else:
                hit = self._fetch_fact(target, qvec)
                if hit is None:
                    return hits, False        # scheme has no such field (e.g. lock-in on mid cap)
                hits = hits[: self.k - 1]
            return [hit] + hits, True
        # no scheme: boost the best-ranked fact chunk with that field, if any
        idx = next((i for i, h in enumerate(hits)
                    if h["metadata"].get("chunk_type") == "fact"
                    and h["metadata"].get("field") == fld), None)
        if idx is not None and idx > 0:
            hits.insert(0, hits.pop(idx))
            return hits, True
        return hits, idx == 0

    # -- main -------------------------------------------------------------- #
    def search(self, question: str, last_scheme: str | None = None) -> RetrievalResult:
        question = (question or "").strip()
        sid = detect_scheme(question, last_scheme)
        fld = detect_field(question)
        if not question:
            return RetrievalResult(found=False, scheme_id=sid, field=fld)

        qvec = embedder.embed_query(question, self.embed_fn)
        where = {"source_id": sid} if sid else None
        hits = self._query(qvec, where)
        hits, boosted = self._boost(hits, sid, fld, qvec)

        if not hits:
            return RetrievalResult(found=False, scheme_id=sid, field=fld)

        top = hits[0]
        best = max(h["similarity"] for h in hits)
        # A boosted exact fact for a named scheme + field is trusted even if the
        # raw similarity is modest; otherwise require the threshold.
        found = best >= self.threshold or (boosted and sid is not None)
        meta = top["metadata"]
        return RetrievalResult(
            found=found,
            chunks=hits,
            citation_url=meta.get("url") if found else None,
            citation_title=meta.get("scheme_name") if found else None,
            last_updated=meta.get("fetched_at") if found else None,
            scheme_id=sid or (meta.get("source_id") if found else None),
            field=fld,
            top_similarity=best,
        )


# Convenience module-level API ------------------------------------------------ #

_default: Retriever | None = None


def get_retriever() -> Retriever:
    global _default
    if _default is None:
        _default = Retriever()
    return _default


def search(question: str, last_scheme: str | None = None) -> RetrievalResult:
    return get_retriever().search(question, last_scheme)


def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    p = argparse.ArgumentParser(description="Phase 4 — Retrieval (debug)")
    p.add_argument("question")
    p.add_argument("--last-scheme", default=None)
    p.add_argument("--data-dir", default=None)
    args = p.parse_args()

    r = Retriever(data_dir=args.data_dir).search(args.question, args.last_scheme)
    print(f"\nQuestion : {args.question}")
    print(f"Scheme   : {r.scheme_id}   Field: {r.field}")
    print(f"Found    : {r.found}   (top similarity {r.top_similarity:.3f})")
    print(f"Citation : {r.citation_title} — {r.citation_url}")
    print(f"Updated  : {r.last_updated}\n")
    for i, h in enumerate(r.chunks, 1):
        print(f"{i}. [{h['similarity']:.3f}] {h['id']}\n   {h['text'][:160]}")


if __name__ == "__main__":
    main()
