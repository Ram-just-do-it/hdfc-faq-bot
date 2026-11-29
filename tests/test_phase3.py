"""
Tests for Phase 3 — Embedding. Run: pytest tests/test_phase3.py -v

Most tests use a tiny deterministic "bag-of-words" embedder so they run offline
and fast. The last test uses the real all-MiniLM-L6-v2 model and is skipped
automatically if the model can't be loaded (e.g. no internet on first run).
"""

import hashlib
import json
import math
import re
from pathlib import Path

import pytest

from src.phase2_chunking.chunker import run as run_chunker
from src.phase3_embedding import embedder

FIXTURES = Path(__file__).parent / "fixtures" / "clean"
DIM = 384


def fake_embed(texts):
    """Hashing bag-of-words embedder, L2-normalised. Offline stand-in for MiniLM."""
    out = []
    for t in texts:
        v = [0.0] * DIM
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


@pytest.fixture()
def built(tmp_path):
    (tmp_path / "clean").mkdir()
    for p in FIXTURES.glob("*.json"):
        (tmp_path / "clean" / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    chunks = run_chunker(str(tmp_path), samples=0)
    meta = embedder.run(str(tmp_path), embed_fn=fake_embed, model_label="fake-bow")
    return tmp_path, chunks, meta


def test_count_matches_chunks(built):
    tmp, chunks, meta = built
    col = embedder.get_collection(embedder.get_client(tmp / "chroma"))
    assert col.count() == len(chunks) == meta["chunk_count"]


def test_index_meta_written(built):
    tmp, _, meta = built
    saved = json.loads((tmp / "chroma" / "index_meta.json").read_text())
    assert saved["chunk_count"] == meta["chunk_count"]
    assert saved["last_fetched_at"] == "2026-11-29"
    assert len(saved["sources"]) == 5


def test_metadata_roundtrip(built):
    tmp, _, _ = built
    col = embedder.get_collection(embedder.get_client(tmp / "chroma"))
    got = col.get(ids=["hdfc_mid_cap::fact::exit_load"], include=["metadatas", "documents"])
    m = got["metadatas"][0]
    assert m["source_id"] == "hdfc_mid_cap"
    assert m["url"] == "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
    assert m["field"] == "exit_load"
    assert "Exit load" in got["documents"][0]


def test_rebuild_is_idempotent(built):
    tmp, chunks, _ = built
    embedder.run(str(tmp), embed_fn=fake_embed, model_label="fake-bow")
    col = embedder.get_collection(embedder.get_client(tmp / "chroma"))
    assert col.count() == len(chunks)  # no duplicates after a second run


def test_query_elss_lock_in(built):
    tmp, _, _ = built
    hits = embedder.debug_query("ELSS lock-in period", k=3, data_dir_override=str(tmp),
                                embed_fn=fake_embed)
    assert hits[0]["id"] == "hdfc_elss::fact::lock_in"
    assert 0 < hits[0]["similarity"] <= 1


def test_query_with_source_filter(built):
    tmp, _, _ = built
    hits = embedder.debug_query("expense ratio", k=5, data_dir_override=str(tmp),
                                embed_fn=fake_embed, where={"source_id": "hdfc_mid_cap"})
    assert all(h["metadata"]["source_id"] == "hdfc_mid_cap" for h in hits)
    assert hits[0]["id"] == "hdfc_mid_cap::fact::expense_ratio"


def test_missing_chunks_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        embedder.run(str(tmp_path), embed_fn=fake_embed)


def test_real_minilm_model(built):
    """Real model check — skipped if all-MiniLM-L6-v2 can't be loaded."""
    try:
        vec = embedder.embed(["HDFC ELSS lock-in period"])[0]
    except Exception as e:  # no internet / model not cached
        pytest.skip(f"MiniLM not available: {e.__class__.__name__}")
    assert len(vec) == 384
    assert abs(sum(x * x for x in vec) - 1.0) < 1e-3  # normalised

    tmp, _, _ = built
    embedder.run(str(tmp))  # rebuild with the real model
    hits = embedder.debug_query("ELSS lock-in", k=3, data_dir_override=str(tmp))
    assert "hdfc_elss::fact::lock_in" in [h["id"] for h in hits]


# ---------------- ONNX backend + read-only hosts (deployment) ---------------- #

class FakeOnnxEF:
    """Mimics chromadb's ONNX embedder: raises ValueError for inputs over the token limit."""
    def __init__(self, max_words=50):
        self.max_words, self.calls = max_words, 0

    def __call__(self, texts):
        self.calls += 1
        if any(len(t.split()) > self.max_words for t in texts):
            raise ValueError("Document length is greater than the max tokens")
        return fake_embed(texts)


def test_default_backend_is_onnx(monkeypatch):
    monkeypatch.delenv("EMBED_BACKEND", raising=False)
    assert embedder.backend() == "onnx"
    assert embedder.backend_label() == "all-MiniLM-L6-v2 (onnx)"
    monkeypatch.setenv("EMBED_BACKEND", "sentence-transformers")
    assert embedder.backend() == "sentence-transformers"


def test_onnx_trims_over_long_inputs(monkeypatch):
    fake = FakeOnnxEF(max_words=50)
    monkeypatch.setattr(embedder, "get_onnx_ef", lambda: fake)
    monkeypatch.delenv("EMBED_BACKEND", raising=False)
    vecs = embedder.embed(["short text", "word " * 120, "another short one"])
    assert len(vecs) == 3
    assert all(abs(sum(x * x for x in v) - 1) < 1e-6 for v in vecs)   # normalised


def test_onnx_model_dir_uses_tmp_on_readonly_host(monkeypatch, tmp_path):
    monkeypatch.setenv("ONNX_MODEL_DIR", str(tmp_path / "missing_model"))
    monkeypatch.setenv("VERCEL", "1")
    assert str(embedder.onnx_model_dir()).startswith(__import__("tempfile").gettempdir())
    # a complete bundled model folder is always preferred
    onnx = tmp_path / "bundled" / "onnx"
    onnx.mkdir(parents=True)
    for f in embedder.ONNX_FILES:
        (onnx / f).write_text("x")
    monkeypatch.setenv("ONNX_MODEL_DIR", str(tmp_path / "bundled"))
    assert embedder.onnx_model_dir() == tmp_path / "bundled"


def test_index_opened_from_tmp_copy_on_readonly_host(built, monkeypatch):
    tmp, chunks, _ = built
    monkeypatch.setenv("VERCEL", "1")
    client = embedder.get_client(tmp / "chroma")
    col = embedder.get_collection(client)
    assert col.count() == len(chunks)
    copies = list(Path(__import__("tempfile").gettempdir()).glob("chroma_*"))
    assert copies, "index should have been copied to /tmp"
