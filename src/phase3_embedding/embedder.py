"""
Phase 3 — EMBEDDING (+ indexing in ChromaDB)
============================================

Input : <DATA_DIR>/chunks/chunks.jsonl        (written by Phase 2 — Chunking)
Output: <DATA_DIR>/chroma/                    (persistent ChromaDB collection)
        <DATA_DIR>/chroma/index_meta.json     (model, count, built_at, last fetched_at)

- Embeds every chunk with all-MiniLM-L6-v2 (384-dim, normalised).
  Two interchangeable backends for the SAME model (set EMBED_BACKEND):
    onnx                  (default) ChromaDB's ONNX export — no PyTorch, small, deployable
    sentence-transformers PyTorch version (heavier; local use)
  The index must be queried with the backend it was built with (recorded in index_meta.json).
- Stores vectors + text + metadata in a cosine-distance Chroma collection.
- The collection is rebuilt from scratch on every run (idempotent).
- On read-only hosts (Vercel) the index is copied to /tmp before opening.

Run:
    python -m src.phase3_embedding.embedder                       # build index
    python -m src.phase3_embedding.embedder --query "ELSS lock-in" # debug search
    python -m src.phase3_embedding.embedder --data-dir store --query "exit load mid cap" -k 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

import chromadb

log = logging.getLogger("faq.embed")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION = "hdfc_mf_faq"
BATCH_SIZE = 32
ONNX_FILES = ["config.json", "model.onnx", "special_tokens_map.json",
              "tokenizer_config.json", "tokenizer.json", "vocab.txt"]

# An embedding function takes a list of texts and returns a list of vectors.
EmbedFn = Callable[[Sequence[str]], list[list[float]]]


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #

def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


def data_dir(override: str | None = None) -> Path:
    return Path(override or _env("DATA_DIR", "data"))


def chroma_path(override: str | None = None) -> Path:
    return data_dir(override) / "chroma"


def model_name() -> str:
    return _env("EMBED_MODEL", DEFAULT_MODEL)


def collection_name() -> str:
    return _env("CHROMA_COLLECTION", DEFAULT_COLLECTION)


def backend() -> str:
    b = _env("EMBED_BACKEND", "onnx").lower().replace("_", "-")
    return "sentence-transformers" if b in {"st", "sentence-transformers", "torch"} else "onnx"


def backend_label() -> str:
    """Recorded in index_meta.json so a backend mismatch can be detected."""
    return f"all-MiniLM-L6-v2 ({backend()})"


def _writable(p: Path) -> bool:
    try:
        p.mkdir(parents=True, exist_ok=True)
        probe = p / ".write_test"
        probe.write_text("x")
        probe.unlink()
        return True
    except OSError:
        return False


def on_readonly_host() -> bool:
    """Vercel (and similar) deploy code on a read-only filesystem; only /tmp is writable."""
    return bool(os.getenv("VERCEL")) or (os.getenv("READONLY_FS") or "").lower() in {"1", "true", "yes"}


# --------------------------------------------------------------------------- #
# Embedding model — backend 1: ONNX (default, no PyTorch)
# --------------------------------------------------------------------------- #

def onnx_model_dir() -> Path:
    """
    Where the ONNX model files live:
      1. ONNX_MODEL_DIR or ./models/all-MiniLM-L6-v2, if all files are already there
      2. otherwise that folder (downloaded on first use) when it is writable
      3. otherwise /tmp (read-only hosts like Vercel download here on cold start)
    """
    bundled = Path(os.getenv("ONNX_MODEL_DIR") or ROOT / "models" / "all-MiniLM-L6-v2")
    if all((bundled / "onnx" / f).exists() for f in ONNX_FILES):
        return bundled
    if not on_readonly_host() and _writable(bundled):
        return bundled
    return Path(tempfile.gettempdir()) / "onnx_models" / "all-MiniLM-L6-v2"


def _model_complete(folder: Path) -> bool:
    """All model files present and model.onnx not obviously truncated."""
    onnx = folder / "onnx"
    if not all((onnx / f).exists() for f in ONNX_FILES):
        return False
    return (onnx / "model.onnx").stat().st_size > 10 * 1024 * 1024     # real file is ~90 MB


def _new_onnx_ef():
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
    return ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])


def _download_atomically(final: Path) -> None:
    """
    Download + extract into a private staging folder, then rename it into place.
    A download interrupted half-way (e.g. a serverless timeout) therefore never
    leaves a half-written model where the next request would find it.
    """
    staging = final.parent / f".staging-{os.getpid()}-{os.urandom(4).hex()}"
    shutil.rmtree(staging, ignore_errors=True)
    ef = _new_onnx_ef()
    ef.DOWNLOAD_PATH = str(staging)
    if hasattr(ef, "_download_model_if_not_exists"):
        ef._download_model_if_not_exists()
    else:                                              # older/newer chromadb: a first call downloads
        ef(["warm up"])
    archive = staging / "onnx.tar.gz"
    if archive.exists():
        archive.unlink()                               # save ~80 MB of /tmp space
    if not _model_complete(staging):
        shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError("ONNX model download did not complete")
    final.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(final, ignore_errors=True)
    try:
        staging.rename(final)
    except OSError:                                    # another worker finished first
        shutil.rmtree(staging, ignore_errors=True)


@lru_cache(maxsize=1)
def get_onnx_ef():
    """
    Load the ONNX MiniLM model, downloading it safely if needed.
    If the files on disk are corrupt (they fail to load), delete them and
    download once more. Exceptions are not cached, so a later call retries.
    """
    folder = onnx_model_dir()
    for attempt in (1, 2):
        if not _model_complete(folder):
            log.info("Downloading ONNX MiniLM model to %s …", folder)
            _download_atomically(folder)
        ef = _new_onnx_ef()
        ef.DOWNLOAD_PATH = str(folder)                 # instance override of the cache folder
        try:
            ef(["warm up"])                            # forces the model to load now
            log.info("ONNX MiniLM model ready: %s", folder)
            return ef
        except Exception as e:                         # noqa: BLE001 — corrupt / partial files
            log.warning("ONNX model at %s failed to load (%s: %s); re-downloading",
                        folder, e.__class__.__name__, str(e)[:120])
            shutil.rmtree(folder, ignore_errors=True)
            if attempt == 2:
                raise


def _normalise(v) -> list[float]:
    v = [float(x) for x in v]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _onnx_embed(texts: Sequence[str]) -> list[list[float]]:
    ef = get_onnx_ef()
    try:
        return [_normalise(v) for v in ef(list(texts))]
    except ValueError:
        # The ONNX model refuses inputs over 256 tokens. Embed one by one, trimming long ones.
        out = []
        for t in texts:
            words = t.split()
            while True:
                try:
                    out.append(_normalise(ef([" ".join(words)])[0]))
                    break
                except ValueError:
                    if len(words) <= 8:
                        raise
                    words = words[: int(len(words) * 0.85)]
        return out


# --------------------------------------------------------------------------- #
# Embedding model — backend 2: sentence-transformers (PyTorch)
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def get_model(name: str | None = None):
    """Load the sentence-transformer once (first run downloads ~90 MB)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name or model_name())


def _st_embed(texts: Sequence[str]) -> list[list[float]]:
    vecs = get_model().encode(
        list(texts),
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > BATCH_SIZE,
        convert_to_numpy=True,
    )
    return vecs.tolist()


def embed(texts: Sequence[str]) -> list[list[float]]:
    """all-MiniLM-L6-v2, L2-normalised (cosine-ready), using the configured backend."""
    if not texts:
        return []
    return _st_embed(texts) if backend() == "sentence-transformers" else _onnx_embed(texts)


def embed_query(text: str, embed_fn: EmbedFn | None = None) -> list[float]:
    """Embed a single query with the same model used for the chunks."""
    return (embed_fn or embed)([text])[0]


# --------------------------------------------------------------------------- #
# Chroma helpers
# --------------------------------------------------------------------------- #

def _readonly_copy(src: Path) -> Path:
    """Copy a committed index to /tmp so Chroma can open it on a read-only host."""
    tag = hashlib.md5(str(src.resolve()).encode()).hexdigest()[:8]
    dst = Path(tempfile.gettempdir()) / f"chroma_{tag}"
    if not dst.exists():
        tmp = dst.with_name(dst.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp)
        tmp.rename(dst)
        log.info("Copied Chroma index %s -> %s", src, dst)
    return dst


def get_client(path: Path | str | None = None) -> chromadb.ClientAPI:
    p = Path(path) if path else chroma_path()
    if on_readonly_host() and p.exists():
        p = _readonly_copy(p)
    else:
        p.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(p))


def read_index_meta(path: Path | str | None = None) -> dict:
    p = (Path(path) if path else chroma_path()) / "index_meta.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def get_collection(client: chromadb.ClientAPI | None = None, name: str | None = None):
    """Open the existing collection (used by Phase 4 — Retrieval)."""
    client = client or get_client()
    return client.get_collection(name or collection_name())


def load_chunks(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run Phase 2 (Chunking) first.")
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not chunks:
        raise ValueError(f"{path} is empty.")
    return chunks


def _chroma_safe(meta: dict) -> dict:
    """Chroma metadata values must be str/int/float/bool (no None, lists, dicts)."""
    out = {}
    for k, v in meta.items():
        if v is None:
            out[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = json.dumps(v, ensure_ascii=False)
    return out


# --------------------------------------------------------------------------- #
# Build index
# --------------------------------------------------------------------------- #

def build_index(
    chunks: list[dict],
    client: chromadb.ClientAPI,
    embed_fn: EmbedFn | None = None,
    name: str | None = None,
    model_label: str | None = None,
) -> dict:
    """(Re)create the collection and add all chunks. Returns index metadata."""
    embed_fn = embed_fn or embed
    name = name or collection_name()

    ids = [c["id"] for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk ids — re-run Phase 2.")
    texts = [c["text"] for c in chunks]
    metas = [_chroma_safe(c.get("metadata", {})) for c in chunks]

    try:
        client.delete_collection(name)
    except Exception:
        pass  # first run: nothing to delete
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})

    for i in range(0, len(chunks), BATCH_SIZE):
        batch_texts = texts[i:i + BATCH_SIZE]
        col.add(
            ids=ids[i:i + BATCH_SIZE],
            embeddings=embed_fn(batch_texts),
            documents=batch_texts,
            metadatas=metas[i:i + BATCH_SIZE],
        )

    fetched = sorted({m.get("fetched_at", "") for m in metas if m.get("fetched_at")})
    return {
        "collection": name,
        "embed_model": model_label or backend_label(),
        "chunk_count": col.count(),
        "sources": sorted({m.get("source_id", "") for m in metas}),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "last_fetched_at": fetched[-1] if fetched else "",
    }


def run(data_dir_override: str | None = None, embed_fn: EmbedFn | None = None,
        model_label: str | None = None) -> dict:
    ddir = data_dir(data_dir_override)
    chunks = load_chunks(ddir / "chunks" / "chunks.jsonl")
    print(f"Loaded {len(chunks)} chunks from {ddir / 'chunks' / 'chunks.jsonl'}")
    print(f"Embedding with {model_label or backend_label()} …")

    client = get_client(ddir / "chroma")
    meta = build_index(chunks, client, embed_fn=embed_fn, model_label=model_label)

    meta_path = ddir / "chroma" / "index_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Indexed {meta['chunk_count']} chunks into collection '{meta['collection']}'")
    print(f"Sources: {', '.join(meta['sources'])}")
    print(f"Wrote {meta_path}")
    return meta


# --------------------------------------------------------------------------- #
# Debug search (Phase 4 builds the real retriever on top of this)
# --------------------------------------------------------------------------- #

def debug_query(question: str, k: int = 3, data_dir_override: str | None = None,
                embed_fn: EmbedFn | None = None, where: dict | None = None) -> list[dict]:
    col = get_collection(get_client(chroma_path(data_dir_override)))
    res = col.query(
        query_embeddings=[embed_query(question, embed_fn)],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                    res["metadatas"][0], res["distances"][0]):
        hits.append({"id": cid, "text": doc, "metadata": meta, "similarity": round(1 - dist, 4)})
    return hits


def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    p = argparse.ArgumentParser(description="Phase 3 — Embedding + ChromaDB index")
    p.add_argument("--data-dir", default=None, help="Defaults to $DATA_DIR or 'data'")
    p.add_argument("--query", default=None, help="Run a debug similarity search instead of building")
    p.add_argument("-k", type=int, default=3, help="Results to show for --query")
    args = p.parse_args()

    if args.query:
        print(f"\nQuery: {args.query}\n")
        for i, h in enumerate(debug_query(args.query, args.k, args.data_dir), 1):
            print(f"{i}. [{h['similarity']:.3f}] {h['id']}")
            print(f"   {h['text'][:200]}{'…' if len(h['text']) > 200 else ''}\n")
    else:
        run(args.data_dir)


if __name__ == "__main__":
    main()
