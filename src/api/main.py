"""
Phase 6 — API (FastAPI)

Endpoints
  GET  /         -> chat UI (ui/index.html)
  POST /chat     -> {message, session_id?, last_scheme?} -> answer card JSON
  GET  /health   -> {status, chunks, last_updated, models}

Run locally:
  uvicorn app:app --reload --port 8000          (or: uvicorn src.api.main:app)
Deploy:
  Vercel picks up app.py at the project root (see DEPLOY.md).

Serverless-friendly:
  * The browser keeps `last_scheme` and sends it back, so follow-ups ("and its exit load?")
    work even when consecutive requests hit different instances. The in-memory session
    store is only a fallback.
  * The retriever loads lazily on the first request if startup didn't load it.
  * Rate limits are per instance (approximate on serverless) — they protect the Groq quota
    from casual abuse, not a determined attacker.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

from src.guardrails.output_validator import format_date      # noqa: E402
from src.phase3_embedding import embedder                      # noqa: E402
from src.phase4_retrieval.retriever import load_sources        # noqa: E402
from src.phase5_generation.pipeline import answer_question     # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
UI_FILE = ROOT / "ui" / "index.html"
MAX_SESSIONS = 1000
INIT_RETRY_SECONDS = 30

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("faq.api")


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name) or default)
    except ValueError:
        return default


# --------------------------------------------------------------------------- #
# Sessions: in-memory fallback, store ONLY last_scheme (no history, no PII)
# --------------------------------------------------------------------------- #

class SessionStore:
    def __init__(self, max_size: int = MAX_SESSIONS):
        self._data: OrderedDict[str, dict] = OrderedDict()
        self.max_size = max_size

    def get(self, sid: str) -> dict:
        s = self._data.pop(sid, None) or {}
        self._data[sid] = s                      # move to end (most recent)
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)       # evict oldest
        return s

    def __len__(self) -> int:
        return len(self._data)


# --------------------------------------------------------------------------- #
# Rate limiting: sliding window per client + global daily cap
# --------------------------------------------------------------------------- #

class RateLimiter:
    def __init__(self, per_minute: int, per_day: int, global_per_day: int):
        self.per_minute, self.per_day, self.global_per_day = per_minute, per_day, global_per_day
        self._hits: dict[str, deque] = {}
        self._global: deque = deque()
        self._lock = threading.Lock()

    @staticmethod
    def _trim(q: deque, now: float, window: float) -> None:
        while q and now - q[0] > window:
            q.popleft()

    def check(self, key: str, now: float | None = None) -> str | None:
        """Returns None if allowed, else a reason string."""
        now = now if now is not None else time.time()
        with self._lock:
            self._trim(self._global, now, 86400)
            if self.global_per_day and len(self._global) >= self.global_per_day:
                return "daily"
            q = self._hits.setdefault(key, deque())
            self._trim(q, now, 86400)
            if self.per_day and len(q) >= self.per_day:
                return "daily"
            recent = sum(1 for t in q if now - t <= 60)
            if self.per_minute and recent >= self.per_minute:
                return "minute"
            q.append(now)
            self._global.append(now)
            if len(self._hits) > 10000:                       # bound memory
                for k in list(self._hits)[:5000]:
                    self._hits.pop(k, None)
            return None


def default_limiter() -> RateLimiter:
    return RateLimiter(
        per_minute=_int_env("RATE_LIMIT_PER_MINUTE", 10),
        per_day=_int_env("RATE_LIMIT_PER_DAY", 100),
        global_per_day=_int_env("GLOBAL_DAILY_LIMIT", 2000),
    )


def client_key(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# --------------------------------------------------------------------------- #
# Retriever: loaded at startup if possible, otherwise lazily (serverless cold starts)
# --------------------------------------------------------------------------- #

_init_lock = threading.Lock()


def ensure_retriever(app: FastAPI):
    if app.state.retriever is not None:
        return app.state.retriever
    if time.time() - app.state.last_init_attempt < INIT_RETRY_SECONDS:
        return None
    with _init_lock:
        if app.state.retriever is not None:
            return app.state.retriever
        app.state.last_init_attempt = time.time()
        try:
            from src.phase4_retrieval.retriever import Retriever
            r = Retriever()
            r.search("warm up")                       # loads the embedding model now
            app.state.retriever, app.state.startup_error = r, None
            log.info("Retriever ready: %s chunks", r.collection.count())
        except Exception as e:                         # noqa: BLE001
            app.state.startup_error = f"{e.__class__.__name__}: {e}"
            log.error("Retriever not ready — has the index been built and deployed? (%s)", e)
    return app.state.retriever


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not app.state.skip_startup_load:
        ensure_retriever(app)
    yield


docs_on = (os.getenv("ENABLE_API_DOCS") or "").lower() in {"1", "true", "yes"}
app = FastAPI(title="HDFC MF FAQ Assistant", version="1.1", lifespan=lifespan,
              docs_url="/docs" if docs_on else None, redoc_url=None,
              openapi_url="/openapi.json" if docs_on else None)
app.state.retriever = None
app.state.llm = None                  # None -> real Groq; tests inject a fake
app.state.sessions = SessionStore()
app.state.limiter = default_limiter()
app.state.startup_error = None
app.state.last_init_attempt = 0.0
app.state.skip_startup_load = False

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

VALID_SCHEMES = {s["id"] for s in load_sources()}


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #

class ChatRequest(BaseModel):
    message: str = Field(..., max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)
    last_scheme: str | None = Field(default=None, max_length=40)


class ChatReply(BaseModel):
    answer: str
    type: str
    source_url: str | None = None
    source_title: str | None = None
    last_updated: str | None = None
    session_id: str
    last_scheme: str | None = None


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.get("/", include_in_schema=False)
def index():
    if not UI_FILE.exists():
        return JSONResponse({"error": "ui/index.html not found"}, status_code=404)
    return FileResponse(UI_FILE, media_type="text/html")


@app.get("/health")
def health():
    ready = ensure_retriever(app) is not None
    meta = embedder.read_index_meta()
    return {
        "status": "ok" if ready else "not_ready",
        "chunks": meta.get("chunk_count", 0),
        "last_updated": format_date(meta.get("last_fetched_at")),
        "index_built_with": meta.get("embed_model"),
        "query_embedder": embedder.backend_label(),
        "llm_model": os.getenv("GROQ_MODEL"),
        "error": None if ready else app.state.startup_error,
    }


@app.post("/chat", response_model=ChatReply)
def chat(req: ChatRequest, request: Request):
    sid = req.session_id or uuid.uuid4().hex

    limited = app.state.limiter.check(client_key(request))
    if limited:
        msg = ("You're asking questions very quickly. Please wait a minute and try again."
               if limited == "minute" else
               "This demo has reached its question limit for today. Please try again tomorrow.")
        return JSONResponse(status_code=429, content={
            "answer": msg, "type": "rate_limited", "session_id": sid, "last_scheme": req.last_scheme})

    retriever = ensure_retriever(app)
    if retriever is None:
        return JSONResponse(status_code=503, content={
            "answer": "The assistant is starting up or isn't ready yet. Please try again in a moment.",
            "type": "error", "session_id": sid, "last_scheme": req.last_scheme})

    # Prefer the scheme the browser sends back (stateless); fall back to the server session.
    if req.last_scheme in VALID_SCHEMES:
        session = {"last_scheme": req.last_scheme}
    else:
        session = app.state.sessions.get(sid)

    resp = answer_question(req.message, session, retriever=retriever, llm=app.state.llm)
    app.state.sessions.get(sid)["last_scheme"] = session.get("last_scheme")
    return ChatReply(
        answer=resp.answer, type=resp.type, source_url=resp.source_url,
        source_title=resp.source_title, last_updated=resp.last_updated, session_id=sid,
        last_scheme=session.get("last_scheme"))


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path)   # message body is never logged here
    return JSONResponse(status_code=500, content={
        "answer": "Sorry, something went wrong. Please try again.", "type": "error",
        "session_id": ""})
