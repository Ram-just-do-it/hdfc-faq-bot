"""
Tests for Phase 6 — API. Run: pytest tests/test_phase6.py -v
Injects the offline retriever + fake LLM so no model download or Groq key is needed.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.phase2_chunking.chunker import run as run_chunker
from src.phase3_embedding import embedder
from src.phase4_retrieval.retriever import Retriever
from tests.test_phase3 import fake_embed
from tests.test_phase5 import echo_llm

FIXTURES = Path(__file__).parent / "fixtures" / "clean"
MID_URL = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p6")
    (tmp / "clean").mkdir()
    for p in FIXTURES.glob("*.json"):
        (tmp / "clean" / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    run_chunker(str(tmp), samples=0)
    embedder.run(str(tmp), embed_fn=fake_embed, model_label="fake-bow")

    main.app.state.retriever = Retriever(embed_fn=fake_embed, data_dir=str(tmp), threshold=0.5)
    main.app.state.llm = echo_llm
    main.app.state.sessions = main.SessionStore()
    main.app.state.limiter = main.RateLimiter(1000, 10000, 100000)
    with TestClient(main.app) as c:
        yield c
    main.app.state.retriever = None
    main.app.state.llm = None


def chat(client, message, session_id=None):
    r = client.post("/chat", json={"message": message, "session_id": session_id})
    assert r.status_code == 200, r.text
    return r.json()


def test_ui_served(client):
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    assert "Facts-only. No investment advice." in html
    assert "Hi! Ask me facts about HDFC Mutual Fund schemes." in html
    for q in ["expense ratio of HDFC Mid Cap", "lock-in period for HDFC ELSS", "minimum SIP for HDFC Flexi Cap"]:
        assert q in html


def test_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok"


def test_factual_answer(client):
    d = chat(client, "Expense ratio of HDFC Mid Cap?")
    assert d["type"] == "answer"
    assert d["source_url"] == MID_URL
    assert d["last_updated"] == "29 Nov 2026"
    assert d["session_id"]


def test_session_follow_up(client):
    first = chat(client, "Exit load of HDFC Mid Cap?")
    second = chat(client, "and its benchmark?", first["session_id"])
    assert second["type"] == "answer" and second["source_url"] == MID_URL


def test_sessions_are_isolated(client):
    chat(client, "Exit load of HDFC Mid Cap?", "s-a")
    other = chat(client, "and its benchmark?", "s-b")      # new session: no last scheme
    assert other["source_url"] != MID_URL or other["type"] != "answer"


def test_refusal_and_pii(client):
    assert chat(client, "Should I buy HDFC ELSS?")["type"] == "refusal"
    d = chat(client, "my phone is 9876543210")
    assert d["type"] == "pii_block" and d["source_url"] is None


def test_validation_errors(client):
    assert client.post("/chat", json={}).status_code == 422
    assert client.post("/chat", json={"message": "x" * 2001}).status_code == 422
    assert chat(client, "   ")["type"] == "invalid"


def test_not_ready_returns_503(client):
    import time
    saved = main.app.state.retriever
    main.app.state.retriever = None
    main.app.state.last_init_attempt = time.time()     # don't try to load a real index
    try:
        r = client.post("/chat", json={"message": "hi"})
        assert r.status_code == 503 and r.json()["type"] == "error"
    finally:
        main.app.state.retriever = saved


def test_session_store_eviction():
    s = main.SessionStore(max_size=2)
    s.get("a")["last_scheme"] = "x"; s.get("b"); s.get("c")
    assert len(s) == 2 and s.get("a") == {}


# ---------------- deployment hardening ---------------- #

def test_demo_note_in_ui(client):
    assert "not affiliated with Groww or HDFC Mutual Fund" in client.get("/").text


def test_stateless_follow_up_with_last_scheme(client):
    first = chat(client, "Exit load of HDFC Mid Cap?", "browser-1")
    assert first["last_scheme"] == "hdfc_mid_cap"
    # new session id (as if another serverless instance) but the browser sends last_scheme
    r = client.post("/chat", json={"message": "and its benchmark?", "session_id": "fresh-instance",
                                   "last_scheme": first["last_scheme"]})
    d = r.json()
    assert d["type"] == "answer" and d["source_url"] == MID_URL


def test_invalid_last_scheme_ignored(client):
    r = client.post("/chat", json={"message": "and its benchmark?", "session_id": "x1",
                                   "last_scheme": "../../etc"})
    assert r.status_code == 200
    d = r.json()
    assert d["last_scheme"] != "../../etc"
    assert not (d["type"] == "answer" and d["source_url"] == MID_URL)   # no scheme carried over


def test_health_reports_embedders(client):
    h = client.get("/health").json()
    assert "index_built_with" in h and "query_embedder" in h


def test_api_docs_disabled_by_default(client):
    assert client.get("/docs").status_code == 404


def test_rate_limit_per_minute(client):
    saved = main.app.state.limiter
    main.app.state.limiter = main.RateLimiter(per_minute=2, per_day=100, global_per_day=1000)
    try:
        h = {"x-forwarded-for": "203.0.113.7"}
        codes = [client.post("/chat", json={"message": "ELSS lock-in?"}, headers=h).status_code
                 for _ in range(3)]
        assert codes == [200, 200, 429]
        d = client.post("/chat", json={"message": "hi"}, headers=h).json()
        assert d["type"] == "rate_limited"
        # a different visitor is not affected
        other = client.post("/chat", json={"message": "ELSS lock-in?"},
                            headers={"x-forwarded-for": "198.51.100.9"})
        assert other.status_code == 200
    finally:
        main.app.state.limiter = saved


def test_rate_limiter_windows():
    rl = main.RateLimiter(per_minute=2, per_day=3, global_per_day=100)
    assert rl.check("a", now=0) is None and rl.check("a", now=1) is None
    assert rl.check("a", now=2) == "minute"
    assert rl.check("a", now=70) is None             # minute window passed
    assert rl.check("a", now=200) == "daily"          # 3 per day used
    g = main.RateLimiter(per_minute=10, per_day=10, global_per_day=2)
    assert g.check("a", now=0) is None and g.check("b", now=0) is None
    assert g.check("c", now=0) == "daily"             # global cap


def test_root_entrypoint_exports_app():
    import app as root_app
    assert root_app.app is main.app
