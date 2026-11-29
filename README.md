# HDFC Mutual Fund FAQ Assistant (Build Hours 29)

A small **facts-only** FAQ chatbot for HDFC Mutual Fund schemes, built with RAG.
It answers questions like *expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, benchmark* using **only 5 public Groww pages**, with **one source link** and a **"Last updated from sources"** date on every answer, in **≤ 3 sentences**. It refuses advice, portfolio and returns questions, and blocks personal data.

> **Facts-only. No investment advice.** Mutual fund investments are subject to market risks; read all scheme-related documents carefully.

Docs: [PRD.md](PRD.md) · [architecture.md](architecture.md) · [implementation.md](implementation.md) · **[DEPLOY.md](DEPLOY.md)** (going live on Vercel)

---

## Corpus (the only pages ever fetched)

| Scheme | Page |
|---|---|
| HDFC Mutual Fund (AMC) | https://groww.in/mutual-funds/amc/hdfc-mutual-funds |
| HDFC Large Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth |
| HDFC Flexi Cap Direct Plan Growth | https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth |
| HDFC ELSS Tax Saver Fund Direct Plan Growth | https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth |
| HDFC Mid Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth |

Links inside these pages are never followed. The refusal message links to the [AMFI Investor Corner](https://www.amfiindia.com/investor-corner); that page is only linked, never fetched.

## How it works

```
OFFLINE   5 URLs → [1 Loading] → [2 Chunking] → [3 Embedding: all-MiniLM-L6-v2] → ChromaDB

ONLINE    question → PII filter → intent check ─┬─ advice / portfolio / returns / other AMC → polite refusal + link
                                                └─ factual → [4 Retrieval] → [5 Groq LLM] → output check
                                                                         → answer + 1 source + last-updated date
```

| Phase | Module | What it does |
|---|---|---|
| 1 Loading | `src/phase1_loading/loader.py` | Fetches the 5 pages, extracts fields + sections → `data/clean/*.json` |
| 2 Chunking | `src/phase2_chunking/chunker.py` | Fact chunks (one per field), section chunks (≤150 words, 30 overlap), summary chunks |
| 3 Embedding | `src/phase3_embedding/embedder.py` | MiniLM vectors (ONNX by default, no PyTorch; normalised) → ChromaDB cosine collection |
| 4 Retrieval | `src/phase4_retrieval/retriever.py` | Scheme + field detection, filtered search, exact-fact boost, threshold, citation |
| 5 Generation | `src/phase5_generation/` + `src/guardrails/` | PII filter, intent classifier, Groq call, output validator, extractive fallback |
| 6 API + UI | `src/api/main.py`, `ui/index.html` | FastAPI `/chat` + `/health`, chat-style web UI |
| 7 Evaluation | `eval/` | 26-case golden set, PRD scorecard, `eval/report.md` |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                    # requirements.txt = lean runtime only (what Vercel installs)
playwright install chromium                             # only if the loader needs the browser fallback
cp .env.example .env                                    # then add your GROQ_API_KEY
```

`.env` keys:

| Key | Default | Notes |
|---|---|---|
| `GROQ_API_KEY` | — | From https://console.groq.com/keys |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Confirm the exact ID on Groq's Models page |
| `EMBED_BACKEND` | `onnx` | Same MiniLM model either way. `onnx` needs no PyTorch (deployable); `sentence-transformers` is the PyTorch version. Build and query with the same one |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Only used by the PyTorch backend |
| `RATE_LIMIT_PER_MINUTE` / `_PER_DAY` / `GLOBAL_DAILY_LIMIT` | `10` / `100` / `2000` | Protects your Groq quota on a public link |
| `DATA_DIR` | `store` | Generated data folder (avoids clashing with `Data/` on Mac/Windows). Code falls back to `data` if unset |
| `TOP_K` | `5` | Chunks retrieved per question |
| `MIN_SIMILARITY` | `0.35` | Below this the bot says "not found". Tune in Phase 7 |
| `EDU_LINK` | AMFI Investor Corner | Link used in advice refusals |

## Run

```bash
python scripts/ask.py --ping                         # 1. check Groq key + model
python scripts/ingest.py                             # 2. fetch → chunk → embed  (add --skip-load to reuse pages)
python scripts/ask.py "Expense ratio of HDFC Mid Cap?"   # 3. terminal test (no args = chat mode)
uvicorn app:app --reload --port 8000                 # 4. web app → http://localhost:8000
```

## Test & evaluate

```bash
pytest                             # unit tests for phases 1–7 (offline, synthetic fixtures)
python -m src.phase1_loading.loader --from-raw   # re-extract saved pages without the network
python eval/run_eval.py -v         # live scorecard on your real data → eval/report.md
```

PRD targets: factual accuracy ≥ 90%, exactly one valid citation 100%, advice/returns refused 100%, PII blocked 100%, ≤ 3 sentences 100%, 0 hallucinated numbers.

The golden set stores **which field** each question should return (e.g. `hdfc_mid_cap` / `expense_ratio`), not the value itself. The expected value is read from `data/clean/*.json` at run time, so the test set stays correct after every re-ingest. Cases whose field is empty on the page are reported as *skipped*, not failed.

`--offline` runs without the model download or Groq, using a simple embedder and extractive answers. It **rebuilds the index**, so run `python scripts/ingest.py --skip-load` afterwards.

**If a target is missed:**

| Symptom | Fix |
|---|---|
| Factual question answered "not found" | Lower `MIN_SIMILARITY`, or add aliases in `config/sources.yaml` |
| Wrong scheme cited | Add or adjust aliases; check `detect_scheme()` output with `python -m src.phase4_retrieval.retriever "…"` |
| Value missing from answer | Check the field was extracted in Phase 1 (`data/clean/*.json`) |
| Factual question refused | A keyword in `intent_classifier.py` is too broad |
| Advice question answered | Add the phrase to `ADVICE_STRONG_RX` |

## Demo script (≈ 5 minutes)

1. **Open** http://localhost:8000. Point out the welcome line, the 3 example questions, the "Facts-only. No investment advice." badge, and the disclaimer.
2. **Click** "What is the expense ratio of HDFC Mid Cap Fund?" → answer card with the source chip and "Last updated from sources".
3. **Follow-up:** type *"and its exit load?"* → it remembers Mid Cap.
4. **ELSS:** click the lock-in example → shows the ELSS page as its source.
5. **Advice:** *"Should I buy HDFC ELSS?"* → amber facts-only refusal with the AMFI link. No LLM call is made.
6. **Returns:** *"What were the 5-year returns of HDFC Flexi Cap?"* → refuses to give numbers and links the scheme page.
7. **PII:** start typing *"My PAN is ABCDE1234F"* → the red warning appears and Send is disabled. (If it reached the server, it would be blocked there too, and never logged.)
8. **Out of scope:** *"Expense ratio of SBI Bluechip?"* → lists the covered schemes and links the AMC page.
9. **Close** with `eval/report.md` showing the scorecard.

## Going live

See **[DEPLOY.md](DEPLOY.md)**: build the index locally, commit `store/chroma`, push to GitHub, import the repo on Vercel and set the environment variables.

## Limitations

- Knowledge is limited to the 5 pages and is only as fresh as the last `ingest` run. Re-run it to refresh.
- Groww's page layout can change. If Phase 1 stops finding fields, update the loader.
- Statement-download questions (e.g. capital-gains statement) are probably not covered by these pages. The bot says so honestly and links the closest page (PRD open question 1).
- The intent check is rule-based. Unusual phrasings of advice questions may slip through to retrieval; the output validator is the second line of defence.
- Follow-ups work by the browser sending back the last scheme; nothing about the chat is stored on the server.
- Rate limits are per server instance, so on Vercel they are approximate.
- On Vercel the first request after an idle period is slow (model download + index load).

## Project structure

```
BuildHour29/
├── Data/Problemstatement.txt
├── PRD.md · architecture.md · implementation.md · README.md
├── config/sources.yaml
├── src/
│   ├── phase1_loading/   phase2_chunking/   phase3_embedding/
│   ├── phase4_retrieval/ phase5_generation/ guardrails/   api/
├── ui/index.html
├── scripts/ingest.py · scripts/ask.py
├── eval/golden_set.jsonl · eval/run_eval.py · eval/report.md
├── tests/  (test_phase2 … test_phase7, fixtures/clean = SAMPLE data)
└── data/   (generated: raw/ clean/ chunks/ chroma/)
```
