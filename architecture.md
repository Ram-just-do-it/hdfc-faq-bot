# Architecture — Groww MF FAQ Assistant (HDFC Mutual Fund)

Based on [PRD.md](./PRD.md). This is a demo RAG system. Each RAG stage is a **separate module and a separate build phase**, so you can build, run and demo each one on its own.

> **Status (29 Nov 2026): all phases 0–7 are built and unit-tested, plus Vercel deployment support** (145 tests pass offline on synthetic fixtures). Not yet verified against the live Groww pages, the real MiniLM model or Groq. See **§10 As-built notes** for where the build differs from the original design.

---

## 1. High-level view

```
                 ┌──────────────────── OFFLINE (ingestion pipeline) ─────────────────────┐
                 │                                                                        │
  5 fixed URLs → │  Phase 1: LOADING → Phase 2: CHUNKING → Phase 3: EMBEDDING → ChromaDB  │
                 │  (fetch + clean)    (sections + facts)   (all-MiniLM-L6-v2)  (persist) │
                 └────────────────────────────────────────────────────────────────────────┘

                 ┌──────────────────── ONLINE (per question) ────────────────────────────┐
  User question  │                                                                        │
  (Chat UI) ───► │  Guardrail 1: PII filter ──► Guardrail 2: intent classifier           │
                 │        │ blocked                 │ advice / performance / out-of-scope │
                 │        ▼                         ▼                                     │
                 │   "Remove personal info"     Refusal template + educational link       │
                 │                                                                        │
                 │        factual ──► Phase 4: RETRIEVAL (ChromaDB top-k, scheme filter)  │
                 │                         │                                              │
                 │                         ▼                                              │
                 │               Phase 5: GENERATION (Groq LLM, grounded prompt)          │
                 │                         │                                              │
                 │                         ▼                                              │
                 │               Guardrail 3: output validator                            │
                 │               (≤3 sentences, 1 citation, no advice words, date line)   │
                 └─────────────────────────┬──────────────────────────────────────────────┘
                                           ▼
                                   Answer card in UI
```

## 2. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Best RAG ecosystem |
| Loading | `httpx` + `BeautifulSoup4` (fallback: `playwright`) | Groww pages may be JS-rendered |
| Chunking | Custom Python (structure-aware) | Small fixed corpus with known fields |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` | Given; fast, local, 384-dim |
| Vector DB | ChromaDB (`PersistentClient`, cosine) | Given; zero-ops, local |
| LLM | Groq API, model `qwen/qwen3.8-27b` (configurable) | Given; very low latency |
| Backend API | FastAPI | Simple `/chat` endpoint |
| Frontend | Single-page HTML + Tailwind (CDN) + vanilla JS | Clean Groww-style UI, no build step |
| Config | `.env` via `python-dotenv` | Keeps the API key out of the code |

> ⚠️ Confirm the exact model ID in the Groq console (https://console.groq.com). Keep it in `.env` as `GROQ_MODEL` so you can swap it without code changes.

## 3. Folder structure

```
GrowwChatbot/
├── Problemstatement.txt
├── PRD.md
├── architecture.md
├── .env.example            # GROQ_API_KEY, GROQ_MODEL, CHROMA_DIR
├── requirements.txt
├── config/
│   └── sources.yaml        # the 5 URLs + scheme names + types (single source of truth)
├── data/
│   ├── raw/                # Phase 1 output: raw HTML per URL
│   ├── clean/              # Phase 1 output: cleaned JSON per URL
│   ├── chunks/chunks.jsonl # Phase 2 output
│   └── chroma/             # Phase 3 output: vector store
├── src/
│   ├── phase1_loading/loader.py
│   ├── phase2_chunking/chunker.py
│   ├── phase3_embedding/embedder.py
│   ├── phase4_retrieval/retriever.py
│   ├── phase5_generation/
│   │   ├── prompts.py
│   │   └── generator.py
│   ├── guardrails/
│   │   ├── pii_filter.py
│   │   ├── intent_classifier.py
│   │   └── output_validator.py
│   └── api/main.py         # FastAPI app: /chat, /health, serves UI
├── ui/index.html           # chat UI
├── eval/
│   ├── golden_set.jsonl    # ~25 Q&A + expected URL + expected behaviour
│   └── run_eval.py
└── scripts/
    └── ingest.py           # runs phases 1→3 end to end
```

## 4. Phase-by-phase design

### Phase 0 — Setup
- Create venv, `requirements.txt`, `.env` (from `.env.example`).
- `config/sources.yaml` holds the 5 URLs. This is the **only** list the loader reads.

```yaml
amc: HDFC Mutual Fund
sources:
  - id: hdfc_amc
    type: amc_overview
    name: HDFC Mutual Fund
    url: https://groww.in/mutual-funds/amc/hdfc-mutual-funds
  - id: hdfc_large_cap
    type: large_cap
    name: HDFC Large Cap Fund Direct Growth
    url: https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth
  - id: hdfc_flexi_cap
    type: flexi_cap
    name: HDFC Flexi Cap Direct Plan Growth
    url: https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth
  - id: hdfc_elss
    type: elss
    name: HDFC ELSS Tax Saver Fund Direct Plan Growth
    url: https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth
  - id: hdfc_mid_cap
    type: mid_cap
    name: HDFC Mid Cap Fund Direct Growth
    url: https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth
```

---

### Phase 1 — LOADING
**Goal:** Get clean text out of exactly 5 pages.

1. For each URL in `sources.yaml`, run `GET` with a normal browser User-Agent and a polite delay. **Never follow `<a href>` links.**
2. Save raw HTML → `data/raw/<id>.html` with `fetched_at` (ISO date).
3. Extract content, per field, first hit wins (*as built*):
   - **a.** Visible text via BeautifulSoup: label/value pairs exactly as displayed ("Expense ratio" → "0.71%"). Drop `nav`, `footer`, `header`, `script`, `style`, and "similar funds" / "download app" sections.
   - **b.** Embedded page JSON (`<script id="__NEXT_DATA__">`) fills gaps. It is searched only inside the object that best matches this scheme's name; subtrees named similar/peer/other/returns/holdings are skipped. Numbers are formatted (0.68 → "0.68%", 500 → "₹500"); a numeric AUM is left empty because its unit can't be confirmed.
   - **c.** If fewer than 3 fields are found (client-rendered page), render with Playwright headless and repeat a–b.
   - Visible text comes first because it is already in display format; the JSON is the fallback.
4. Output `data/clean/<id>.json`:
```json
{ "id": "hdfc_mid_cap", "name": "...", "url": "...", "fetched_at": "2026-11-29",
  "fields": { "expense_ratio": "...", "exit_load": "...", "min_sip": "...", "benchmark": "...", "riskometer": "...", "lock_in": "..." },
  "sections": [ { "heading": "Fund details", "text": "..." }, ... ] }
```

**Demo checkpoint:** print a table of extracted fields per scheme.

---

### Phase 2 — CHUNKING
**Chosen strategy: structure-aware hybrid chunking.** The corpus is small and highly structured, so plain fixed-size chunks would split facts like "Exit load: 1% if redeemed within 1 year" across chunks.

Two chunk types:

| Type | What | Example text | Why |
|---|---|---|---|
| **Fact chunk** | One key field = one chunk, with the scheme name written into the text | "HDFC Mid Cap Fund Direct Growth — Expense ratio: 0.xx%." | Sharp matches for the most common questions |
| **Section chunk** | Each page section, split with a recursive splitter at ~200 words, 40-word overlap | "About the fund … investment objective …" | Covers long-tail questions (objective, fund manager, AMC info) |

- Size rule: keep every chunk **≤ ~220 words**, because MiniLM truncates input at about 256 tokens.
- Always prefix the scheme name, so "expense ratio" chunks from different funds don't look identical to the embedder.
- **Metadata on every chunk:**
```json
{ "chunk_id": "hdfc_mid_cap::fact::expense_ratio", "source_id": "hdfc_mid_cap",
  "scheme_name": "HDFC Mid Cap Fund Direct Growth", "scheme_type": "mid_cap",
  "field": "expense_ratio", "chunk_type": "fact", "url": "https://groww.in/...",
  "fetched_at": "2026-11-29" }
```
- Output: `data/chunks/chunks.jsonl` (about 60–120 chunks in total).

**Demo checkpoint:** show the chunk count per source and 3 sample chunks.

---

### Phase 3 — EMBEDDING (+ indexing)
1. Load `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")`.
2. Encode all chunk texts with `normalize_embeddings=True` (384-dim).
3. Upsert into ChromaDB:
```python
client = chromadb.PersistentClient(path="data/chroma")
col = client.get_or_create_collection("hdfc_mf_faq", metadata={"hnsw:space": "cosine"})
col.upsert(ids=chunk_ids, embeddings=vecs, documents=texts, metadatas=metas)
```
4. Make it idempotent: re-running `scripts/ingest.py` rebuilds the collection.

**Demo checkpoint:** run a raw similarity query ("ELSS lock-in") and print the top 3 chunks with scores.

---

### Phase 4 — RETRIEVAL
1. **Scheme detection** (rule-based): match aliases in the query → `source_id`.
   - e.g. `"mid cap" → hdfc_mid_cap`, `"elss" | "tax saver" → hdfc_elss`, `"flexi" | "equity fund" → hdfc_flexi_cap`, `"large cap" | "top 100" → hdfc_large_cap`.
   - Follow-ups ("and its exit load?") reuse the last scheme from the session.
2. **Query embedding** with the same MiniLM model.
3. **Chroma query:** `n_results=5`, with `where={"source_id": ...}` when a scheme is detected (otherwise search all).
4. **Score threshold:** if the best cosine similarity is below about 0.35, return "not found in sources". Don't call the LLM.
5. **Citation selection:** the citation URL = the `url` of the **top-ranked chunk**. This is decided in code, not by the LLM, so it's always a valid corpus URL.
6. `last_updated` = `fetched_at` of that chunk.

Output to Phase 5: `{context_chunks[≤5], citation_url, citation_title, last_updated}`.

---

### Phase 5 — GENERATION (Groq LLM)
- Client: `groq` Python SDK, `model=os.getenv("GROQ_MODEL")`, `temperature=0`, `max_tokens≈200`.
- If the model emits reasoning/`<think>` text, strip it (or set the Groq reasoning option to hidden, if supported).

**System prompt (core):**
```
You are a facts-only FAQ assistant for HDFC Mutual Fund schemes listed on Groww.
Rules:
1. Answer ONLY from the CONTEXT. If the answer is not in the context, reply exactly: NOT_FOUND.
2. Maximum 3 sentences. Plain, neutral language.
3. Never give advice, opinions, recommendations, or suitability statements.
4. Never calculate, compare or predict returns.
5. Do not include links or dates; the system adds them.
CONTEXT:
{chunks}
QUESTION: {question}
```

**Response assembly (in code):**
```
{llm_answer}
Source: {citation_title} — {citation_url}
Last updated from sources: {last_updated}
```

---

### Guardrails (cross-cutting)

**G1 — PII filter (runs first, before logging, retrieval or the LLM)**

| PII | Pattern (indicative) |
|---|---|
| PAN | `[A-Z]{5}[0-9]{4}[A-Z]` |
| Aadhaar | `\b\d{4}\s?\d{4}\s?\d{4}\b` |
| Phone (IN) | `(\+91[\s-]?)?[6-9]\d{9}` |
| Email | standard email regex |
| OTP | `\b(otp|code)\b.*\b\d{4,8}\b` |
| Account / folio no. | `\b\d{9,18}\b` plus words like "account" or "folio" |

On a match → reply: *"For your safety, please don't share personal details like PAN, Aadhaar, phone, email, OTPs or account numbers. Ask your question without them."* Nothing is stored.

**G2 — Intent classifier** (rules first; an optional small LLM call for edge cases)

| Intent | Signals | Action |
|---|---|---|
| `factual` | expense ratio, exit load, SIP, lock-in, benchmark, risk, NAV date, fund manager, AUM, statement | → Retrieval |
| `advice` | should I, better, best, recommend, worth it, good fund, suitable, buy/sell/switch | Refusal + AMFI link |
| `portfolio` | my portfolio, how much to invest, allocate, rebalance | Refusal + AMFI link |
| `performance` | returns, CAGR, will it grow, compare returns, past performance | "I can't share or compare returns" + scheme page / factsheet link |
| `out_of_scope` | other AMCs, non-MF topics | List of covered schemes + AMC page link |

**G3 — Output validator**
- Trim to ≤ 3 sentences.
- If the answer contains `NOT_FOUND` → "I couldn't find that in the official sources I use." + the most relevant page link.
- Regex block for advisory or performance words (`recommend|should invest|best fund|good choice|will give|returns of \d`). If any are found → replace with the refusal.
- Make sure exactly one URL is present (the one from Phase 4) and the "Last updated from sources" line is there.

---

### Phase 6 — API & UI

**API (FastAPI)**
- `POST /chat` → `{ "message": "...", "session_id": "..." }` → `{ "answer", "source_url", "source_title", "last_updated", "type": "answer|refusal|pii_block|not_found" }`
- `GET /health`
- `GET /` serves `ui/index.html`
- Sessions are in memory and store only the last scheme detected (no message history persisted).

**UI (`ui/index.html`)**
```
┌──────────────────────────────────────────────────┐
│  ● groww-style logo   HDFC MF FAQ Assistant      │  ← header
├──────────────────────────────────────────────────┤
│                                                  │
│   👋 Hi! Ask me facts about HDFC Mutual Fund     │  ← empty state
│      schemes.                                    │
│   [Expense ratio of HDFC Mid Cap?]               │  ← 3 example chips
│   [Lock-in for HDFC ELSS Tax Saver?]             │
│   [Minimum SIP for HDFC Flexi Cap?]              │
│   Facts-only. No investment advice.              │
│                                                  │
│   (chat thread: user bubbles right, answer cards │
│    left with 🔗 source + "Last updated…")         │
├──────────────────────────────────────────────────┤
│ [ Ask about expense ratio, exit load, SIP…  ] ➤  │  ← fixed bottom input
│ Facts from public scheme pages only. Not advice. │  ← disclaimer
└──────────────────────────────────────────────────┘
```
- Groww-like palette: white background, green accent (#00D09C-style), dark-grey text, rounded-xl cards, Inter font.
- A typing indicator while waiting; Enter to send; mobile responsive.
- Client-side PII check as well (a warning before sending). The server check is the one that counts.

---

### Phase 7 — EVALUATION
`eval/golden_set.jsonl` holds about 25 cases, with fields `question`, `expected_type`, `expected_url`, `must_contain`:
- 15 factual (3 per scheme/AMC: expense ratio, exit load, min SIP, benchmark, riskometer, ELSS lock-in)
- 4 advice/portfolio → expect a refusal
- 2 performance → expect a link and no numbers
- 2 PII → expect a block
- 2 out-of-scope/unknown → expect "not found"

`run_eval.py` reports: accuracy, citation validity, refusal rate, PII block rate, sentence-count compliance. These map to the PRD §11 metrics.

## 5. Request flow (sequence)

```
UI → POST /chat
  → pii_filter(msg)            ── hit → pii_block response
  → intent_classifier(msg)     ── non-factual → refusal response (+ link)
  → retriever.search(msg)      ── low score → not_found response
  → generator.answer(ctx, msg) ── Groq
  → output_validator(answer)
  → assemble(answer + 1 link + last updated) → UI
```

## 6. Config (`.env.example`)
```
GROQ_API_KEY=your_key_here
GROQ_MODEL=qwen/qwen3.8-27b
CHROMA_DIR=data/chroma
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
TOP_K=5
MIN_SIMILARITY=0.35
EDU_LINK=https://www.amfiindia.com/investor-corner
```

## 7. `requirements.txt`
```
fastapi
uvicorn[standard]
httpx
beautifulsoup4
lxml
playwright        # optional fallback loader
sentence-transformers
chromadb
groq
python-dotenv
pyyaml
```

## 8. How to run (target)
```bash
pip install -r requirements.txt
cp .env.example .env          # add GROQ_API_KEY
python scripts/ingest.py      # Phases 1–3
uvicorn src.api.main:app --reload
# open http://localhost:8000
python eval/run_eval.py       # Phase 7
```

## 9. What you should do next (build order)

1. **Phase 0:** create the folder structure above, `.env`, `sources.yaml`. Get your Groq key and confirm the model ID.
2. **Phase 1:** build `loader.py` and check that all 5 pages give you real field values (this is the riskiest step, because the pages may be JS-rendered).
3. **Phase 2:** build `chunker.py` and inspect `chunks.jsonl` by eye.
4. **Phase 3:** build `embedder.py` and test a raw Chroma query.
5. **Phase 4:** build `retriever.py` with scheme detection and the threshold.
6. **Phase 5 + guardrails:** build the prompt, Groq call, PII filter, intent classifier and validator.
7. **Phase 6:** FastAPI + UI.
8. **Phase 7:** golden set + eval; tune `MIN_SIMILARITY` and the advice keywords.

Each phase is one prompt to your coding agent, e.g. *"Implement Phase 1 (Loading) from architecture.md."*

## 10. As-built notes (29 Nov 2026)

What changed from the design above while building, and why.

| Area | Design said | Built | Why |
|---|---|---|---|
| Generated data folder | `data/` | `DATA_DIR` setting, `.env.example` uses `store/` | `Data/` (docs) and `data/` clash on Mac/Windows |
| Loading order | Page JSON first | Visible text first, JSON fills gaps | Display-formatted values; JSON can hold other funds' data |
| Loading safety | "Don't follow links" | `fetch()` and the browser fallback refuse any URL not in `sources.yaml` | Enforced in code, not just by convention |
| Loading modes | — | `--from-raw` re-extracts saved HTML with no network | Iterate on extraction without hitting the site |
| Retrieval | Top-k + scheme filter | Plus **exact-fact boost**: for "exit load of mid cap", `hdfc_mid_cap::fact::exit_load` is fetched by id and ranked first | Most common questions always hit the right fact |
| Scheme detection | Alias match | Specific scheme beats AMC mention; two schemes named → search all; follow-up only on cue words or short questions | Avoids wrong scheme on comparisons and long new questions |
| Intent order | performance → advice → portfolio | performance → **portfolio → advice** → out_of_scope | "How much should I invest?" is portfolio, not advice |
| Intent: weak verbs | — | buy/sell/redeem count as advice only if no fact is asked | "Exit load if I sell within a year?" stays factual |
| Generation fallback | Error message | **Extractive answer** from the top fact chunk when Groq fails or says NOT_FOUND on an exact fact | Demo keeps working if the API is down |
| Grounding check | — | Every number in the answer must appear in the retrieved chunks; otherwise the extractive answer is used | Stops hallucinated figures |
| Link handling | Strip URLs | Strip URLs and drop short sentences that only carried a link | Avoids stubs like "See for more." |
| Response shape | Text with source lines | JSON with `answer`, `type`, `source_url`, `source_title`, `last_updated`; UI renders them as a card | Cleaner UI; CLI still prints the full text |
| UI | Tailwind CDN | Plain CSS in one file | No external dependency except the optional Inter font |
| Evaluation | Values in golden set | Golden set stores **(scheme, field)**; expected value is read from `clean/*.json` at run time | Never goes stale after re-ingest |
| Evaluation modes | — | `--offline` (hash embedder + extractive answers) for CI / no-key machines | Tests run anywhere |
| Embedding runtime | sentence-transformers (PyTorch) | **ONNX all-MiniLM-L6-v2 via ChromaDB** by default (`EMBED_BACKEND`); PyTorch optional | Same model, ~1/5 the install size; fits Vercel's 500 MB limit |
| Chunk size | ≤200 words, 40 overlap | **≤150 words, 30 overlap**; over-long inputs are trimmed before embedding | The ONNX model raises an error above 256 tokens |
| Sessions | Server memory | Browser sends `last_scheme` back; server memory is a fallback | Serverless instances don't share memory |
| Public hardening | — | Per-visitor + global daily rate limits, API docs off, "not affiliated" note in the UI | Protects the Groq quota; avoids looking like an official Groww/HDFC product |
| Hosting | Local uvicorn | Root `app.py` for Vercel; index committed in `store/chroma` and copied to `/tmp` at runtime | Vercel's filesystem is read-only; see DEPLOY.md |

**Still to verify on a real machine:** live Groww HTML extraction (adjust `LABELS` / `JSON_KEYS` in the loader if fields are missing), the exact Groq model ID, and `MIN_SIMILARITY` with real MiniLM scores.
