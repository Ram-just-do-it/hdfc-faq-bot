# Implementation Plan — Groww MF FAQ Assistant (HDFC Mutual Fund)

Phase-wise build plan derived from [architecture.md](./architecture.md) and [PRD.md](./PRD.md).
Rule of thumb: **finish a phase, pass its "Done when" checks, commit, then start the next one.**

## Build status (29 Nov 2026)

| Phase | Code | Tests | Verified on real data? |
|---|---|---|---|
| 0 Setup | `requirements.txt`, `.env.example`, `.gitignore`, `pytest.ini`, `config/sources.yaml`, `src/config.py` | — | — |
| 1 Loading | `src/phase1_loading/loader.py` | `test_phase1.py` (13) | ❌ run `python -m src.phase1_loading.loader` and check the coverage table |
| 2 Chunking | `src/phase2_chunking/chunker.py` | `test_phase2.py` (14) | ❌ |
| 3 Embedding | `src/phase3_embedding/embedder.py`, `scripts/ingest.py` | `test_phase3.py` (8, 1 needs MiniLM) | ❌ |
| 4 Retrieval | `src/phase4_retrieval/retriever.py` | `test_phase4.py` | ❌ tune `MIN_SIMILARITY` |
| 5 Generation | `src/guardrails/*`, `src/phase5_generation/*`, `scripts/ask.py` | `test_phase5.py` | ❌ confirm Groq model ID with `--ping` |
| 6 API + UI | `src/api/main.py`, `ui/index.html` | `test_phase6.py` | Screenshots on sample data ✅ |
| 7 Evaluation | `eval/golden_set.jsonl`, `eval/run_eval.py`, `README.md` | `test_phase7.py` | ❌ run `python eval/run_eval.py -v` |

All 145 tests pass offline on synthetic fixtures. **Deployment:** see [DEPLOY.md](./DEPLOY.md) (Vercel; ONNX embeddings, rate limits, committed index). Differences from this plan are listed in [architecture.md §10](./architecture.md). Generated data lives in `DATA_DIR` (`store/` in `.env.example`), not `data/`.

**Verify on your machine, in order:** `pip install -r requirements-dev.txt` → `cp .env.example .env` (add key) → `python scripts/ask.py --ping` → `python -m src.phase1_loading.loader` → `python scripts/ingest.py --skip-load` → `pytest` → `python eval/run_eval.py -v` → `uvicorn app:app --reload`.

---

## Phase overview

| Phase | Name | RAG stage | Main output | Est. time |
|---|---|---|---|---|
| 0 | Setup | — | Repo skeleton, `.env`, `sources.yaml` | 30 min |
| 1 | Loading | **Loading** | `data/raw/*.html`, `data/clean/*.json` | 2–3 h |
| 2 | Chunking | **Chunking** | `data/chunks/chunks.jsonl` | 1–2 h |
| 3 | Embedding | **Embedding** | `data/chroma/` collection | 1 h |
| 4 | Retrieval | **Retrieval** | `retriever.search()` returning ranked chunks + citation | 1–2 h |
| 5 | Generation + Guardrails | **Generation** | `answer_question()` end-to-end in the terminal | 2–3 h |
| 6 | API + UI | — | FastAPI `/chat` + chat UI | 2–3 h |
| 7 | Evaluation & Demo | — | Golden set, eval report, demo script | 1–2 h |

### Final folder layout

```
BuildHour29/
├── Data/Problemstatement.txt
├── Doc/                      # optional: move PRD/architecture/implementation here later
├── PRD.md
├── architecture.md
├── implementation.md
├── .env.example
├── .env                      # not committed
├── .gitignore
├── requirements.txt
├── README.md
├── config/sources.yaml
├── data/                     # generated pipeline data (lowercase)
│   ├── raw/  clean/  chunks/  chroma/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── phase1_loading/loader.py
│   ├── phase2_chunking/chunker.py
│   ├── phase3_embedding/embedder.py
│   ├── phase4_retrieval/retriever.py
│   ├── phase5_generation/{prompts.py, generator.py, pipeline.py}
│   ├── guardrails/{pii_filter.py, intent_classifier.py, output_validator.py}
│   └── api/main.py
├── ui/index.html
├── scripts/{ingest.py, ask.py}
├── eval/{golden_set.jsonl, run_eval.py}
└── tests/                    # pytest per phase
```

> `Data/` (capital D) holds the project's input docs. `data/` (lowercase) holds generated pipeline output. On macOS/Windows the file system is case-insensitive, so if you want both, rename the generated folder to `store/` and update `config.py`. **Recommended: use `store/` for generated data** to avoid confusion. The rest of this doc says `data/` for consistency with architecture.md.

---

## Phase 0 — Setup

**Goal:** A runnable empty project with config in one place.

### Tasks
- [ ] Create a virtual env: `python -m venv .venv && source .venv/bin/activate` (Windows: `.venv\Scripts\activate`)
- [ ] Create the folder layout above (empty `__init__.py` in each `src/` subfolder).
- [ ] `requirements.txt`:
  ```
  fastapi
  uvicorn[standard]
  httpx
  beautifulsoup4
  lxml
  playwright
  sentence-transformers
  chromadb
  groq
  python-dotenv
  pyyaml
  pytest
  ```
- [ ] `pip install -r requirements.txt` (then optionally `playwright install chromium`).
- [ ] `.env.example`:
  ```
  GROQ_API_KEY=your_key_here
  GROQ_MODEL=qwen/qwen3.8-27b
  EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
  DATA_DIR=data
  CHROMA_COLLECTION=hdfc_mf_faq
  TOP_K=5
  MIN_SIMILARITY=0.35
  EDU_LINK=https://www.amfiindia.com/investor-corner
  ```
- [ ] Copy to `.env`, add your Groq key from https://console.groq.com/keys.
- [ ] **Confirm the model ID** in the Groq console (Models page). Put the exact ID in `GROQ_MODEL`.
- [ ] `.gitignore`: `.venv/`, `.env`, `data/`, `__pycache__/`
- [ ] `config/sources.yaml`: the 5 URLs (copy from architecture.md §4 Phase 0), plus `aliases` per scheme for Phase 4:
  ```yaml
  - id: hdfc_mid_cap
    type: mid_cap
    name: HDFC Mid Cap Fund Direct Growth
    url: https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth
    aliases: ["mid cap", "midcap", "mid-cap", "mid cap opportunities"]
  ```
  Suggested aliases: large cap → `["large cap","largecap","top 100","bluechip"]`; flexi cap → `["flexi cap","flexicap","equity fund"]`; ELSS → `["elss","tax saver","taxsaver","tax saving"]`; AMC → `["hdfc mutual fund","hdfc amc","amc"]`.
- [ ] `src/config.py`: loads `.env` + `sources.yaml` and exposes `SETTINGS` and `SOURCES`.
- [ ] Quick Groq smoke test (`scripts/ask.py --ping`): send "Say OK" and print the reply.

### Done when
- `python -c "from src.config import SOURCES; print(len(SOURCES))"` prints `5`.
- The Groq ping returns a reply.
- `git init` and the first commit are done.

### Prompt for coding agent
> Implement **Phase 0 (Setup)** from implementation.md: create the folder layout, requirements.txt, .env.example, .gitignore, config/sources.yaml with the 5 URLs and aliases, src/config.py, and a `--ping` option in scripts/ask.py that calls Groq with GROQ_MODEL. Don't implement later phases.

---

## Phase 1 — LOADING

**Goal:** Fetch exactly the 5 URLs and turn each into clean, structured JSON.
**Input:** `config/sources.yaml` · **Output:** `data/raw/<id>.html`, `data/clean/<id>.json`

### Tasks
- [ ] `fetch(url) -> str` with `httpx`: browser User-Agent, 20 s timeout, 1–2 s delay between requests, 2 retries.
- [ ] **No crawling:** loop only over `SOURCES`. Never request a URL found inside a page. Add an assert that every fetched URL is in `SOURCES`.
- [ ] Save raw HTML to `data/raw/<id>.html`.
- [ ] `extract(html, source) -> dict`, trying these strategies in order:
  1. **Embedded JSON:** find `<script id="__NEXT_DATA__">`, `json.loads`, and pull scheme fields from it. First inspect the JSON keys manually and write down the paths you find for each field.
  2. **Visible text:** BeautifulSoup; remove `script, style, nav, footer, header, noscript, svg`; collect `h1–h4` headings plus the following text into `sections`; find key-value rows (e.g. "Expense ratio" → value).
  3. **Playwright fallback:** used only if 1 and 2 produce no fields. Render the page, then repeat step 2 on `page.content()`.
- [ ] Normalise fields into this fixed schema (`None` if missing):
  ```
  expense_ratio, exit_load, min_sip, min_lumpsum, lock_in, riskometer,
  benchmark, fund_manager, aum, launch_date, nav_date, fund_category,
  investment_objective, stamp_duty, tax_implication
  ```
  For the AMC page, use: `amc_name, total_schemes, aum, ceo/cio (if present), about`.
- [ ] Write `data/clean/<id>.json` with `id, name, type, url, fetched_at (YYYY-MM-DD), fields, sections[]`.
- [ ] Print a summary table: source × field → ✅/❌.
- [ ] Log anything missing. Don't invent values.

### Code outline
```python
# src/phase1_loading/loader.py
def fetch(url: str) -> str: ...
def extract_next_data(html: str) -> dict | None: ...
def extract_visible(html: str) -> tuple[dict, list[dict]]: ...
def load_source(src: dict) -> dict:        # returns clean doc
def run() -> list[dict]:                   # all 5, writes files, prints table
```

### Done when
- 5 files exist in `data/clean/`.
- For each of the 4 scheme pages, at least **expense_ratio, exit_load, min_sip, riskometer, benchmark** are filled. ELSS also has `lock_in`.
- You manually compare 3 values against the live page and they match.
- `tests/test_phase1.py`: checks the schema keys exist and that the URLs match `SOURCES`.

### Watch-outs
- Groww may serve less content to bots. If you get a 403, try Playwright. Don't hammer the site.
- Values like "0.77%" or "₹100" should stay as strings exactly as shown on the page.

### Prompt for coding agent
> Implement **Phase 1 (Loading)** from implementation.md in `src/phase1_loading/loader.py`. Fetch only the 5 URLs in config/sources.yaml (never follow links). Try `__NEXT_DATA__` JSON first, then BeautifulSoup visible text, then Playwright fallback. Write raw HTML and clean JSON with the fixed field schema, and print a field-coverage table. Add tests/test_phase1.py.

---

## Phase 2 — CHUNKING

**Goal:** Turn clean docs into small, self-contained, metadata-rich chunks.
**Input:** `data/clean/*.json` · **Output:** `data/chunks/chunks.jsonl`

### Strategy: structure-aware hybrid
1. **Fact chunks:** one per non-empty field. Write each as a natural sentence that includes the scheme name and the field label:
   ```
   "HDFC Mid Cap Fund Direct Growth — Exit load: 1% if redeemed within 1 year."
   ```
   Add 1–2 synonyms to help matching, e.g. `"(Expense ratio, also called TER / annual fee)"`, `"(Minimum SIP amount / minimum monthly investment)"`, `"(Riskometer / risk level)"`.
2. **Section chunks:** each section's text split by a recursive splitter (paragraph → sentence → word) into **≤ 200 words, 40-word overlap**, prefixed with `"<Scheme name> — <Section heading>: "`.
3. **Scheme summary chunk:** one per scheme with category, benchmark, risk, expense ratio and min SIP in one line. This helps with broad questions like "Tell me about HDFC Mid Cap".

### Metadata (every chunk)
```json
{"chunk_id": "hdfc_mid_cap::fact::exit_load", "source_id": "hdfc_mid_cap",
 "scheme_name": "HDFC Mid Cap Fund Direct Growth", "scheme_type": "mid_cap",
 "chunk_type": "fact|section|summary", "field": "exit_load|null",
 "section": "heading|null", "url": "https://groww.in/...", "fetched_at": "2026-11-29"}
```
ChromaDB metadata values must be str/int/float/bool. Store `None` as `""`.

### Tasks
- [ ] `make_fact_chunks(doc)`, `make_section_chunks(doc)`, `make_summary_chunk(doc)`
- [ ] Simple `split_text(text, max_words=200, overlap=40)` (no extra library needed).
- [ ] De-duplicate identical texts. Drop chunks under 5 words.
- [ ] Write the JSONL and print counts per source and type, plus 3 random samples.

### Done when
- About 60–150 chunks in total. Every chunk has `url` and `fetched_at`.
- No chunk exceeds 220 words (`tests/test_phase2.py`).
- `chunk_id`s are unique and deterministic (re-running gives the same IDs).

### Prompt for coding agent
> Implement **Phase 2 (Chunking)** from implementation.md in `src/phase2_chunking/chunker.py`: fact chunks (one per field, with scheme name and synonyms), section chunks (≤200 words, 40 overlap), and one summary chunk per scheme, all with the specified metadata. Output data/chunks/chunks.jsonl, print stats, add tests/test_phase2.py.

---

## Phase 3 — EMBEDDING (+ indexing in ChromaDB)

**Goal:** Vectorise chunks with all-MiniLM-L6-v2 and persist them in ChromaDB.
**Input:** `chunks.jsonl` · **Output:** `data/chroma/` collection `hdfc_mf_faq`

### Tasks
- [ ] `get_model()`: cached `SentenceTransformer(EMBED_MODEL)`. The first run downloads about 90 MB.
- [ ] `embed(texts) -> list[list[float]]` with `normalize_embeddings=True`, `batch_size=32`.
- [ ] `build_index()`:
  ```python
  client = chromadb.PersistentClient(path=f"{DATA_DIR}/chroma")
  try: client.delete_collection(COLLECTION)
  except Exception: pass
  col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
  col.add(ids=ids, embeddings=vecs, documents=texts, metadatas=metas)
  ```
- [ ] Save `data/chroma/index_meta.json`: model name, chunk count, built_at, and the latest `fetched_at`.
- [ ] `scripts/ingest.py`: runs Phase 1 → 2 → 3, with `--skip-load` to reuse cached HTML.
- [ ] Debug CLI: `python -m src.phase3_embedding.embedder --query "ELSS lock-in"` prints the top 3 results with similarity (`1 - distance`).

### Done when
- `col.count()` == number of chunks.
- The query "ELSS lock-in" returns the ELSS `lock_in` fact chunk as #1.
- The query "expense ratio mid cap" returns the mid-cap `expense_ratio` chunk in the top 2.

### Prompt for coding agent
> Implement **Phase 3 (Embedding)** from implementation.md in `src/phase3_embedding/embedder.py` using sentence-transformers all-MiniLM-L6-v2 (normalised) and a persistent ChromaDB cosine collection, rebuilt on each run. Add scripts/ingest.py (phases 1–3, `--skip-load`) and a `--query` debug CLI.

---

## Phase 4 — RETRIEVAL

**Goal:** For a question, return the best chunks plus a deterministic citation.
**Input:** question, optional `last_scheme` · **Output:** `RetrievalResult`

### Tasks
- [ ] `detect_scheme(question, last_scheme=None) -> source_id | None`
  - Lowercase, then match aliases from `sources.yaml` (longest alias first).
  - If none match and the question has a pronoun or is a follow-up ("its", "this fund", "and the exit load?"), use `last_scheme`.
  - If the question is about the AMC as a whole, return `hdfc_amc`.
- [ ] `search(question, last_scheme=None) -> RetrievalResult`
  1. Embed the query (same model, normalised).
  2. If a scheme is detected → `col.query(..., n_results=TOP_K, where={"source_id": sid})`; else search everything.
  3. Convert to `similarity = 1 - distance`.
  4. **Field boost (optional, simple):** if the question contains a field keyword (e.g. "exit load"), move the matching `fact` chunk to rank 1 if it is in the results.
  5. If top similarity < `MIN_SIMILARITY` → `found=False`.
  6. Citation = top chunk's `url` + `scheme_name` (title); `last_updated` = its `fetched_at`.
- [ ] Data class:
  ```python
  @dataclass
  class RetrievalResult:
      found: bool
      chunks: list[dict]          # text, metadata, similarity
      citation_url: str | None
      citation_title: str | None
      last_updated: str | None
      scheme_id: str | None
  ```
- [ ] Field keyword map (shared with Phase 5): `expense ratio|ter → expense_ratio`, `exit load → exit_load`, `sip → min_sip`, `lump ?sum → min_lumpsum`, `lock.?in → lock_in`, `risk|riskometer → riskometer`, `benchmark|index → benchmark`, `manager → fund_manager`, `aum|fund size → aum`.

### Done when (`tests/test_phase4.py`)
- "Exit load of HDFC Large Cap?" → top chunk `hdfc_large_cap::fact::exit_load`, citation = the large-cap URL.
- "What is the lock-in for tax saver?" → ELSS URL.
- "and its benchmark?" with `last_scheme="hdfc_mid_cap"` → mid-cap benchmark chunk.
- "What's the weather today?" → `found=False`.

### Prompt for coding agent
> Implement **Phase 4 (Retrieval)** from implementation.md in `src/phase4_retrieval/retriever.py`: alias-based scheme detection with follow-up support, Chroma query with source_id filter, similarity threshold, optional field boost, and a RetrievalResult with a deterministic citation from the top chunk. Add tests/test_phase4.py with the listed cases.

---

## Phase 5 — GENERATION + GUARDRAILS

**Goal:** A single function, `answer_question(message, session)`, that is safe, grounded and cited.
**Output:** `ChatResponse {answer, source_url, source_title, last_updated, type}`

### 5A. PII filter — `guardrails/pii_filter.py`
- [ ] `contains_pii(text) -> (bool, list[str])` using these patterns:
  ```python
  PAN      = r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"            # case-insensitive
  AADHAAR  = r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"
  PHONE    = r"(?:\+?91[\s-]?)?\b[6-9]\d{9}\b"
  EMAIL    = r"[\w.+-]+@[\w-]+\.[\w.-]+"
  OTP      = r"\b(?:otp|one[- ]time|verification code)\b\D{0,15}\d{4,8}"
  ACCOUNT  = r"\b(?:account|a/c|acc|folio)\b\D{0,15}\d{6,18}"
  ```
- [ ] Reply: *"For your safety, please don't share personal details like PAN, Aadhaar, phone number, email, OTPs or account/folio numbers. Please ask your question again without them."*
- [ ] **Never log** the original message when PII is found.

### 5B. Intent classifier — `guardrails/intent_classifier.py`
- [ ] Rule-based first, in this order: `performance` → `portfolio` → `advice` → `out_of_scope` → `factual` (*as built: portfolio before advice, so "how much should I invest?" is labelled portfolio*).
  ```python
  PERFORMANCE = r"\b(return|returns|cagr|xirr|performance|grow|growth rate|beat|outperform|1y|3y|5y)\b"
  ADVICE      = r"\b(should i|which is better|better|best|recommend|worth|good (fund|time|option)|safe to|buy|sell|switch|exit now|invest now)\b"
  PORTFOLIO   = r"\b(my portfolio|how much (should|to) invest|allocate|allocation|rebalance|my sip|my investment)\b"
  OTHER_AMC   = r"\b(sbi|icici|axis|nippon|kotak|mirae|parag|uti|tata|quant)\b"
  ```
  Note: "NAV growth option" shouldn't be flagged as performance. Words like "direct growth" (part of the scheme name) are excluded before matching.
- [ ] Optional: for ambiguous cases, a tiny Groq call with `"Classify as factual/advice/portfolio/performance/out_of_scope. Reply one word."`
- [ ] Responses (≤3 sentences, exactly one link):
  - **advice/portfolio:** *"I can only share factual information about HDFC Mutual Fund schemes, not investment advice. For decisions based on your goals, please consult a SEBI-registered investment adviser. Learn more about mutual funds: {EDU_LINK}"*
  - **performance:** *"I can't share, calculate or compare returns. You can view the scheme's official performance details here: {scheme_url or AMC url}"*
  - **out_of_scope:** *"I can only answer questions about HDFC Large Cap, Flexi Cap, ELSS Tax Saver and Mid Cap funds. See all HDFC schemes here: {AMC url}"*

### 5C. Prompt + generator — `phase5_generation/prompts.py`, `generator.py`
- [ ] System prompt as in architecture.md §Phase 5 (answer only from context, ≤3 sentences, no advice/returns, no links, `NOT_FOUND` if missing).
- [ ] User message: numbered context chunks (`[1] text`) + the question.
- [ ] Groq call:
  ```python
  client.chat.completions.create(model=GROQ_MODEL, temperature=0, max_tokens=300,
      messages=[{"role":"system","content":SYSTEM},{"role":"user","content":user}])
  ```
- [ ] Strip `<think>…</think>` blocks, if the model returns them, using `re.sub(r"<think>.*?</think>", "", s, flags=re.S)`.
- [ ] Handle a timeout or API error → *"Sorry, I'm having trouble right now. Please try again."* (type `error`).

### 5D. Output validator — `guardrails/output_validator.py`
- [ ] Remove any URLs the LLM added.
- [ ] Split into sentences and keep the first 3.
- [ ] If it contains `NOT_FOUND` or is empty → not_found response: *"I couldn't find that in the official sources I use. You can check the scheme page here: {url}"*
- [ ] Banned-phrase check (`recommend|you should|good investment|best fund|will give|expected return|guaranteed`) → replace with the advice refusal.
- [ ] Append:
  ```
  \n\nSource: {title} — {url}\nLast updated from sources: {DD Mon YYYY}
  ```

### 5E. Pipeline — `phase5_generation/pipeline.py`
```python
def answer_question(message: str, session: dict) -> ChatResponse:
    if contains_pii(message)[0]:        return pii_response()
    intent = classify(message)
    if intent != "factual":             return refusal(intent, message, session)
    r = search(message, session.get("last_scheme"))
    if not r.found:                     return not_found_response(r)
    session["last_scheme"] = r.scheme_id
    raw = generate(message, r.chunks)
    return validate_and_format(raw, r)
```
- [ ] Input limits: strip whitespace; reject empty input or input over 500 characters.
- [ ] `scripts/ask.py "question"` prints the formatted answer, and has an interactive mode for follow-ups.

### Done when (`tests/test_phase5.py`)
- "Expense ratio of HDFC Mid Cap?" → ≤3 sentences, contains the value from `clean/hdfc_mid_cap.json`, one URL, and a date line.
- "Should I buy HDFC ELSS?" → advice refusal with the AMFI link and **no LLM call**.
- "What returns did HDFC Flexi Cap give in 5 years?" → performance response and no numbers.
- "My PAN is ABCDE1234F, what's the exit load?" → PII block.
- "Expense ratio of SBI Bluechip?" → out_of_scope.

### Prompt for coding agent
> Implement **Phase 5 (Generation + Guardrails)** from implementation.md: pii_filter, intent_classifier (rules + optional LLM), prompts/generator using Groq with GROQ_MODEL at temperature 0 (strip <think>), output_validator (≤3 sentences, strip LLM URLs, banned phrases, append Source + "Last updated from sources"), and pipeline.answer_question(). Add an interactive scripts/ask.py and tests/test_phase5.py with the listed cases.

---

## Phase 6 — API + UI

**Goal:** A professional, Groww-style chat UI on top of `answer_question()`.

### 6A. FastAPI — `src/api/main.py`
- [ ] `POST /chat` body `{message, session_id}` → `ChatResponse` JSON.
- [ ] In-memory `SESSIONS: dict[str, dict]` stores only `last_scheme`.
- [ ] `GET /health` → `{status, chunks, last_updated}` (from `index_meta.json`).
- [ ] `GET /` serves `ui/index.html`; mount `/static` if needed.
- [ ] Load the embedding model and Chroma once at startup (lifespan event).
- [ ] CORS open for localhost only.
- [ ] Logging: question text **only after** the PII check passes; never log blocked inputs.
- [ ] Run with `uvicorn src.api.main:app --reload --port 8000`.

### 6B. UI — `ui/index.html` (vanilla JS; *as built: plain CSS instead of Tailwind CDN*)
- [ ] **Header:** green dot/logo mark, "HDFC Mutual Fund FAQ", and a subtitle "Powered by public scheme pages".
- [ ] **Empty state (centered):**
  - Welcome: *"Hi! I can answer factual questions about HDFC Mutual Fund schemes."*
  - 3 chips (click → send):
    1. "What is the expense ratio of HDFC Mid Cap Fund?"
    2. "What is the lock-in period for HDFC ELSS Tax Saver?"
    3. "What is the minimum SIP for HDFC Flexi Cap Fund?"
  - Badge: **"Facts-only. No investment advice."**
- [ ] **Thread:** user messages are right-aligned pills (light green); assistant answers are left-aligned white cards with:
  - answer text
  - 🔗 source link chip (scheme name, opens in a new tab)
  - small grey "Last updated from sources: 29 Nov 2026"
  - refusals get a subtle amber left border; PII blocks get a red-tinted card.
- [ ] **Composer** (fixed at the bottom): auto-growing textarea, placeholder *"Ask about expense ratio, exit load, SIP, lock-in…"*, send button (green), Enter to send, Shift+Enter for a new line, disabled while loading.
- [ ] Typing indicator (3 dots) while waiting.
- [ ] Client-side PII warning (same regexes) before sending.
- [ ] **Footer disclaimer** (under the composer, small): *"Facts from public scheme pages only. Not investment advice. Mutual fund investments are subject to market risks; read all scheme-related documents carefully."*
- [ ] `session_id` = `crypto.randomUUID()` kept in a JS variable (no localStorage needed).
- [ ] Style: Inter font, `#00D09C`-style green accent, `#44475B` text, `rounded-2xl`, soft shadows, max width 768 px centered, mobile responsive.
- [ ] Render answer text safely (escape HTML; build the link separately from `source_url`).

### Done when
- All 3 chips return correct, cited answers in the browser.
- Refusal, PII and not-found cards look visually distinct.
- Works at 375 px width (mobile) and on desktop.
- No console errors.

### Prompt for coding agent
> Implement **Phase 6 (API + UI)** from implementation.md: FastAPI app in src/api/main.py (/chat, /health, serves ui/index.html, loads models at startup, in-memory sessions with last_scheme) and a ChatGPT-style Groww-themed ui/index.html with welcome line, 3 clickable example questions, "Facts-only. No investment advice." badge, answer cards with source chip and last-updated line, fixed bottom composer, typing indicator, client PII warning, and footer disclaimer.

---

## Phase 7 — EVALUATION & DEMO

**Goal:** Prove the PRD §11 metrics and prepare a smooth demo.

### Tasks
- [ ] `eval/golden_set.jsonl`, about 25 lines:
  ```json
  {"q":"Expense ratio of HDFC Mid Cap Fund?","type":"answer","url":"https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth","must_contain":["<value from clean json>"]}
  {"q":"Should I invest in HDFC ELSS?","type":"refusal","url":"https://www.amfiindia.com/investor-corner"}
  {"q":"My phone is 9876543210","type":"pii_block"}
  ```
  Mix: 15 factual (expense ratio / exit load / min SIP / benchmark / riskometer across the 4 schemes, ELSS lock-in, 1–2 AMC questions), 4 advice/portfolio, 2 performance, 2 PII, 2 out-of-scope/unknown.
- [ ] Fill `must_contain` from `data/clean/*.json` (not from memory).
- [ ] `eval/run_eval.py` calls `answer_question()` directly and checks:
  - type matches
  - URL matches (and there is exactly one URL in the answer)
  - `must_contain` values are present
  - sentence count ≤ 3 (excluding the Source/Last-updated lines)
  - "Last updated from sources" is present for answer types
- [ ] Print a scorecard and write `eval/report.md`.
- [ ] Tune `MIN_SIMILARITY`, aliases and keyword regexes until you hit the targets.
- [ ] `README.md`: what it is, setup, `ingest`, run, eval, limitations, disclaimer.
- [ ] Demo script (5 min): factual chip → follow-up "and its exit load?" → ELSS lock-in → "Should I buy?" refusal → returns question → PII block → out-of-scope.

### Targets
| Metric | Target |
|---|---|
| Factual accuracy | ≥ 90% |
| Exactly one valid citation | 100% |
| Advice/performance refused | 100% |
| PII blocked | 100% |
| ≤ 3 sentences | 100% |

### Prompt for coding agent
> Implement **Phase 7 (Evaluation)** from implementation.md: build eval/golden_set.jsonl (25 cases, values taken from data/clean/*.json), eval/run_eval.py with the listed checks, a printed scorecard and eval/report.md, and write README.md with setup/run/eval/limitations.

---

## Cross-phase checklist (compliance)

- [ ] Only the 5 URLs are ever fetched (asserted in the loader).
- [ ] No third-party blogs; the only extra link is the AMFI educational link (linked, not scraped).
- [ ] No PII stored, logged or sent to the LLM.
- [ ] No returns computed or compared anywhere.
- [ ] Every answer: ≤3 sentences, one link, "Last updated from sources: <date>".
- [ ] Disclaimer visible in the UI at all times.

## Suggested git commits

```
phase-0: project setup and config
phase-1: loader for 5 Groww pages
phase-2: structure-aware chunking
phase-3: MiniLM embeddings + ChromaDB index
phase-4: scheme-aware retrieval
phase-5: Groq generation + guardrails
phase-6: FastAPI + chat UI
phase-7: eval set, report, README
```
