# PRD — Groww MF FAQ Assistant (HDFC Mutual Fund)

**Project:** Build Hours 29 — GrowwChatbot
**Owner:** Rama Teja (NextLeap PM Cohort 54)
**Status:** Draft v1 · 29 Nov 2026
**Type:** Demo / working prototype

---

## 1. Problem

Retail investors on Groww ask the same factual questions about mutual fund schemes again and again: *What's the expense ratio? Is there an exit load? What's the minimum SIP? How long is the ELSS lock-in?* The answers are on public scheme pages, but users have to dig through dense pages to find them, and support/content teams spend time answering repetitive tickets.

Generic chatbots make this worse. They hallucinate numbers, give no source, and slip into investment advice ("this fund is good for you"), which is a regulatory risk for a distributor platform.

## 2. Solution summary

A small, chat-style **FAQ assistant** that answers **factual** questions about **one AMC (HDFC Mutual Fund)** and **4 of its schemes**, using **only 5 fixed public Groww pages** as its knowledge base. It uses RAG (Retrieval-Augmented Generation). Every answer:

- is **≤ 3 sentences**,
- includes **exactly one source link**,
- ends with **"Last updated from sources: <date>"**,
- contains **no advice and no performance claims**.

## 3. Target users

| Persona | Need | How the assistant helps |
|---|---|---|
| **Retail investor (comparing schemes)** — e.g., a first-time SIP investor choosing between large-cap and flexi-cap | Quick, trustworthy facts without reading the whole page | Direct answer + source link to verify |
| **Support / content team member** | Fast, consistent answers to repetitive MF questions | Copy-ready, cited, compliant answers |

## 4. Goals & non-goals

### Goals
1. Answer factual scheme questions accurately from the approved corpus.
2. 100% of answers carry one valid citation from the corpus.
3. Politely refuse advice/opinion/portfolio questions with an educational link.
4. Never accept or store PII.
5. Clean, professional, Groww-style chat UI.
6. Demonstrate each RAG stage (Loading → Chunking → Embedding → Retrieval → Generation) as a separate, visible build phase.

### Non-goals
- No investment advice, recommendations, or suitability judgments.
- No computing, comparing, or predicting returns.
- No login, user accounts, portfolio access, or transactions.
- No crawling beyond the 5 listed URLs (no following internal links).
- No third-party blogs, forums, or screenshots of app back-end as sources.
- No multi-AMC support (v1).

## 5. Scope — corpus (fixed)

| # | Page | URL |
|---|---|---|
| 1 | AMC overview — HDFC Mutual Fund | https://groww.in/mutual-funds/amc/hdfc-mutual-funds |
| 2 | Large Cap — HDFC Large Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth |
| 3 | Flexi Cap — HDFC Flexi Cap Direct Plan Growth | https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth |
| 4 | ELSS — HDFC ELSS Tax Saver Fund Direct Plan Growth | https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth |
| 5 | Mid Cap — HDFC Mid Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth |

**Rule:** Only these 5 pages are fetched. Links found inside them are **not** followed.

## 6. Supported question types

| Category | Example | Expected behaviour |
|---|---|---|
| Expense ratio | "Expense ratio of HDFC Mid Cap Fund?" | Value + source link |
| Exit load | "Exit load on HDFC Large Cap?" | Exit load terms + source link |
| Minimum SIP / lump sum | "Minimum SIP for HDFC Flexi Cap?" | Amount + source link |
| Lock-in | "What's the ELSS lock-in?" | 3-year lock-in, as stated on the page + link |
| Riskometer | "Risk level of HDFC ELSS Tax Saver?" | Risk label + link |
| Benchmark | "Benchmark of HDFC Large Cap?" | Index name + link |
| Fund basics | "Who manages HDFC Mid Cap?", "AUM?", "Launch date?" | Fact + link (if present on page) |
| AMC-level | "How many HDFC funds are on Groww?" | From AMC page + link |
| Statements / how-to | "How to download capital-gains statement?" | Answer **only if** the corpus covers it; otherwise say it isn't in the sources and give the closest relevant page link (see Open Question 1) |

## 7. Out-of-scope / refusal behaviour

| Trigger | Example | Response |
|---|---|---|
| Advice / opinion | "Should I buy HDFC Mid Cap?", "Which is better?" | Polite refusal: facts only, no advice + educational link |
| Portfolio / personal | "How much should I invest?", "Rebalance my SIPs" | Polite refusal + educational link |
| Performance / returns | "What returns will I get?", "Compare 5Y returns" | No numbers computed or compared; link to official factsheet / scheme page |
| Outside corpus | "Expense ratio of SBI Bluechip?" | "I only cover these HDFC schemes: …" + AMC page link |
| PII present | "My PAN is ABCDE1234F…" | Block before processing; ask user to remove personal details; **nothing logged** |

**Refusal template (≤3 sentences):**
> I can only share factual information about these HDFC Mutual Fund schemes, not investment advice. For help deciding what suits you, consider a SEBI-registered investment adviser. Learn more: <educational link>

## 8. Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| FR-1 | Ingest only the 5 URLs; store raw HTML/text with fetch timestamp | P0 |
| FR-2 | Chunk content with metadata (scheme, URL, section, fetched_at) | P0 |
| FR-3 | Embed chunks with `all-MiniLM-L6-v2` and store in ChromaDB | P0 |
| FR-4 | Retrieve top-k relevant chunks per query (scheme-aware filtering) | P0 |
| FR-5 | Generate answer via Groq LLM grounded only in retrieved chunks | P0 |
| FR-6 | Every answer has exactly one citation URL from the corpus | P0 |
| FR-7 | Answers ≤ 3 sentences + "Last updated from sources: <date>" | P0 |
| FR-8 | Classify and refuse advice/opinion/portfolio/performance questions | P0 |
| FR-9 | Detect and block PII (PAN, Aadhaar, account no., OTP, email, phone) before any processing or logging | P0 |
| FR-10 | If no relevant chunk is found, say so instead of guessing | P0 |
| FR-11 | Chat UI: welcome line, 3 example questions, "Facts-only. No investment advice." note, input at bottom, answers above | P0 |
| FR-12 | Clickable example questions that auto-send | P1 |
| FR-13 | Persistent disclaimer in the footer | P1 |
| FR-14 | Re-ingest script to refresh the corpus | P1 |
| FR-15 | "Sources" chip under each answer showing page name | P2 |

## 9. Non-functional requirements

- **Accuracy:** No fact without a source chunk; temperature ~0.
- **Latency:** < 3 s typical response (Groq inference + local retrieval).
- **Privacy:** No PII accepted, stored, or sent to the LLM. Chat logs (if any) store only sanitized text.
- **Transparency:** Source link + last-updated date on every answer.
- **Compliance tone:** Neutral, factual; no "best", "good", "recommend".
- **Simplicity:** Runs locally with one command; secrets in `.env`.

## 10. UX requirements

- **Layout:** ChatGPT/Claude-style. Message thread on top, fixed input box at bottom.
- **Empty state:** Groww-style header + welcome line, e.g. *"Hi! Ask me facts about HDFC Mutual Fund schemes."* Then 3 example question chips:
  1. "What is the expense ratio of HDFC Mid Cap Fund?"
  2. "What is the lock-in period for HDFC ELSS Tax Saver?"
  3. "What is the minimum SIP for HDFC Flexi Cap Fund?"
- **Note under welcome:** "Facts-only. No investment advice."
- **Answer card:** answer text → source link (page title) → "Last updated from sources: DD Mon YYYY".
- **Footer disclaimer:** *"This assistant shares factual information from public scheme pages only. It does not provide investment advice. Mutual fund investments are subject to market risks; read all scheme-related documents carefully."*
- **Visual style:** Clean white background, Groww-like green accent, rounded cards, Inter/system font, mobile-responsive.
- **Input hint:** "Ask about expense ratio, exit load, SIP, lock-in… (don't share personal details)".

## 11. Success metrics (demo evaluation)

| Metric | Target |
|---|---|
| Factual accuracy on a 25-question golden set | ≥ 90% |
| Answers with exactly one valid corpus citation | 100% |
| Advice/performance questions correctly refused | 100% |
| PII inputs blocked | 100% |
| Answers ≤ 3 sentences | 100% |
| Hallucinated facts (not in corpus) | 0 |

## 12. Assumptions & constraints

- Groww scheme pages are public and reachable; they may be JS-rendered (loader handles this).
- Figures (expense ratio, AUM, etc.) change over time; the "last updated" date reflects the fetch date.
- LLM: Groq API, model ID as given (`qwen/qwen3.8-27b`). **Confirm the exact model ID in the Groq console** and keep it configurable in `.env`.
- Embedding: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, max ~256 tokens per input).
- Vector DB: ChromaDB (local, persistent).

## 13. Risks & mitigations

| Risk | Mitigation |
|---|---|
| LLM drifts into advice | Pre-classifier + strict system prompt + post-check for advisory words |
| Hallucinated numbers | Grounded prompt, "not found" fallback, temperature 0, cite chunk URL |
| Page content is JS-rendered / changes layout | Loader with fallback (embedded JSON or headless browser); re-ingest script |
| Statement-download info not in corpus | Honest "not in sources" reply + nearest link (Open Q1) |
| PII leaks to LLM/logs | Regex PII filter runs first; blocked inputs are never logged |
| Model ID not available on Groq | Configurable model; fallback model listed in `.env.example` |

## 14. Open questions

1. **Statements:** The 5 pages may not explain how to download a capital-gains statement. Should we (a) answer "not in sources" with the AMC page link, or (b) add one official page (e.g., HDFC MF / CAMS / Groww help page) to the corpus? *Default: (a), to respect the 5-page rule.*
2. **Educational link for refusals:** Use AMFI Investor Corner (https://www.amfiindia.com/investor-corner) or SEBI investor site (https://investor.sebi.gov.in)? These are linked only, not scraped. *Default: AMFI.*
3. **Factsheet link for performance questions:** Link to the scheme's Groww page (in corpus) or HDFC MF's official factsheet page? *Default: scheme's Groww page.*
4. Should the chat keep multi-turn context (e.g., "and its exit load?")? *Default: light follow-up support via last-mentioned scheme.*

## 15. Milestones (maps to RAG phases)

| Phase | Deliverable |
|---|---|
| 0 | Project setup, `.env`, repo structure |
| 1 | **Loading** — fetch & clean the 5 pages |
| 2 | **Chunking** — structured chunks + metadata |
| 3 | **Embedding** — MiniLM vectors stored in ChromaDB |
| 4 | **Retrieval** — top-k search with scheme filter |
| 5 | **Generation + Guardrails** — Groq LLM, citation, refusal, PII |
| 6 | **UI** — chat interface |
| 7 | **Evaluation** — golden question set & demo |
