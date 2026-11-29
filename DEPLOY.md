# Deploying to Vercel

Goal: a public link to the chat page, running on Vercel, using your GitHub repo **groww-hdfc-faq-assistant**.

How the pieces fit:

| Runs on your laptop | Runs on Vercel |
|---|---|
| Phase 1 loader (fetches the 5 Groww pages) | The web page + `/chat` API (`app.py`) |
| Chunking + building the Chroma index | Reads the committed index (`store/chroma`) |
| Tests and evaluation | Embeds questions with ONNX MiniLM, calls Groq |

The index is built locally and **committed to the repo**, so Vercel never fetches Groww pages. That keeps the "only these 5 pages" rule under your control, and avoids Groww blocking cloud servers.

---

## 1. Build and check everything locally

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                      # add GROQ_API_KEY; keep DATA_DIR=store, EMBED_BACKEND=onnx

python scripts/ask.py --ping                              # Groq key + model ID work
python -m src.phase1_loading.loader                       # check the coverage table is mostly ✅
python scripts/ingest.py --skip-load                      # chunk + embed → store/chroma (downloads the model once)
pytest
python eval/run_eval.py -v                                # PRD targets met?
uvicorn app:app --reload                                  # try http://localhost:8000
```

Don't deploy until the eval passes and the three example questions answer correctly.

## 2. Push to GitHub

```bash
git add -A
git status          # confirm store/chroma/ and store/chroma/index_meta.json are listed, and .env is NOT
git commit -m "Deploy-ready: ONNX embeddings, rate limits, Vercel entrypoint"
git push
```

`.gitignore` keeps `.env`, `store/raw/` and `models/` out of the repo.

## 3. Import on Vercel

1. On the screen you had open (**Import Git Repository**), click **Import** next to `groww-hdfc-faq-assistant`.
2. **Framework preset:** FastAPI (it should be detected from `requirements.txt` and `app.py`). Leave the build and output settings at their defaults.
3. **Environment variables** — add these before the first deploy:

   | Name | Value |
   |---|---|
   | `GROQ_API_KEY` | your key (mark it **Sensitive**) |
   | `GROQ_MODEL` | the exact model ID that passed `--ping` |
   | `DATA_DIR` | `store` |
   | `EMBED_BACKEND` | `onnx` |
   | `RATE_LIMIT_PER_MINUTE` | `10` |
   | `RATE_LIMIT_PER_DAY` | `100` |
   | `GLOBAL_DAILY_LIMIT` | `2000` |

4. Click **Deploy**.

## 4. Check the live site

1. Open `https://<your-project>.vercel.app/health`. It should show `"status": "ok"`, the chunk count, and `index_built_with` equal to `query_embedder`.
   - The **first** request after a deploy or an idle period is slow (roughly 10–30 s): the server downloads the ~90 MB ONNX model into `/tmp` and opens the index. Later requests are fast until the instance goes idle again. Open the link a minute before you demo.
2. Open the home page and click the three example questions.
3. Try *"Should I buy HDFC ELSS?"* (refusal), *"and its exit load?"* after a fund question (follow-up), and typing a PAN (blocked).

## 5. Keeping the facts fresh

Expense ratios and AUM change. Every week or two:

```bash
python -m src.phase1_loading.loader
python scripts/ingest.py --skip-load
python eval/run_eval.py
git add store && git commit -m "Refresh sources" && git push      # Vercel redeploys automatically
```

The "Last updated from sources" date on every answer shows visitors how fresh the data is.

## Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| Build fails: function exceeds 500 MB | Something heavy got into `requirements.txt` or the upload | Keep `requirements.txt` lean (no `sentence-transformers`/`torch`); check `.vercelignore` |
| `/health` says `not_ready`, error mentions collection | Index not committed, or `DATA_DIR` not set to `store` | Commit `store/chroma/`; set `DATA_DIR=store` |
| Log warns "Index was built with … but queries use …" | Index built with the PyTorch backend | Rebuild locally with `EMBED_BACKEND=onnx`, commit, push |
| Every answer is "I couldn't find that…" | Backend mismatch, or `MIN_SIMILARITY` too high | Check `/health` embedders match; lower `MIN_SIMILARITY` |
| Answers fall back to plain fact sentences | Groq call failing (key, model ID, quota) | Check Vercel function logs; fix `GROQ_API_KEY` / `GROQ_MODEL` |
| "Slow down" replies | Rate limit hit | Raise the `RATE_LIMIT_*` variables |

**Note on rate limits:** Vercel can run several copies of the app at once, and each keeps its own count. So the limits are approximate. They stop casual overuse of your Groq quota; Groq's own account limits are the hard stop.

## Alternative: Render (if Vercel gives you trouble)

Render runs the app as a normal server, so there's no bundle-size limit or cold-start model download.

- New → Web Service → connect the same repo
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Same environment variables as above
- The free instance has 512 MB RAM and sleeps after 15 minutes idle (about a minute to wake up).
