# RAG-PBPK App

Low-cost PBPK literature RAG app:

```text
FastAPI app
  -> downloads pbpk_rag.sqlite from Azure Blob
  -> hybrid search locally: SQLite FTS5/BM25 + precomputed Azure OpenAI embeddings,
     fused via reciprocal rank fusion
  -> calls Azure OpenAI for grounded answers
  -> downloads source PDFs from Azure Blob on demand for figure rendering
```

No Azure AI Search is required.

## Hybrid Search

Each query is scored two ways and the results are merged:

- **BM25** (`chunks_fts` FTS5 virtual table) — exact/keyword matches.
- **Semantic** (Azure OpenAI `text-embedding-3-small`, 1536-dim) — catches paraphrases and synonyms BM25 misses.

Both ranked lists are combined via [Reciprocal Rank Fusion](https://en.wikipedia.org/wiki/Reciprocal_rank_fusion) (`k=60`) and truncated to `top_k`. Chunk embeddings are backfilled once via `backfill_embeddings.py` (idempotent — only embeds rows missing an embedding) and baked into the `chunks.embedding` column; at request time only the user's question is embedded (one small Azure OpenAI call per query, alongside the existing chat-completion call). If the sqlite index predates this feature (no `embedding_meta` table, or a deployment/dimension mismatch), the app logs a warning and falls back to BM25-only automatically.

Current validated status:

```text
SQLite uploaded to Blob: yes
Source PDFs uploaded to Blob: yes (326 files, 377.3 MB, under sources/)
Local FastAPI health check: passed
Local SQLite retrieval check: passed
Azure OpenAI answer generation: passed
```

## Blob Asset

The SQLite index is uploaded to:

```text
https://harvey102.blob.core.windows.net/pbpk-rag/indexes/pbpk_rag.sqlite
```

Source PDFs (used only by the figure-rendering endpoints, `/api/figures` and
`/api/figure-image`) are uploaded under:

```text
https://harvey102.blob.core.windows.net/pbpk-rag/sources/<original filename>.pdf
```

The container is private. The app downloads both using `AZURE_STORAGE_CONNECTION_STRING`.

`backfill_embeddings.py` adds/refreshes the `chunks.embedding` column on the existing sqlite in place (idempotent — only re-embeds rows missing an embedding). Run it locally against the sqlite, then re-upload the file to `indexes/pbpk_rag.sqlite` for the change to reach production.
`render_pdf_page` checks the local `locator` path first (unchanged local-dev
behavior) and only falls back to Blob + a local cache (`PBPK_PDF_CACHE`,
default `/tmp/pbpk_pdfs`) when the local path isn't present — which is the
case on any host other than this machine.

## Required App Settings

Set these in Azure App Service Configuration:

```env
APP_PASSWORD=
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_DEPLOYMENT=
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small
AZURE_OPENAI_API_VERSION=2024-02-01
AZURE_STORAGE_CONNECTION_STRING=
AZURE_STORAGE_CONTAINER=pbpk-rag
PBPK_SQLITE_BLOB=indexes/pbpk_rag.sqlite
PBPK_SQLITE_PATH=/tmp/pbpk_rag.sqlite
PBPK_PDF_BLOB_PREFIX=sources/
PBPK_PDF_CACHE=/tmp/pbpk_pdfs
```

## Local Run

```powershell
cd pbpk_rag_app
python -m pip install -r requirements.txt
$env:PBPK_ENV_FILE='E:\PBPK_RAG\.env'
uvicorn main:app --host 127.0.0.1 --port 8000
```

Then open:

```text
http://127.0.0.1:8000
```

## Azure App Service Startup Command

```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

For Free F1, expect occasional cold starts.

## Render Deployment

Free web services have no persistent disk — anything written at runtime
(the default `/tmp`-based SQLite/PDF caches) is wiped on every spin-down and
cold-start restart, but the **build artifact itself persists** across those
restarts (only wiped on an actual redeploy). So bake both caches at build
time instead of fetching them at request time:

```env
PBPK_SQLITE_PATH=data/pbpk_rag.sqlite
PBPK_PDF_CACHE=data/pdfs
```

Build Command:

```bash
pip install -r requirements.txt && python -c "import main; main.ensure_database()" && python prefetch_pdfs.py
```

Start Command:

```bash
python -m uvicorn main:app --host 0.0.0.0 --port $PORT
```

Both steps are idempotent (skip anything already present with a matching
size), so re-running them on a later deploy only fetches what changed.
Tradeoff: the DB/PDFs now only refresh on redeploy, not on every cold
start — update Blob and redeploy together if the index changes.

The PDF prefetch bakes all 326 source PDFs (~377 MB) into every build,
since the build step has no way to know in advance which figures a given
session will request — a much bigger cost than the single 65 MB SQLite
file. If build time/image size becomes a problem, drop the
`prefetch_pdfs.py` step and let `PBPK_PDF_CACHE` default back to `/tmp`
(lazy per-figure fetch from Blob, re-fetched after every cold start) —
`/api/query` and `/api/search` don't need the PDFs at all, only
`/api/figures`/`/api/figure-image` do.

## Deployment Shape

Use GitHub or ZIP deploy for this folder only:

```text
pbpk_rag_app/
  main.py
  requirements.txt
  static/index.html
```

Do not deploy the SQLite file with the code. The app downloads it from Blob at startup.
