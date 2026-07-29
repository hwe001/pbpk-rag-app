"""One-off/idempotent backfill: add an `embedding` column to the existing
pbpk_rag.sqlite `chunks` table and populate it via the Azure OpenAI
embeddings API, without touching the existing FTS5 index or re-running the
original (external) ingestion pipeline.

Unlike the pediatric-cardiac-rag app's build_index.py, this app has no
from-scratch reindex script in this repo -- the sqlite was produced by an
older ingestion pipeline that lives outside this repo (see
E:\\PBPK_RAG). So embeddings are backfilled onto the existing chunks
in place instead of rebuilt from raw sources.

Safe to re-run: only chunks with embedding IS NULL are (re-)embedded, and
the ALTER TABLE / CREATE TABLE steps are guarded to be no-ops if already
applied.

Usage:
    $env:PBPK_ENV_FILE = 'E:\\PBPK_RAG\\.env'
    python backfill_embeddings.py [path-to-sqlite]

Defaults to PBPK_SQLITE_PATH / DEFAULT_DB_PATH if no path is given.
"""
from __future__ import annotations

import sqlite3
import sys
import time
import urllib.error
from pathlib import Path

import numpy as np

from main import DEFAULT_DB_PATH, embed_texts_azure_openai, embedding_deployment_name, load_env_file

EMBED_BATCH_SIZE = 96
BATCH_PAUSE_SECONDS = 2.0


def embed_with_retry(texts: list[str], attempts: int = 5) -> list[list[float]]:
    delay = 5.0
    for attempt in range(attempts):
        try:
            return embed_texts_azure_openai(texts)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == attempts - 1:
                raise
            print(f"  rate limited, retrying in {delay:.0f}s...")
            time.sleep(delay)
            delay *= 2


def ensure_schema(con: sqlite3.Connection) -> None:
    columns = {row[1] for row in con.execute("PRAGMA table_info(chunks)")}
    if "embedding" not in columns:
        con.execute("ALTER TABLE chunks ADD COLUMN embedding BLOB")

    tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "embedding_meta" not in tables:
        con.execute("CREATE TABLE embedding_meta (model_name TEXT, dim INTEGER)")


def backfill(con: sqlite3.Connection) -> None:
    deployment = embedding_deployment_name()
    rows = con.execute(
        "SELECT chunk_id, title, text FROM chunks WHERE embedding IS NULL ORDER BY rowid"
    ).fetchall()
    total = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    already_done = total - len(rows)
    print(f"{already_done}/{total} chunks already embedded, {len(rows)} remaining")

    if not rows:
        return

    texts = [f"{title}\n\n{text}" for _, title, text in rows]
    dim = None
    for batch_start in range(0, len(rows), EMBED_BATCH_SIZE):
        batch_rows = rows[batch_start : batch_start + EMBED_BATCH_SIZE]
        batch_texts = texts[batch_start : batch_start + EMBED_BATCH_SIZE]
        vectors = embed_with_retry(batch_texts)
        for (chunk_id, _, _), vec in zip(batch_rows, vectors):
            vec = np.asarray(vec, dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            dim = vec.shape[0]
            con.execute("UPDATE chunks SET embedding = ? WHERE chunk_id = ?", (vec.tobytes(), chunk_id))
        con.commit()
        print(f"  embedded {already_done + min(batch_start + EMBED_BATCH_SIZE, len(rows))}/{total} chunks")
        time.sleep(BATCH_PAUSE_SECONDS)

    con.execute("DELETE FROM embedding_meta")
    con.execute("INSERT INTO embedding_meta (model_name, dim) VALUES (?, ?)", (deployment, dim))
    con.commit()


def main() -> None:
    load_env_file()
    db_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DB_PATH
    if not db_path.exists():
        raise SystemExit(f"sqlite file not found: {db_path}")

    con = sqlite3.connect(db_path)
    try:
        ensure_schema(con)
        con.commit()
        backfill(con)
    finally:
        con.close()

    print(f"done -> {db_path}")


if __name__ == "__main__":
    main()
