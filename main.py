from __future__ import annotations

import json
import os
import re
import sqlite3
import hashlib
import urllib.parse
import urllib.request
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
from azure.storage.blob import BlobClient
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
DEFAULT_DB_PATH = Path(os.environ.get("PBPK_SQLITE_PATH", "/tmp/pbpk_rag.sqlite"))
DEFAULT_FIGURE_CACHE = Path(os.environ.get("PBPK_FIGURE_CACHE", "/tmp/pbpk_figures"))
DEFAULT_PDF_CACHE = Path(os.environ.get("PBPK_PDF_CACHE", "/tmp/pbpk_pdfs"))
DEFAULT_EMBEDDING_DEPLOYMENT = "text-embedding-3-small"
RRF_K = 60
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "with",
}


def load_env_file(path: str | None = None) -> None:
    env_path_str = path or os.environ.get("PBPK_ENV_FILE", "")
    if not env_path_str:
        return
    env_path = Path(env_path_str)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)
    top_k: int = Field(8, ge=1, le=20)
    category: str = ""
    tier: str = ""
    answer: bool = True


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str | None = None
    title: str
    authors: str | None = None
    source_name: str | None = None
    category: str | None = None
    tier: str | None = None
    source: str | None = None
    start_page: int | None = None
    end_page: int | None = None
    tags: list[str] = []
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[SearchHit]


class FigureHit(BaseModel):
    chunk_id: str
    title: str
    page: int
    category: str | None = None
    tier: str | None = None
    score: float
    thumbnail_url: str
    image_url: str
    text: str


def env_any(*names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def require_env(*names: str) -> str:
    value = env_any(*names)
    if value:
        return value
    raise RuntimeError(f"Missing required environment variable: {' or '.join(names)}")


def figures_enabled() -> bool:
    """Figure retrieval rasterizes and serves full source-PDF pages, which may be
    copyrighted journal content. Off by default; the internal deployment sets
    ENABLE_FIGURES=true explicitly. The public deployment leaves this unset, so
    it never rasterizes or serves a source page image to an unauthenticated
    Internet user."""
    return env_any("ENABLE_FIGURES", default="false").lower() == "true"


def check_password(x_app_password: str | None) -> None:
    expected = os.environ.get("APP_PASSWORD")
    if expected and x_app_password != expected:
        raise HTTPException(status_code=401, detail="Invalid app password")


def sqlite_uri(path: Path) -> str:
    return f"file:{path.as_posix()}?mode=ro"


def fts_query(text: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    tokens = [token for token in tokens if (len(token) > 1 or token in {"p"}) and token not in STOPWORDS]
    return " ".join(tokens)


def fts_or_query(text: str) -> str:
    tokens = fts_query(text).split()
    return " OR ".join(tokens)


def snippet(text: str, max_len: int = 900) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3] + "..."


def parse_tags(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
        if isinstance(value, list):
            return [str(item) for item in value]
    except json.JSONDecodeError:
        pass
    return [part.strip() for part in raw.split(",") if part.strip()]


def get_chunk(chunk_id: str) -> sqlite3.Row | None:
    db_path = ensure_database()
    con = sqlite3.connect(sqlite_uri(db_path), uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        return con.execute(
            """
            SELECT chunk_id, title, category, tier, locator, start_page, end_page, text
            FROM chunks
            WHERE chunk_id = ?
            """,
            [chunk_id],
        ).fetchone()
    finally:
        con.close()


def list_categories() -> list[dict[str, Any]]:
    db_path = ensure_database()
    con = sqlite3.connect(sqlite_uri(db_path), uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            """
            SELECT category, COUNT(*) AS chunk_count, COUNT(DISTINCT doc_id) AS document_count
            FROM chunks
            WHERE category IS NOT NULL AND category != ''
            GROUP BY category
            ORDER BY document_count DESC, chunk_count DESC, category
            """
        ).fetchall()
    finally:
        con.close()
    return [
        {
            "category": row["category"],
            "label": category_label(row["category"]),
            "chunk_count": row["chunk_count"],
            "document_count": row["document_count"],
        }
        for row in rows
    ]


def category_label(category: str) -> str:
    return category.replace("_", " ").replace("-", " ").title()


def infer_authors(doc_id: str | None, title: str) -> str:
    if not doc_id:
        return ""
    db_path = ensure_database()
    con = sqlite3.connect(sqlite_uri(db_path), uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            """
            SELECT text
            FROM chunks
            WHERE doc_id = ?
            ORDER BY chunk_index
            LIMIT 1
            """,
            [doc_id],
        ).fetchone()
    finally:
        con.close()
    if row is None:
        return ""

    text = re.sub(r"\[Page\s+\d+\]", " ", row["text"] or "")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""

    title_words = set(re.findall(r"[a-z0-9]+", title.lower()))
    candidates: list[str] = []
    seen_title = False
    for line in lines[:18]:
        line_words = set(re.findall(r"[a-z0-9]+", line.lower()))
        overlap = len(title_words & line_words)
        if overlap >= max(3, min(8, len(title_words) // 2)):
            seen_title = True
            continue
        if not seen_title:
            continue
        if re.search(r"\b(abstract|introduction|background|keywords|article|received|accepted)\b", line, re.I):
            break
        if re.search(r"\b(department|university|hospital|school|institute|corresponding|email|doi|journal)\b", line, re.I):
            continue
        if len(line) < 8 or len(line) > 260:
            continue
        if re.search(r"[A-Z][a-z]+", line):
            candidates.append(line)
        if len(candidates) >= 2:
            break

    authors = " ".join(candidates)
    authors = re.sub(r"\s+", " ", authors).strip(" ,;")
    return authors[:300]


def ensure_database() -> Path:
    db_path = Path(os.environ.get("PBPK_SQLITE_PATH", str(DEFAULT_DB_PATH)))
    if db_path.exists() and db_path.stat().st_size > 0:
        return db_path

    connection_string = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    container = env_any("AZURE_STORAGE_CONTAINER", default="pbpk-rag")
    blob_name = env_any("PBPK_SQLITE_BLOB", default="indexes/pbpk_rag.sqlite")
    if not connection_string:
        raise RuntimeError("SQLite database missing and AZURE_STORAGE_CONNECTION_STRING is not set")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    blob = BlobClient.from_connection_string(
        conn_str=connection_string,
        container_name=container,
        blob_name=blob_name,
    )
    with db_path.open("wb") as handle:
        stream = blob.download_blob()
        stream.readinto(handle)
    return db_path


def ensure_pdf_source(locator: str) -> Path | None:
    local_path = Path(locator)
    if local_path.exists():
        return local_path

    connection_string = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if not connection_string:
        return None

    # locator values are Windows paths (source machine), so the filename
    # must be parsed with PureWindowsPath regardless of the runtime OS --
    # plain Path().name silently returns the whole string unchanged on
    # Linux, since PosixPath doesn't treat backslash as a separator.
    filename = PureWindowsPath(locator).name
    cache_dir = Path(os.environ.get("PBPK_PDF_CACHE", str(DEFAULT_PDF_CACHE)))
    cached_path = cache_dir / filename
    if cached_path.exists() and cached_path.stat().st_size > 0:
        return cached_path

    container = env_any("AZURE_STORAGE_CONTAINER", default="pbpk-rag")
    prefix = env_any("PBPK_PDF_BLOB_PREFIX", default="sources/")
    blob = BlobClient.from_connection_string(
        conn_str=connection_string,
        container_name=container,
        blob_name=f"{prefix}{filename}",
    )
    if not blob.exists():
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    with cached_path.open("wb") as handle:
        stream = blob.download_blob()
        stream.readinto(handle)
    return cached_path


def embedding_deployment_name() -> str:
    return env_any("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", default=DEFAULT_EMBEDDING_DEPLOYMENT)


def embed_texts_azure_openai(texts: list[str]) -> list[list[float]]:
    endpoint = require_env("AZURE_OPENAI_ENDPOINT").rstrip("/")
    key = require_env("AZURE_OPENAI_API_KEY")
    deployment = embedding_deployment_name()
    api_version = env_any("AZURE_OPENAI_API_VERSION", default="2024-02-01")

    quoted_deployment = urllib.parse.quote(deployment, safe="")
    url = f"{endpoint}/openai/deployments/{quoted_deployment}/embeddings?api-version={api_version}"
    request = urllib.request.Request(
        url,
        data=json.dumps({"input": texts}).encode("utf-8"),
        headers={"Content-Type": "application/json", "api-key": key},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    return [item["embedding"] for item in sorted(body["data"], key=lambda item: item["index"])]


def embed_query(question: str) -> np.ndarray:
    vec = np.asarray(embed_texts_azure_openai([question])[0], dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


_EMBED_MATRIX_CACHE: dict[str, Any] = {}
_SEMANTIC_DISABLED = False


def get_embedding_matrix() -> tuple[np.ndarray, list[str], list[str], list[str]]:
    global _SEMANTIC_DISABLED
    db_path = ensure_database()
    cache_key = str(db_path)
    if cache_key in _EMBED_MATRIX_CACHE:
        return _EMBED_MATRIX_CACHE[cache_key]

    con = sqlite3.connect(sqlite_uri(db_path), uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        tables = {row["name"] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "embedding_meta" not in tables:
            _SEMANTIC_DISABLED = True
            empty = ([], [], [], np.zeros((0, 0), dtype=np.float32))
            _EMBED_MATRIX_CACHE[cache_key] = empty
            return empty

        meta = con.execute("SELECT model_name, dim FROM embedding_meta LIMIT 1").fetchone()
        if meta is None or meta["model_name"] != embedding_deployment_name():
            _SEMANTIC_DISABLED = True
            empty = ([], [], [], np.zeros((0, 0), dtype=np.float32))
            _EMBED_MATRIX_CACHE[cache_key] = empty
            return empty

        rows = con.execute(
            "SELECT chunk_id, category, tier, embedding FROM chunks WHERE embedding IS NOT NULL ORDER BY rowid"
        ).fetchall()
    finally:
        con.close()

    if not rows:
        _SEMANTIC_DISABLED = True
        empty = ([], [], [], np.zeros((0, 0), dtype=np.float32))
        _EMBED_MATRIX_CACHE[cache_key] = empty
        return empty

    dim = int(meta["dim"])
    chunk_ids = [row["chunk_id"] for row in rows]
    categories = [row["category"] for row in rows]
    tiers = [row["tier"] for row in rows]
    matrix = np.frombuffer(b"".join(row["embedding"] for row in rows), dtype=np.float32).reshape(len(rows), dim)
    result = (chunk_ids, categories, tiers, matrix)
    _EMBED_MATRIX_CACHE[cache_key] = result
    return result


def semantic_search(question: str, top_k: int, category: str = "", tier: str = "") -> list[str]:
    chunk_ids, categories, tiers, matrix = get_embedding_matrix()
    if _SEMANTIC_DISABLED or not chunk_ids:
        return []

    query_vec = embed_query(question)
    sims = matrix @ query_vec
    order = np.argsort(-sims)

    result = []
    for i in order:
        if category and categories[i] != category:
            continue
        if tier and tiers[i] != tier:
            continue
        result.append(chunk_ids[i])
        if len(result) >= top_k:
            break
    return result


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def fetch_chunk_rows_by_ids(chunk_ids: list[str], category: str = "", tier: str = "") -> list[sqlite3.Row]:
    if not chunk_ids:
        return []

    db_path = ensure_database()
    placeholders = ", ".join("?" for _ in chunk_ids)
    params: list[Any] = list(chunk_ids)
    filters = []
    if category:
        filters.append("c.category = ?")
        params.append(category)
    if tier:
        filters.append("c.tier = ?")
        params.append(tier)
    where_extra = " AND " + " AND ".join(filters) if filters else ""

    con = sqlite3.connect(sqlite_uri(db_path), uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        return con.execute(
            f"""
            SELECT c.chunk_id, c.doc_id, c.title, c.category, c.tier, c.source,
                   c.start_page, c.end_page, c.tags_json, c.locator, c.text
            FROM chunks c
            WHERE c.chunk_id IN ({placeholders})
            {where_extra}
            """,
            params,
        ).fetchall()
    finally:
        con.close()


def fetch_chunk_rows(match_query: str, top_k: int, category: str = "", tier: str = "") -> list[sqlite3.Row]:
    if not match_query:
        return []

    db_path = ensure_database()
    filters = []
    params: list[Any] = [match_query]
    if category:
        filters.append("c.category = ?")
        params.append(category)
    if tier:
        filters.append("c.tier = ?")
        params.append(tier)
    where_extra = " AND " + " AND ".join(filters) if filters else ""
    params.append(top_k)

    con = sqlite3.connect(sqlite_uri(db_path), uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        return con.execute(
            f"""
            SELECT
                c.chunk_id,
                c.doc_id,
                c.title,
                c.category,
                c.tier,
                c.source,
                c.start_page,
                c.end_page,
                c.tags_json,
                c.locator,
                c.text,
                bm25(chunks_fts, 8.0, 3.0, 1.0, 1.0, 2.0, 1.0) AS score
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            WHERE chunks_fts MATCH ?
            {where_extra}
            ORDER BY score
            LIMIT ?
            """,
            params,
        ).fetchall()
    finally:
        con.close()


def search_chunks(question: str, top_k: int, category: str = "", tier: str = "") -> list[SearchHit]:
    pool = max(top_k * 4, 20)
    normalized = fts_query(question)

    bm25_rows = fetch_chunk_rows(normalized, pool, category, tier) if normalized else []
    if not bm25_rows:
        bm25_rows = fetch_chunk_rows(fts_or_query(question), pool, category, tier)

    semantic_ids = semantic_search(question, pool, category, tier)

    fused = reciprocal_rank_fusion([[row["chunk_id"] for row in bm25_rows], semantic_ids])
    top_ids = [chunk_id for chunk_id, _ in fused[:top_k]]
    if not top_ids:
        return []

    row_by_id = {row["chunk_id"]: row for row in bm25_rows}
    missing_ids = [chunk_id for chunk_id in top_ids if chunk_id not in row_by_id]
    if missing_ids:
        for row in fetch_chunk_rows_by_ids(missing_ids, category, tier):
            row_by_id[row["chunk_id"]] = row

    rrf_by_id = dict(fused)
    hits = []
    for chunk_id in top_ids:
        row = row_by_id.get(chunk_id)
        if row is None:
            continue
        hits.append(
            SearchHit(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                title=row["title"],
                authors=infer_authors(row["doc_id"], row["title"]),
                source_name=PureWindowsPath(row["locator"]).name if row["locator"] else "",
                category=row["category"],
                tier=row["tier"],
                source=row["source"],
                start_page=row["start_page"],
                end_page=row["end_page"],
                tags=parse_tags(row["tags_json"]),
                score=-rrf_by_id[chunk_id],
                text=snippet(row["text"], 1200),
            )
        )
    return hits


def likely_figure_rows(question: str, top_k: int) -> list[sqlite3.Row]:
    figure_terms = "figure OR fig OR diagram OR schematic OR compartment OR concentration OR plasma OR profile OR auc OR clearance"
    query = fts_or_query(question)
    match_query = f"({query}) AND ({figure_terms})" if query else figure_terms
    rows = fetch_chunk_rows(match_query, top_k * 3)
    if not rows:
        rows = fetch_chunk_rows(figure_terms, top_k * 3)

    seen: set[tuple[str, int]] = set()
    selected = []
    for row in rows:
        locator = row["locator"] or ""
        if not locator.lower().endswith(".pdf"):
            continue
        text = (row["text"] or "").lower()
        has_visual_cue = any(term in text for term in ["fig", "figure", "diagram", "profile", "concentration", "plasma", "auc"])
        if not has_visual_cue:
            continue
        page = int(row["start_page"] or 1)
        key = (row["chunk_id"], page)
        if key in seen:
            continue
        seen.add(key)
        selected.append(row)
        if len(selected) >= top_k:
            break
    return selected


def render_pdf_page(locator: str, page_number: int, kind: str) -> Path:
    import fitz

    if Path(locator).suffix.lower() != ".pdf":
        raise HTTPException(status_code=404, detail="Source PDF is unavailable")
    source = ensure_pdf_source(locator)
    if source is None:
        raise HTTPException(status_code=404, detail="Source PDF is unavailable")
    zoom = 0.33 if kind == "thumb" else 1.6
    cache_root = Path(os.environ.get("PBPK_FIGURE_CACHE", str(DEFAULT_FIGURE_CACHE)))
    cache_root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(f"{source}|{source.stat().st_mtime_ns}|{page_number}|{kind}".encode("utf-8")).hexdigest()[:24]
    out_path = cache_root / f"{digest}.png"
    if out_path.exists():
        return out_path

    with fitz.open(source) as doc:
        page_index = max(0, min(page_number - 1, len(doc) - 1))
        page = doc.load_page(page_index)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        pix.save(out_path)
    return out_path


def build_figure_hit(row: sqlite3.Row) -> FigureHit:
    page = int(row["start_page"] or 1)
    chunk_id = row["chunk_id"]
    return FigureHit(
        chunk_id=chunk_id,
        title=row["title"],
        page=page,
        category=row["category"],
        tier=row["tier"],
        score=float(row["score"]),
        thumbnail_url=f"/api/figure-image?chunk_id={urllib.parse.quote(chunk_id)}&page={page}&kind=thumb",
        image_url=f"/api/figure-image?chunk_id={urllib.parse.quote(chunk_id)}&page={page}&kind=full",
        text=snippet(row["text"], 500),
    )


def citation_label(hit: SearchHit, index: int) -> str:
    if hit.start_page and hit.end_page and hit.start_page != hit.end_page:
        pages = f"pp. {hit.start_page}-{hit.end_page}"
    elif hit.start_page:
        pages = f"p. {hit.start_page}"
    else:
        pages = "page unknown"
    return f"[{index}] {hit.title} ({pages})"


def call_azure_openai(question: str, hits: list[SearchHit]) -> str:
    endpoint = require_env("AZURE_OPENAI_ENDPOINT").rstrip("/")
    key = require_env("AZURE_OPENAI_API_KEY")
    deployment = require_env("AZURE_OPENAI_DEPLOYMENT", "AZURE_OPENAI_CHAT_DEPLOYMENT")
    api_version = env_any("AZURE_OPENAI_API_VERSION", default="2024-02-01")

    evidence_blocks = []
    for index, hit in enumerate(hits, start=1):
        evidence_blocks.append(
            "\n".join(
                [
                    citation_label(hit, index),
                    f"Category: {hit.category or ''}; Tier: {hit.tier or ''}; Tags: {', '.join(hit.tags)}",
                    hit.text,
                ]
            )
        )
    evidence = "\n\n".join(evidence_blocks)

    system = (
        "You are a PBPK/PD research assistant. Answer only from the supplied literature chunks. "
        "Be precise, cautious, and scientific. If the evidence is insufficient, say what is missing. "
        "Use bracket citations like [1], [2] for factual claims."
    )
    user = f"Question:\n{question}\n\nEvidence:\n{evidence}"

    quoted_deployment = urllib.parse.quote(deployment, safe="")
    url = f"{endpoint}/openai/deployments/{quoted_deployment}/chat/completions?api-version={api_version}"
    payload = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
        "max_tokens": 1200,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "api-key": key},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


app = FastAPI(title="RAG-PBPK", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in env_any("ALLOWED_ORIGINS", default="*").split(",")],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
def warm_semantic_search() -> None:
    try:
        get_embedding_matrix()
    except Exception:
        pass


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        db_path = ensure_database()
        return {
            "ok": True,
            "database_size": db_path.stat().st_size,
            "auth_required": bool(os.environ.get("APP_PASSWORD")),
            "figures_enabled": figures_enabled(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "auth_required": bool(os.environ.get("APP_PASSWORD")),
            "figures_enabled": figures_enabled(),
        }


@app.post("/api/query", response_model=QueryResponse)
def query(req: QueryRequest, x_app_password: str | None = Header(default=None)) -> QueryResponse:
    check_password(x_app_password)
    hits = search_chunks(req.question, req.top_k, req.category, req.tier)
    answer = call_azure_openai(req.question, hits) if req.answer and hits else ""
    return QueryResponse(answer=answer, citations=hits)


@app.post("/api/search")
def search(req: QueryRequest, x_app_password: str | None = Header(default=None)) -> dict[str, Any]:
    check_password(x_app_password)
    hits = search_chunks(req.question, req.top_k, req.category, req.tier)
    return {"citations": hits}


@app.get("/api/categories")
def categories() -> dict[str, Any]:
    return {"categories": list_categories()}


@app.post("/api/figures")
def figures(req: QueryRequest, x_app_password: str | None = Header(default=None)) -> dict[str, Any]:
    check_password(x_app_password)
    if not figures_enabled():
        raise HTTPException(status_code=404, detail="Figure retrieval is not enabled on this deployment")
    rows = likely_figure_rows(req.question, req.top_k)
    return {"figures": [build_figure_hit(row) for row in rows]}


@app.get("/api/figure-image")
def figure_image(
    chunk_id: str = Query(...),
    page: int = Query(..., ge=1),
    kind: str = Query("thumb", pattern="^(thumb|full)$"),
) -> FileResponse:
    if not figures_enabled():
        raise HTTPException(status_code=404, detail="Figure retrieval is not enabled on this deployment")
    row = get_chunk(chunk_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Chunk not found")
    image_path = render_pdf_page(row["locator"], page, kind)
    return FileResponse(image_path, media_type="image/png")
