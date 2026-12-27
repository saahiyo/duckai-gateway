"""FastAPI wrapper around the reverse-engineered Duck.ai API client.

Provides:
- Model listing & per-conversation model / reasoning-effort switching
- Stateful multi-turn conversations (persisted in local SQLite, resubmitted to Duck.ai)
- Local persistent memory store (17 Duck.ai categories) + upstream /memory/check proxy
- OpenAI-compatible POST /v1/chat/completions endpoint
- Upstream /v1/capabilities, /v1/status, and /v1/country proxies

Important:
Duck.ai enforces its Fraud & Abuse JS challenge (``x-vqd-hash-1``) on
``POST /duckchat/v1/chat`` (HTTP 418 ``ERR_CHALLENGE`` without a valid token).
This server does NOT compute, solve, or bypass that challenge. Pass a valid
``DUCKAI_VQD_HASH_1`` via ``.env`` or ``vqd_hash`` in the request body.
"""

from __future__ import annotations

import hmac
import json
import os
import sqlite3
import time
import uuid
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import requests
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from duckai_client import (
    MEMORY_CATEGORIES,
    MEMORY_MAX_TEXT_CHARS,
    MEMORY_MAX_TOTAL,
    MODELS,
    DuckAIChallengeError,
    DuckAIClient,
    DuckAIConversation,
    MemoryItem,
)

DB_PATH = Path(__file__).resolve().parent / "duckapi.db"
DASHBOARD_PATH = Path(__file__).resolve().parent / "dashboard.html"
REQUEST_LOGS: deque[dict[str, Any]] = deque(maxlen=150)

app = FastAPI(
    title="Duck.ai Local API",
    version="0.2.0",
    description="Local FastAPI gateway for Duck.ai with OpenAI & Anthropic protocol parity, SQLite conversations, and memory.",
)
client = DuckAIClient()


def _load_local_env(key: str) -> str | None:
    """Read an optional setting from os.environ first, then local .env."""
    env_val = os.environ.get(key)
    if env_val:
        return env_val.strip()
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key:
                val = v.strip().strip('"').strip("'")
                return val or None
    return None


def _configured_api_key() -> str | None:
    return _load_local_env("DUCKAPI_API_KEY")


def _error_type_for_status(status_code: int) -> str:
    if status_code == 401:
        return "authentication_error"
    if status_code == 403:
        return "permission_error"
    if status_code == 404:
        return "not_found_error"
    if status_code == 429:
        return "rate_limit_error"
    if status_code == 418:
        return "challenge_error"
    if 400 <= status_code < 500:
        return "invalid_request_error"
    return "api_error"


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    req_id = request.headers.get("x-request-id") or f"req_{uuid.uuid4().hex}"
    request.state.request_id = req_id
    if request.url.path.startswith("/v1/"):
        expected = _configured_api_key()
        if expected:
            auth_header = request.headers.get("authorization", "")
            supplied = ""
            if auth_header.lower().startswith("bearer "):
                supplied = auth_header[7:].strip()
            elif request.headers.get("x-api-key"):
                supplied = request.headers.get("x-api-key", "").strip()
            if not supplied or not hmac.compare_digest(supplied, expected):
                msg = "Invalid or missing API key. Provide Authorization: Bearer <key> or x-api-key header."
                return JSONResponse(
                    status_code=401,
                    content={
                        "detail": msg,
                        "error": {
                            "message": msg,
                            "type": "authentication_error",
                            "code": "authentication_error",
                            "param": None,
                        },
                        "request_id": req_id,
                    },
                    headers={"X-Request-ID": req_id},
                )
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    response.headers["X-Request-ID"] = req_id
    if request.url.path != "/v1/logs":
        REQUEST_LOGS.appendleft(
            {
                "ts": time.time(),
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": elapsed_ms,
                "request_id": req_id,
            }
        )
    return response


@app.exception_handler(HTTPException)
async def standardized_http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None)
    if isinstance(exc.detail, dict):
        message = str(exc.detail.get("message") or exc.detail)
        code = exc.detail.get("error") or str(exc.status_code)
    else:
        message = str(exc.detail)
        code = _error_type_for_status(exc.status_code)
    payload: dict[str, Any] = {
        "detail": exc.detail,
        "error": {
            "message": message,
            "type": _error_type_for_status(exc.status_code),
            "code": code,
            "param": None,
        },
    }
    if req_id:
        payload["request_id"] = req_id
    return JSONResponse(
        status_code=exc.status_code,
        content=payload,
        headers={"X-Request-ID": req_id} if req_id else None,
    )


def _require_api_key(request: Request) -> None:
    expected = _configured_api_key()
    if not expected:
        return
    auth_header = request.headers.get("authorization", "")
    supplied = ""
    if auth_header.lower().startswith("bearer "):
        supplied = auth_header[7:].strip()
    elif request.headers.get("x-api-key"):
        supplied = request.headers.get("x-api-key", "").strip()
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Provide Authorization: Bearer <key> or x-api-key header.",
        )


# ---------------------------------------------------------------------------
# Minimal SQLite storage for conversations and persistent memories
# ---------------------------------------------------------------------------

def _init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT,
                model TEXT NOT NULL,
                reasoning_effort TEXT NOT NULL,
                system_prompt TEXT,
                messages_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        cols = {row[1] for row in conn.execute("PRAGMA table_info(conversations)").fetchall()}
        if "system_prompt" not in cols:
            conn.execute("ALTER TABLE conversations ADD COLUMN system_prompt TEXT")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                id UNINDEXED,
                category,
                text
            )
            """
        )
        conn.execute(
            """
            INSERT INTO memories_fts (id, category, text)
            SELECT m.id, m.category, m.text FROM memories m
            WHERE NOT EXISTS (SELECT 1 FROM memories_fts f WHERE f.id = m.id)
            """
        )
        conn.commit()


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


_init_db()


def _load_memories() -> list[dict[str, Any]]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT id, category, text, created_at FROM memories ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def _get_conversation_row(conversation_id: str) -> sqlite3.Row:
    with _db() as conn:
        row = conn.execute(
            "SELECT * FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Conversation {conversation_id!r} not found")
    return row


def _row_to_conversation_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "model": row["model"],
        "reasoning_effort": row["reasoning_effort"],
        "system_prompt": row["system_prompt"] if "system_prompt" in row.keys() else None,
        "messages": json.loads(row["messages_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _validate_model_and_effort(model: str, reasoning_effort: str | None) -> str:
    spec = MODELS.get(model)
    if spec is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model {model!r}. Valid models: {', '.join(MODELS)}",
        )
    if reasoning_effort is None:
        return spec.supported_reasoning_effort[0] if spec.supported_reasoning_effort else "none"
    if spec.supported_reasoning_effort and reasoning_effort not in spec.supported_reasoning_effort:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model {model!r} supports reasoning efforts "
                f"{list(spec.supported_reasoning_effort)}, got {reasoning_effort!r}"
            ),
        )
    return reasoning_effort


def _to_upstream_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI-style {role, content} messages into Duck.ai's message format."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "user":
            if isinstance(content, list):
                out.append({"role": "user", "content": content})
            else:
                out.append({"role": "user", "content": [{"type": "text", "text": str(content)}]})
        elif role == "assistant":
            item: dict[str, Any] = {"role": "assistant", "content": "" if msg.get("parts") else str(content)}
            if msg.get("parts"):
                item["parts"] = msg["parts"]
            out.append(item)
        else:
            # Duck.ai free chat schema accepts user/assistant roles; fold system prompts into user text.
            out.append({"role": "user", "content": [{"type": "text", "text": f"[{role}]\n{content}"}]})
    return out


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class CreateConversationRequest(BaseModel):
    model: str = "gpt-6-luna"
    reasoning_effort: str | None = None
    title: str | None = None
    system_prompt: str | None = None


class UpdateConversationRequest(BaseModel):
    model: str | None = None
    reasoning_effort: str | None = None
    title: str | None = None
    system_prompt: str | None = None


class ForkConversationRequest(BaseModel):
    model: str | None = None
    reasoning_effort: str | None = None
    title: str | None = None
    system_prompt: str | None = None


class ConversationChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    model: str | None = None
    reasoning_effort: str | None = None
    use_memories: bool = True
    can_use_tools: bool = True
    can_use_web_search: bool | None = None
    vqd_hash: str | None = None


class MemoryCreateRequest(BaseModel):
    category: str
    text: str = Field(..., min_length=1, max_length=MEMORY_MAX_TEXT_CHARS)


class MemoryReplaceCheckRequest(BaseModel):
    category: str
    saved: list[str]
    new: list[str]


class ChatCompletionRequest(BaseModel):
    model: str = "gpt-6-luna"
    messages: list[dict[str, Any]]
    reasoning_effort: str | None = None
    conversation_id: str | None = None
    use_memories: bool = True
    can_use_tools: bool = True
    can_use_web_search: bool | None = None
    vqd_hash: str | None = None
    stream: bool = False


class AnthropicMessageRequest(BaseModel):
    model: str = "claude-haiku-5-5"
    messages: list[dict[str, Any]]
    max_tokens: int = 1024
    system: str | list[dict[str, Any]] | None = None
    reasoning_effort: str | None = None
    use_memories: bool = True
    can_use_tools: bool = True
    can_use_web_search: bool | None = None
    vqd_hash: str | None = None
    stream: bool = False


# ---------------------------------------------------------------------------
# Health & upstream metadata routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    if not DASHBOARD_PATH.is_file():
        raise HTTPException(status_code=404, detail="dashboard.html not found")
    return FileResponse(DASHBOARD_PATH, media_type="text/html; charset=utf-8")


@app.get("/v1/logs")
def get_request_logs(limit: int = Query(default=50, ge=1, le=150)) -> dict[str, Any]:
    items = list(REQUEST_LOGS)[:limit]
    return {"count": len(items), "data": items}


@app.delete("/v1/logs")
def clear_request_logs() -> dict[str, Any]:
    REQUEST_LOGS.clear()
    return {"cleared": True}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "has_vqd_hash": bool(client.vqd_hash),
        "has_auth_token": bool(client.auth_token),
        "api_key_required": bool(_configured_api_key()),
        "models_count": len(MODELS),
        "memory_categories_count": len(MEMORY_CATEGORIES),
    }


@app.get("/v1/models")
def list_models(tier: str | None = Query(default=None, description="free | plus | pro | internal")) -> dict[str, Any]:
    specs = client.list_models(tier) if tier else sorted(MODELS.values(), key=lambda m: m.cost_rank)
    return {
        "object": "list",
        "data": [
            {
                "id": s.id,
                "object": "model",
                "owned_by": s.provider,
                "name": f"{s.name} {s.variant}".strip(),
                "short_name": s.short_name,
                "model_type": s.model_type,
                "supported_reasoning_effort": list(s.supported_reasoning_effort),
                "available_to": list(s.available_to),
                "supports_images": s.supports_images,
                "supports_files": s.supports_files,
                "supports_read_memory": s.supports_read_memory,
                "is_open_source": s.is_open_source,
                "is_encrypted": s.is_encrypted,
                "input_char_limit": s.input_char_limit,
                "cost_rank": s.cost_rank,
            }
            for s in specs
        ],
    }


@app.get("/v1/country")
def get_country() -> dict[str, Any]:
    try:
        return client.get_country()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/v1/capabilities")
def get_capabilities() -> dict[str, Any]:
    try:
        return client.get_capabilities()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/v1/status")
def get_status() -> dict[str, Any]:
    try:
        status, challenge = client.get_status(accept_vqd=True)
        return {
            **status,
            "vqd_challenge_received": bool(challenge),
            "vqd_challenge_length": len(challenge or ""),
        }
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Persistent Memory routes (local SQLite + upstream proxy)
# ---------------------------------------------------------------------------

@app.get("/v1/memory/categories")
def memory_categories() -> dict[str, Any]:
    return {
        "max_total": MEMORY_MAX_TOTAL,
        "max_text_chars": MEMORY_MAX_TEXT_CHARS,
        "categories": MEMORY_CATEGORIES,
    }


@app.get("/v1/memory/search")
def search_memories(
    q: str = Query(..., min_length=1, description="Search query (FTS5 with LIKE fallback)"),
    category: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    with _db() as conn:
        try:
            sql = (
                "SELECT m.id, m.category, m.text, m.created_at "
                "FROM memories_fts f JOIN memories m ON f.id = m.id "
                "WHERE memories_fts MATCH ?"
            )
            params: list[Any] = [q]
            if category:
                sql += " AND m.category = ?"
                params.append(category)
            sql += " ORDER BY m.created_at DESC LIMIT ?"
            params.append(limit)
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            like = f"%{q}%"
            sql = "SELECT id, category, text, created_at FROM memories WHERE text LIKE ?"
            params = [like]
            if category:
                sql += " AND category = ?"
                params.append(category)
            sql += " ORDER BY created_at DESC LIMIT ?"
            params.append(limit)
            rows = conn.execute(sql, params).fetchall()
    data = [dict(r) for r in rows]
    return {"query": q, "count": len(data), "data": data}


@app.get("/v1/memory")
def list_memories() -> dict[str, Any]:
    items = _load_memories()
    return {"count": len(items), "data": items}


@app.post("/v1/memory", status_code=201)
def create_memory(body: MemoryCreateRequest) -> dict[str, Any]:
    if body.category not in MEMORY_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown category {body.category!r}. Valid: {', '.join(sorted(MEMORY_CATEGORIES))}",
        )
    existing = _load_memories()
    if len(existing) >= MEMORY_MAX_TOTAL:
        raise HTTPException(status_code=400, detail=f"Maximum of {MEMORY_MAX_TOTAL} memories reached")
    cat_meta = MEMORY_CATEGORIES[body.category]
    cat_items = [m for m in existing if m["category"] == body.category]
    if cat_meta["values"] == "one" and cat_items:
        with _db() as conn:
            conn.execute("DELETE FROM memories_fts WHERE category = ?", (body.category,))
            conn.execute("DELETE FROM memories WHERE category = ?", (body.category,))
    elif len(cat_items) >= cat_meta["cap"]:
        raise HTTPException(
            status_code=400,
            detail=f"Category {body.category!r} reached cap of {cat_meta['cap']}",
        )
    mem_id = str(uuid.uuid4())
    now = time.time()
    with _db() as conn:
        conn.execute(
            "INSERT INTO memories (id, category, text, created_at) VALUES (?, ?, ?, ?)",
            (mem_id, body.category, body.text, now),
        )
        conn.execute(
            "INSERT INTO memories_fts (id, category, text) VALUES (?, ?, ?)",
            (mem_id, body.category, body.text),
        )
    return {"id": mem_id, "category": body.category, "text": body.text, "created_at": now}


@app.delete("/v1/memory/{memory_id}")
def delete_memory(memory_id: str) -> dict[str, Any]:
    with _db() as conn:
        cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        conn.execute("DELETE FROM memories_fts WHERE id = ?", (memory_id,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail=f"Memory {memory_id!r} not found")
    return {"deleted": True, "id": memory_id}


@app.post("/v1/memory/check")
def upstream_memory_check(body: MemoryCreateRequest) -> dict[str, Any]:
    try:
        return client.memory_check(body.category, body.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 502
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.post("/v1/memory/replace-check")
def upstream_memory_replace_check(body: MemoryReplaceCheckRequest) -> dict[str, Any]:
    try:
        return client.memory_replace_check(body.category, body.saved, body.new)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 502
        raise HTTPException(status_code=status, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Stateful conversation routes
# ---------------------------------------------------------------------------

@app.post("/v1/conversations", status_code=201)
def create_conversation(body: CreateConversationRequest) -> dict[str, Any]:
    effort = _validate_model_and_effort(body.model, body.reasoning_effort)
    conv_id = str(uuid.uuid4())
    now = time.time()
    with _db() as conn:
        conn.execute(
            """
            INSERT INTO conversations (id, title, model, reasoning_effort, system_prompt, messages_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (conv_id, body.title, body.model, effort, body.system_prompt, "[]", now, now),
        )
    return {
        "id": conv_id,
        "title": body.title,
        "model": body.model,
        "reasoning_effort": effort,
        "system_prompt": body.system_prompt,
        "messages": [],
        "created_at": now,
        "updated_at": now,
    }


@app.get("/v1/conversations")
def list_conversations() -> dict[str, Any]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT id, title, model, reasoning_effort, system_prompt, created_at, updated_at, "
            "json_array_length(messages_json) AS message_count "
            "FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
    return {"count": len(rows), "data": [dict(r) for r in rows]}


@app.get("/v1/conversations/search")
def search_conversations(
    q: str = Query(..., min_length=1),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    like = f"%{q}%"
    with _db() as conn:
        rows = conn.execute(
            "SELECT id, title, model, reasoning_effort, system_prompt, created_at, updated_at, "
            "json_array_length(messages_json) AS message_count "
            "FROM conversations "
            "WHERE COALESCE(title, '') LIKE ? OR COALESCE(system_prompt, '') LIKE ? OR messages_json LIKE ? "
            "ORDER BY updated_at DESC LIMIT ?",
            (like, like, like, limit),
        ).fetchall()
    data = [dict(r) for r in rows]
    return {"query": q, "count": len(data), "data": data}


@app.get("/v1/conversations/{conversation_id}")
def get_conversation(conversation_id: str) -> dict[str, Any]:
    return _row_to_conversation_dict(_get_conversation_row(conversation_id))


@app.patch("/v1/conversations/{conversation_id}")
def update_conversation(conversation_id: str, body: UpdateConversationRequest) -> dict[str, Any]:
    row = _get_conversation_row(conversation_id)
    model = body.model or row["model"]
    effort = _validate_model_and_effort(
        model,
        body.reasoning_effort if body.reasoning_effort is not None else row["reasoning_effort"],
    )
    title = body.title if body.title is not None else row["title"]
    system_prompt = body.system_prompt if body.system_prompt is not None else row["system_prompt"]
    now = time.time()
    with _db() as conn:
        conn.execute(
            "UPDATE conversations SET model = ?, reasoning_effort = ?, title = ?, system_prompt = ?, updated_at = ? WHERE id = ?",
            (model, effort, title, system_prompt, now, conversation_id),
        )
    return _row_to_conversation_dict(_get_conversation_row(conversation_id))


@app.post("/v1/conversations/{conversation_id}/fork", status_code=201)
def fork_conversation(conversation_id: str, body: ForkConversationRequest | None = None) -> dict[str, Any]:
    row = _get_conversation_row(conversation_id)
    req = body or ForkConversationRequest()
    model = req.model or row["model"]
    effort = _validate_model_and_effort(
        model,
        req.reasoning_effort if req.reasoning_effort is not None else row["reasoning_effort"],
    )
    title = req.title if req.title is not None else (f"{row['title']} (fork)" if row["title"] else "Forked conversation")
    system_prompt = req.system_prompt if req.system_prompt is not None else row["system_prompt"]
    new_id = str(uuid.uuid4())
    now = time.time()
    with _db() as conn:
        conn.execute(
            """
            INSERT INTO conversations (id, title, model, reasoning_effort, system_prompt, messages_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (new_id, title, model, effort, system_prompt, row["messages_json"], now, now),
        )
    forked = _row_to_conversation_dict(_get_conversation_row(new_id))
    forked["forked_from"] = conversation_id
    return forked


@app.get("/v1/conversations/{conversation_id}/export", response_model=None)
def export_conversation(
    conversation_id: str,
    format: str = Query(default="json", pattern="^(json|markdown)$"),
) -> dict[str, Any] | PlainTextResponse:
    conv = _row_to_conversation_dict(_get_conversation_row(conversation_id))
    if format == "json":
        return conv
    lines = [
        f"# {conv['title'] or 'Conversation'}",
        "",
        f"- **ID:** `{conv['id']}`",
        f"- **Model:** `{conv['model']}`",
        f"- **Reasoning Effort:** `{conv['reasoning_effort']}`",
    ]
    if conv.get("system_prompt"):
        lines.extend(["", "## System Prompt", "", conv["system_prompt"]])
    lines.extend(["", "## Messages", ""])
    for msg in conv["messages"]:
        role = str(msg.get("role", "user")).capitalize()
        text = _extract_text(msg.get("content", ""))
        lines.extend([f"### {role}", "", text, ""])
    return PlainTextResponse("\n".join(lines), media_type="text/markdown; charset=utf-8")


@app.delete("/v1/conversations/{conversation_id}")
def delete_conversation(conversation_id: str) -> dict[str, Any]:
    with _db() as conn:
        cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail=f"Conversation {conversation_id!r} not found")
    return {"deleted": True, "id": conversation_id}


def _handle_challenge_error(exc: DuckAIChallengeError) -> HTTPException:
    return HTTPException(
        status_code=418,
        detail={
            "error": "ERR_CHALLENGE",
            "message": str(exc),
            "overrideCode": exc.payload.get("overrideCode"),
        },
    )


@app.post("/v1/conversations/{conversation_id}/chat")
def conversation_chat(conversation_id: str, body: ConversationChatRequest) -> dict[str, Any]:
    row = _get_conversation_row(conversation_id)
    model = body.model or row["model"]
    effort = _validate_model_and_effort(
        model,
        body.reasoning_effort if body.reasoning_effort is not None else row["reasoning_effort"],
    )
    memories = (
        [MemoryItem(category=m["category"], text=m["text"]) for m in _load_memories()]
        if body.use_memories
        else []
    )
    conv = DuckAIConversation(model=model, reasoning_effort=effort, memories=memories)
    conv.messages = json.loads(row["messages_json"])
    conv.title = row["title"]
    sys_prompt = row["system_prompt"] if "system_prompt" in row.keys() else None
    injected_sys = False
    if sys_prompt and not conv.messages:
        conv.messages.append({"role": "user", "content": [{"type": "text", "text": f"[system]\n{sys_prompt}"}]})
        injected_sys = True

    try:
        result = client.chat(
            conv,
            body.message,
            can_use_tools=body.can_use_tools,
            can_use_web_search=body.can_use_web_search,
            vqd_hash=body.vqd_hash,
        )
    except DuckAIChallengeError as exc:
        raise _handle_challenge_error(exc) from exc
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 502
        raise HTTPException(status_code=status, detail=str(exc)) from exc

    now = time.time()
    persisted_messages = conv.messages[1:] if injected_sys else conv.messages
    with _db() as conn:
        conn.execute(
            """
            UPDATE conversations
            SET title = ?, model = ?, reasoning_effort = ?, messages_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (conv.title, conv.model, conv.reasoning_effort, json.dumps(persisted_messages), now, conversation_id),
        )

    return {
        "conversation_id": conversation_id,
        "title": conv.title,
        "model": result.model,
        "reasoning_effort": conv.reasoning_effort,
        "reply": result.text,
        "memory_categories_read": result.memory_categories_read,
        "has_next_vqd_challenge": bool(result.next_vqd_challenge),
    }


# ---------------------------------------------------------------------------
# OpenAI-compatible chat completions route
# ---------------------------------------------------------------------------

def _extract_text(content: Any) -> str:
    """Extract plain text from a string or list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


def _openai_sse_stream(cmpl_id: str, created: int, model: str, text: str) -> Iterator[str]:
    base = {"id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model}
    first = {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
    yield f"data: {json.dumps(first)}\n\n"
    if text:
        chunk_size = 64
        for i in range(0, len(text), chunk_size):
            chunk = {
                **base,
                "choices": [{"index": 0, "delta": {"content": text[i : i + chunk_size]}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
    end = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    yield f"data: {json.dumps(end)}\n\n"
    yield "data: [DONE]\n\n"


def _anthropic_sse_stream(msg_id: str, model: str, text: str) -> Iterator[str]:
    def emit(event: str, data: dict[str, Any]) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    yield emit(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )
    yield emit(
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    )
    if text:
        chunk_size = 64
        for i in range(0, len(text), chunk_size):
            yield emit(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": text[i : i + chunk_size]},
                },
            )
    yield emit("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield emit(
        "message_delta",
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 0}},
    )
    yield emit("message_stop", {"type": "message_stop"})


@app.post("/v1/chat/completions", response_model=None)
def chat_completions(body: ChatCompletionRequest) -> dict[str, Any] | StreamingResponse:
    effort = _validate_model_and_effort(body.model, body.reasoning_effort)
    memories = (
        [MemoryItem(category=m["category"], text=m["text"]) for m in _load_memories()]
        if body.use_memories
        else []
    )
    conv = DuckAIConversation(model=body.model, reasoning_effort=effort, memories=memories)

    existing_row = _get_conversation_row(body.conversation_id) if body.conversation_id else None
    if existing_row is not None:
        conv.messages = json.loads(existing_row["messages_json"])
        conv.title = existing_row["title"]
        if not body.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")
        last = body.messages[-1]
        prompt = _extract_text(last.get("content", ""))
        conv.messages.extend(_to_upstream_messages(body.messages[:-1]))
    else:
        if not body.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")
        converted = _to_upstream_messages(body.messages)
        last = converted[-1]
        if last.get("role") != "user":
            raise HTTPException(status_code=400, detail="Last message must have role 'user'")
        conv.messages = converted[:-1]
        prompt = (
            last["content"][0]["text"]
            if isinstance(last["content"], list) and last["content"]
            else str(last.get("content", ""))
        )

    try:
        result = client.chat(
            conv,
            prompt,
            can_use_tools=body.can_use_tools,
            can_use_web_search=body.can_use_web_search,
            vqd_hash=body.vqd_hash,
        )
    except DuckAIChallengeError as exc:
        raise _handle_challenge_error(exc) from exc
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 502
        raise HTTPException(status_code=status, detail=str(exc)) from exc

    if existing_row is not None:
        with _db() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, model = ?, reasoning_effort = ?, messages_json = ?, updated_at = ? WHERE id = ?",
                (conv.title, conv.model, conv.reasoning_effort, json.dumps(conv.messages), time.time(), body.conversation_id),
            )

    cmpl_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    if body.stream:
        return StreamingResponse(
            _openai_sse_stream(cmpl_id, created, result.model, result.text),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return {
        "id": cmpl_id,
        "object": "chat.completion",
        "created": created,
        "model": result.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.text},
                "finish_reason": "stop",
            }
        ],
        "duckai": {
            "title": result.title,
            "reasoning_effort": effort,
            "memory_categories_read": result.memory_categories_read,
            "has_next_vqd_challenge": bool(result.next_vqd_challenge),
            "conversation_id": body.conversation_id,
        },
    }


# ---------------------------------------------------------------------------
# Anthropic-compatible Messages route
# ---------------------------------------------------------------------------

@app.post("/v1/messages", response_model=None)
def anthropic_messages(body: AnthropicMessageRequest) -> dict[str, Any] | StreamingResponse:
    effort = _validate_model_and_effort(body.model, body.reasoning_effort)
    if not body.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    memories = (
        [MemoryItem(category=m["category"], text=m["text"]) for m in _load_memories()]
        if body.use_memories
        else []
    )
    conv = DuckAIConversation(model=body.model, reasoning_effort=effort, memories=memories)

    normalized: list[dict[str, Any]] = []
    if body.system:
        sys_text = _extract_text(body.system)
        if sys_text:
            normalized.append({"role": "system", "content": sys_text})
    for msg in body.messages:
        normalized.append({"role": msg.get("role", "user"), "content": _extract_text(msg.get("content", ""))})

    converted = _to_upstream_messages(normalized)
    last = converted[-1]
    if last.get("role") != "user":
        raise HTTPException(status_code=400, detail="Last message must have role 'user'")
    conv.messages = converted[:-1]
    prompt = (
        last["content"][0]["text"]
        if isinstance(last["content"], list) and last["content"]
        else str(last.get("content", ""))
    )

    try:
        result = client.chat(
            conv,
            prompt,
            can_use_tools=body.can_use_tools,
            can_use_web_search=body.can_use_web_search,
            vqd_hash=body.vqd_hash,
        )
    except DuckAIChallengeError as exc:
        raise _handle_challenge_error(exc) from exc
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 502
        raise HTTPException(status_code=status, detail=str(exc)) from exc

    msg_id = f"msg_{uuid.uuid4().hex}"
    if body.stream:
        return StreamingResponse(
            _anthropic_sse_stream(msg_id, result.model, result.text),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": result.text}],
        "model": result.model,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
