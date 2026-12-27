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

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import requests
from fastapi import FastAPI, HTTPException, Query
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

app = FastAPI(
    title="Duck.ai Local API",
    version="0.1.0",
    description="Local FastAPI wrapper for Duck.ai chat, models, and memory.",
)
client = DuckAIClient()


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
                messages_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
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


class UpdateConversationRequest(BaseModel):
    model: str | None = None
    reasoning_effort: str | None = None
    title: str | None = None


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


# ---------------------------------------------------------------------------
# Health & upstream metadata routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "has_vqd_hash": bool(client.vqd_hash),
        "has_auth_token": bool(client.auth_token),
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
    return {"id": mem_id, "category": body.category, "text": body.text, "created_at": now}


@app.delete("/v1/memory/{memory_id}")
def delete_memory(memory_id: str) -> dict[str, Any]:
    with _db() as conn:
        cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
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
            INSERT INTO conversations (id, title, model, reasoning_effort, messages_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (conv_id, body.title, body.model, effort, "[]", now, now),
        )
    return {
        "id": conv_id,
        "title": body.title,
        "model": body.model,
        "reasoning_effort": effort,
        "messages": [],
        "created_at": now,
        "updated_at": now,
    }


@app.get("/v1/conversations")
def list_conversations() -> dict[str, Any]:
    with _db() as conn:
        rows = conn.execute(
            "SELECT id, title, model, reasoning_effort, created_at, updated_at, "
            "json_array_length(messages_json) AS message_count "
            "FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
    return {"count": len(rows), "data": [dict(r) for r in rows]}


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
    now = time.time()
    with _db() as conn:
        conn.execute(
            "UPDATE conversations SET model = ?, reasoning_effort = ?, title = ?, updated_at = ? WHERE id = ?",
            (model, effort, title, now, conversation_id),
        )
    return _row_to_conversation_dict(_get_conversation_row(conversation_id))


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
    with _db() as conn:
        conn.execute(
            """
            UPDATE conversations
            SET title = ?, model = ?, reasoning_effort = ?, messages_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (conv.title, conv.model, conv.reasoning_effort, json.dumps(conv.messages), now, conversation_id),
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

@app.post("/v1/chat/completions")
def chat_completions(body: ChatCompletionRequest) -> dict[str, Any]:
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
        prompt = str(last.get("content", ""))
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

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
