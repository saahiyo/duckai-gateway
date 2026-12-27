# Duck.ai Local API (`duckapi`)

Lightweight FastAPI gateway over Duck.ai with OpenAI-compatible `/v1/chat/completions`, Anthropic-compatible `/v1/messages`, SSE streaming, optional API key auth, stateful SQLite conversations, and 17 persistent memory categories — zero browser or Playwright dependencies.

> **Unofficial project:** Not affiliated with, endorsed by, or supported by DuckDuckGo.

> **Anti-bot challenge notice (`x-vqd-hash-1`):**
> `POST /duckchat/v1/chat` enforces DuckDuckGo's Fraud & Abuse JS challenge. Without a valid browser-computed `x-vqd-hash-1` token, Duck.ai returns HTTP `418` (`ERR_CHALLENGE`). This server does **not** execute, solve, or bypass that challenge. Supply `DUCKAI_VQD_HASH_1` in `.env` or pass `"vqd_hash": "..."` in the request body.

## Setup & Run

```bash
cd duckapi
cp .env.example .env
pip install -r requirements.txt
python app.py
# Or: uvicorn app:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`
Built-in web console: `http://127.0.0.1:8000/` (models, 17-category FTS5 memory manager, chat playground with fork/export, and live request logs — zero build step)

### Docker

```bash
docker build -t duckapi .
docker run --rm -p 8000:8000 --env-file .env duckapi
```

### Run Tests

```bash
pip install pytest httpx
pytest
```

## Files

- `app.py` — FastAPI server + SQLite storage (`duckapi.db` created automatically on startup)
- `dashboard.html` — Single-file dark console served at `GET /` (no Node/npm build step)
- `duckai_client.py` — Underlying `requests.Session` Duck.ai client, model catalog, and memory categories
- `tests/test_api.py` — Pytest suite (isolated SQLite DB, mocked upstream)
- `Dockerfile` / `pyproject.toml` / `.github/workflows/ci.yml` — Packaging, containerization, and CI
- `.env.example` / `.gitignore` — Runtime configuration template

## Endpoints

### System & Metadata
- `GET /` — Built-in web dashboard (Playground, Models, Memory, Request Log)
- `GET /health` — Server health and whether `DUCKAI_VQD_HASH_1` / `DUCKAI_AUTH_TOKEN` / `DUCKAPI_API_KEY` are set
- `GET /v1/logs` / `DELETE /v1/logs` — Inspect or clear the in-memory ring buffer of the last 150 requests
- `GET /v1/models?tier=free` — Model catalog (omit `tier` to list all 10 models; filter by `free`, `plus`, `pro`, `internal`)
- `GET /v1/country` — Proxies Duck.ai `GET /country.json`
- `GET /v1/capabilities` — Proxies Duck.ai `GET /duckchat/v1/capabilities`
- `GET /v1/status` — Proxies Duck.ai `GET /duckchat/v1/status` (reports whether an `x-vqd-hash-1` challenge was returned)

### Persistent Memory (local SQLite + upstream proxy)
- `GET /v1/memory/categories` — All 17 Duck.ai memory categories, caps, and injection rules
- `GET /v1/memory` — List stored local memory items
- `GET /v1/memory/search?q=...` — Full-text search across memories (SQLite FTS5 with `LIKE` fallback)
- `POST /v1/memory` — Create a memory item (`{"category": "food", "text": "Likes mangoes"}`)
- `DELETE /v1/memory/{memory_id}` — Delete a memory item
- `POST /v1/memory/check` — Proxies Duck.ai `POST /duckchat/v1/memory/check` (returns `404 ERR_MEMORY_DISABLED` on free tier)
- `POST /v1/memory/replace-check` — Proxies Duck.ai `POST /duckchat/v1/memory/replace-check` (returns `404 ERR_MEMORY_DISABLED` on free tier)

### Conversations (multi-turn memory, system prompts, forking & export)
- `POST /v1/conversations` — Create a conversation (`{"model": "gpt-6-luna", "reasoning_effort": "none", "system_prompt": "..."}`)
- `GET /v1/conversations` — List saved conversations
- `GET /v1/conversations/search?q=...` — Search conversations across titles, system prompts, and message history
- `GET /v1/conversations/{id}` — Retrieve full message history
- `PATCH /v1/conversations/{id}` — Switch `model`, `reasoning_effort`, `title`, or `system_prompt`
- `POST /v1/conversations/{id}/fork` — Clone a conversation (optionally overriding `model`, `reasoning_effort`, `title`, or `system_prompt`)
- `GET /v1/conversations/{id}/export?format=json|markdown` — Export full conversation as JSON or Markdown
- `DELETE /v1/conversations/{id}` — Delete a conversation
- `POST /v1/conversations/{id}/chat` — Send a message (resubmits full history + system prompt + reasoning parts + local memories)

### OpenAI- & Anthropic-Compatible Chat
- `POST /v1/chat/completions` — Accepts `model`, `messages`, optional `reasoning_effort`, `conversation_id`, `use_memories`, `vqd_hash`, and `stream` (`true` emits OpenAI SSE chunks ending in `[DONE]`)
- `POST /v1/messages` — Anthropic Messages API compatibility (`model`, `messages`, optional `system`, `max_tokens`, `stream`, `reasoning_effort`, `use_memories`, `vqd_hash`)

### Security & Observability
- Set `DUCKAPI_API_KEY` in `.env` (or environment) to protect all `/v1/*` routes with `Authorization: Bearer <key>` or `x-api-key: <key>`. Leave unset for local unauthenticated access. `/health` always stays public.
- Every response includes an `X-Request-ID` header (echoed if provided by the client).
- Errors return standardized OpenAI-style `{"error": {"message", "type", "code", "param"}, "request_id", "detail"}` payloads.

## Quick Examples

```bash
# List free models
curl http://127.0.0.1:8000/v1/models?tier=free

# Save a persistent memory item
curl -X POST http://127.0.0.1:8000/v1/memory \
  -H "Content-Type: application/json" \
  -d '{"category":"food","text":"Likes mangoes"}'

# Create a conversation and switch models
curl -X POST http://127.0.0.1:8000/v1/conversations \
  -H "Content-Type: application/json" \
  -d '{"model":"claude-haiku-5-5","reasoning_effort":"none"}'

# Send a message (requires valid vqd_hash or DUCKAI_VQD_HASH_1 in .env)
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-6-luna","messages":[{"role":"user","content":"Hello"}]}'
```

## License

MIT — see [LICENSE](LICENSE).
