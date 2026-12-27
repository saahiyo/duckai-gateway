"""Unit and API tests for duckapi (isolated SQLite DB, mocked upstream)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as duckapp  # noqa: E402
from duckai_client import DuckAIChallengeError  # noqa: E402


@pytest.fixture()
def test_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_file = tmp_path / "test_duckapi.db"
    monkeypatch.setattr(duckapp, "DB_PATH", db_file)
    duckapp._init_db()
    return TestClient(duckapp.app)


def test_health(test_client: TestClient) -> None:
    res = test_client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["models_count"] >= 1
    assert body["memory_categories_count"] == 17


def test_models_catalog_and_tier_filter(test_client: TestClient) -> None:
    all_res = test_client.get("/v1/models")
    assert all_res.status_code == 200
    all_ids = [m["id"] for m in all_res.json()["data"]]
    assert "gpt-6-luna" in all_ids

    free_res = test_client.get("/v1/models?tier=free")
    assert free_res.status_code == 200
    free_ids = [m["id"] for m in free_res.json()["data"]]
    assert len(free_ids) <= len(all_ids)
    assert "gpt-6-luna" in free_ids


def test_memory_categories_and_crud(test_client: TestClient) -> None:
    cats = test_client.get("/v1/memory/categories")
    assert cats.status_code == 200
    assert len(cats.json()["categories"]) == 17

    created = test_client.post("/v1/memory", json={"category": "food", "text": "Likes mangoes"})
    assert created.status_code == 201
    mem_id = created.json()["id"]

    listed = test_client.get("/v1/memory")
    assert listed.status_code == 200
    assert listed.json()["count"] == 1
    assert listed.json()["data"][0]["text"] == "Likes mangoes"

    bad = test_client.post("/v1/memory", json={"category": "invalid_cat", "text": "nope"})
    assert bad.status_code == 400

    deleted = test_client.delete(f"/v1/memory/{mem_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

    missing = test_client.delete(f"/v1/memory/{mem_id}")
    assert missing.status_code == 404


def test_conversation_crud_and_validation(test_client: TestClient) -> None:
    created = test_client.post("/v1/conversations", json={"model": "gpt-6-luna", "title": "Initial"})
    assert created.status_code == 201
    cid = created.json()["id"]

    listed = test_client.get("/v1/conversations")
    assert listed.status_code == 200
    assert listed.json()["count"] == 1

    fetched = test_client.get(f"/v1/conversations/{cid}")
    assert fetched.status_code == 200
    assert fetched.json()["model"] == "gpt-6-luna"

    updated = test_client.patch(
        f"/v1/conversations/{cid}",
        json={"model": "claude-haiku-5-5", "title": "Switched"},
    )
    assert updated.status_code == 200
    assert updated.json()["model"] == "claude-haiku-5-5"
    assert updated.json()["title"] == "Switched"

    bad_model = test_client.post("/v1/conversations", json={"model": "no-such-model"})
    assert bad_model.status_code == 400

    missing = test_client.get("/v1/conversations/does-not-exist")
    assert missing.status_code == 404

    deleted = test_client.delete(f"/v1/conversations/{cid}")
    assert deleted.status_code == 200


def test_upstream_metadata_proxies(test_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(duckapp.client, "get_country", lambda: {"country": "IN"})
    monkeypatch.setattr(duckapp.client, "get_capabilities", lambda: {"accessLevel": "public"})
    monkeypatch.setattr(duckapp.client, "get_status", lambda accept_vqd=True: ({"status": "0"}, "challenge-tok"))

    assert test_client.get("/v1/country").json() == {"country": "IN"}
    assert test_client.get("/v1/capabilities").json() == {"accessLevel": "public"}
    status_body = test_client.get("/v1/status").json()
    assert status_body["vqd_challenge_received"] is True
    assert status_body["vqd_challenge_length"] == len("challenge-tok")


def test_chat_completions_success_and_challenge(
    test_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_chat(conv, prompt, **_kwargs):
        conv.title = "Greeting"
        conv.messages.append({"role": "user", "content": [{"type": "text", "text": prompt}]})
        conv.messages.append({"role": "assistant", "content": "Hello back!"})
        return SimpleNamespace(
            model=conv.model,
            text="Hello back!",
            title="Greeting",
            memory_categories_read=[],
            next_vqd_challenge=None,
        )

    monkeypatch.setattr(duckapp.client, "chat", fake_chat)
    ok = test_client.post(
        "/v1/chat/completions",
        json={"model": "gpt-6-luna", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert ok.status_code == 200
    assert ok.json()["choices"][0]["message"]["content"] == "Hello back!"

    def raise_challenge(*_args, **_kwargs):
        raise DuckAIChallengeError("ERR_CHALLENGE", payload={"overrideCode": "test"})

    monkeypatch.setattr(duckapp.client, "chat", raise_challenge)
    blocked = test_client.post(
        "/v1/chat/completions",
        json={"model": "gpt-6-luna", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert blocked.status_code == 418
    assert blocked.json()["detail"]["error"] == "ERR_CHALLENGE"
    assert blocked.json()["error"]["code"] == "ERR_CHALLENGE"
    assert blocked.json()["error"]["type"] == "challenge_error"
    assert "X-Request-ID" in blocked.headers


def test_request_id_and_optional_api_key_auth(
    test_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    echo = test_client.get("/health", headers={"X-Request-ID": "req_custom_123"})
    assert echo.status_code == 200
    assert echo.headers["X-Request-ID"] == "req_custom_123"

    monkeypatch.setenv("DUCKAPI_API_KEY", "secret-test-key")
    # /health stays public
    health = test_client.get("/health")
    assert health.status_code == 200
    assert health.json()["api_key_required"] is True

    # /v1/* requires matching Bearer or x-api-key
    denied = test_client.get("/v1/models")
    assert denied.status_code == 401
    assert denied.json()["error"]["type"] == "authentication_error"

    ok_bearer = test_client.get("/v1/models", headers={"Authorization": "Bearer secret-test-key"})
    assert ok_bearer.status_code == 200

    ok_xkey = test_client.get("/v1/models", headers={"x-api-key": "secret-test-key"})
    assert ok_xkey.status_code == 200


def test_openai_streaming_and_anthropic_messages(
    test_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_chat(conv, prompt, **_kwargs):
        return SimpleNamespace(
            model=conv.model,
            text=f"Echo: {prompt}",
            title="Stream",
            memory_categories_read=[],
            next_vqd_challenge=None,
        )

    monkeypatch.setattr(duckapp.client, "chat", fake_chat)

    # OpenAI SSE streaming
    oai_stream = test_client.post(
        "/v1/chat/completions",
        json={"model": "gpt-6-luna", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert oai_stream.status_code == 200
    assert "text/event-stream" in oai_stream.headers["content-type"]
    assert "Echo: hi" in oai_stream.text
    assert "data: [DONE]" in oai_stream.text

    # Anthropic JSON
    anth = test_client.post(
        "/v1/messages",
        json={
            "model": "claude-haiku-5-5",
            "system": "Be brief.",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "ping"}]}],
        },
    )
    assert anth.status_code == 200
    body = anth.json()
    assert body["type"] == "message"
    assert body["role"] == "assistant"
    assert body["content"][0]["text"] == "Echo: ping"

    # Anthropic SSE streaming
    anth_stream = test_client.post(
        "/v1/messages",
        json={
            "model": "claude-haiku-5-5",
            "messages": [{"role": "user", "content": "pong"}],
            "stream": True,
        },
    )
    assert anth_stream.status_code == 200
    assert "event: message_start" in anth_stream.text
    assert "event: content_block_delta" in anth_stream.text
    assert "Echo: pong" in anth_stream.text
    assert "event: message_stop" in anth_stream.text


def test_memory_fts_search_and_conversation_fork_export(test_client: TestClient) -> None:
    # Memory FTS5 search
    m1 = test_client.post("/v1/memory", json={"category": "food", "text": "Loves Alphonso mangoes"})
    m2 = test_client.post("/v1/memory", json={"category": "food", "text": "Drinks filter coffee"})
    assert m1.status_code == 201 and m2.status_code == 201

    hits = test_client.get("/v1/memory/search?q=mangoes")
    assert hits.status_code == 200
    assert hits.json()["count"] == 1
    assert "mangoes" in hits.json()["data"][0]["text"]

    # Special FTS5 syntax gracefully falls back to LIKE
    fallback = test_client.get("/v1/memory/search?q=filter")
    assert fallback.status_code == 200
    assert fallback.json()["count"] == 1

    # Conversation system prompt, search, fork, and export
    created = test_client.post(
        "/v1/conversations",
        json={
            "model": "gpt-6-luna",
            "title": "Coffee Notes",
            "system_prompt": "Always answer concisely.",
        },
    )
    assert created.status_code == 201
    cid = created.json()["id"]
    assert created.json()["system_prompt"] == "Always answer concisely."

    found = test_client.get("/v1/conversations/search?q=Coffee")
    assert found.status_code == 200
    assert found.json()["count"] == 1

    forked = test_client.post(
        f"/v1/conversations/{cid}/fork",
        json={"model": "claude-haiku-5-5"},
    )
    assert forked.status_code == 201
    assert forked.json()["forked_from"] == cid
    assert forked.json()["model"] == "claude-haiku-5-5"
    assert forked.json()["title"] == "Coffee Notes (fork)"

    exp_json = test_client.get(f"/v1/conversations/{cid}/export?format=json")
    assert exp_json.status_code == 200
    assert exp_json.json()["id"] == cid

    exp_md = test_client.get(f"/v1/conversations/{cid}/export?format=markdown")
    assert exp_md.status_code == 200
    assert "# Coffee Notes" in exp_md.text
    assert "Always answer concisely." in exp_md.text


def test_dashboard_and_request_logs(test_client: TestClient) -> None:
    dash = test_client.get("/")
    assert dash.status_code == 200
    assert "text/html" in dash.headers["content-type"]
    assert "duckai-gateway" in dash.text

    test_client.get("/health")
    logs = test_client.get("/v1/logs")
    assert logs.status_code == 200
    assert logs.json()["count"] >= 1
    assert any(item["path"] == "/health" for item in logs.json()["data"])

    cleared = test_client.delete("/v1/logs")
    assert cleared.status_code == 200
    assert cleared.json()["cleared"] is True
