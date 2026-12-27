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
