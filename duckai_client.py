"""Reverse-engineered Duck.ai (DuckDuckGo AI Chat) API client.

Covers the endpoints discovered from live browser traffic and the Duck.ai web bundle:
- GET  /country.json
- GET  /duckchat/v1/auth/token
- POST /duckchat/v1/auth/logout
- GET  /duckchat/v1/capabilities
- GET  /duckchat/v1/status
- POST /duckchat/v1/chat                  (SSE streaming + multi-turn history + memory metadata)
- POST /duckchat/v1/memory/check          (disabled on public/free tier -> 404 ERR_MEMORY_DISABLED)
- POST /duckchat/v1/memory/replace-check  (disabled on public/free tier -> 404 ERR_MEMORY_DISABLED)
- POST /duckchat/v1/summarize
- POST /duckchat/v1/summarize/compact
- POST /duckchat/v1/usage
- DELETE /duckchat/v1/usage
- POST /duckchat/v1/share

Note on anti-bot challenge:
POST /duckchat/v1/chat enforces DuckDuckGo's Fraud & Abuse JS challenge via the
``x-vqd-hash-1`` request header (returning HTTP 418 ``ERR_CHALLENGE`` without a valid
browser-computed token). This client does NOT execute, solve, or bypass that challenge;
supply a valid ``DUCKAI_VQD_HASH_1`` header value via ``.env`` or the ``vqd_hash`` argument.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import requests


BASE_URL = "https://duck.ai"
API_BASE = f"{BASE_URL}/duckchat/v1"

# Default User-Agent used when neither .env nor os.environ sets DUCKAI_USER_AGENT.
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/159.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a Duck.ai chat model extracted from the web bundle."""

    id: str
    name: str
    variant: str
    short_name: str
    provider: str
    model_type: str  # "reasoning" | "general"
    supported_reasoning_effort: tuple[str, ...]
    available_to: tuple[str, ...]
    input_char_limit: int = 16_000
    supports_images: bool = False
    supports_files: bool = False
    supports_read_memory: bool = False
    is_open_source: bool = False
    is_encrypted: bool = False
    setting_id: str = ""
    cost_rank: int = 0


MODELS: dict[str, ModelSpec] = {
    "gpt-6-luna": ModelSpec(
        id="gpt-6-luna",
        name="GPT-6",
        variant="Luna",
        short_name="6 Luna",
        provider="OpenAI",
        model_type="reasoning",
        supported_reasoning_effort=("none", "low"),
        available_to=("free", "plus", "pro", "internal"),
        supports_images=True,
        supports_files=True,
        supports_read_memory=True,
        setting_id="291",
        cost_rank=1,
    ),
    "gpt-5.4-mini": ModelSpec(
        id="gpt-5.4-mini",
        name="GPT-5.4",
        variant="mini",
        short_name="5.4 mini",
        provider="OpenAI",
        model_type="reasoning",
        supported_reasoning_effort=("none", "low", "medium"),
        available_to=("free", "plus", "pro", "internal"),
        supports_images=True,
        supports_files=True,
        supports_read_memory=False,
        setting_id="262",
        cost_rank=6,
    ),
    "claude-haiku-5-5": ModelSpec(
        id="claude-haiku-5-5",
        name="Claude",
        variant="Haiku 5.5",
        short_name="Haiku 5.5",
        provider="Anthropic",
        model_type="reasoning",
        supported_reasoning_effort=("none", "low"),
        available_to=("free", "plus", "pro", "internal"),
        supports_images=True,
        supports_files=True,
        supports_read_memory=True,
        setting_id="295",
        cost_rank=2,
    ),
    "mistral-small-2603": ModelSpec(
        id="mistral-small-2603",
        name="Mistral",
        variant="Small 4",
        short_name="Mistral",
        provider="Mistral AI",
        model_type="general",
        supported_reasoning_effort=(),
        available_to=("free", "plus", "pro", "internal"),
        is_open_source=True,
        setting_id="6",
        cost_rank=3,
    ),
    "tinfoil/gpt-oss-120b": ModelSpec(
        id="tinfoil/gpt-oss-120b",
        name="gpt-oss",
        variant="120B",
        short_name="gpt-oss",
        provider="OpenAI",
        model_type="reasoning",
        supported_reasoning_effort=("low",),
        available_to=("free", "plus", "pro", "internal"),
        is_open_source=True,
        is_encrypted=True,
        setting_id="251",
        cost_rank=4,
    ),
    "tinfoil/gemma4-31b": ModelSpec(
        id="tinfoil/gemma4-31b",
        name="Gemma 4",
        variant="31B",
        short_name="Gemma",
        provider="Google",
        model_type="reasoning",
        supported_reasoning_effort=("none", "low"),
        available_to=("free", "plus", "pro", "internal"),
        supports_images=True,
        supports_files=False,
        supports_read_memory=True,
        is_open_source=True,
        is_encrypted=True,
        setting_id="270",
        cost_rank=5,
    ),
    "gpt-6.1-terra": ModelSpec(
        id="gpt-6.1-terra",
        name="GPT-6.1",
        variant="Terra",
        short_name="6.1 Terra",
        provider="OpenAI",
        model_type="reasoning",
        supported_reasoning_effort=("none", "low", "medium"),
        available_to=("plus", "pro", "internal"),
        supports_images=True,
        supports_files=True,
        supports_read_memory=True,
        setting_id="296",
        cost_rank=7,
    ),
    "gpt-6.2-sol": ModelSpec(
        id="gpt-6.2-sol",
        name="GPT-6.2",
        variant="Sol",
        short_name="6.2-Sol",
        provider="OpenAI",
        model_type="reasoning",
        supported_reasoning_effort=("none", "low", "medium"),
        available_to=("pro", "internal"),
        supports_images=True,
        supports_files=True,
        supports_read_memory=True,
        setting_id="297",
        cost_rank=8,
    ),
    "claude-sonnet-5-5": ModelSpec(
        id="claude-sonnet-5-5",
        name="Claude",
        variant="Sonnet 5.5",
        short_name="Sonnet 5.5",
        provider="Anthropic",
        model_type="reasoning",
        supported_reasoning_effort=("none", "low"),
        available_to=("plus", "pro", "internal"),
        supports_images=True,
        supports_files=True,
        supports_read_memory=True,
        setting_id="293",
        cost_rank=9,
    ),
    "claude-opus-5-5": ModelSpec(
        id="claude-opus-5-5",
        name="Claude",
        variant="Opus 5.5",
        short_name="Opus 5.5",
        provider="Anthropic",
        model_type="reasoning",
        supported_reasoning_effort=("none", "low", "medium"),
        available_to=("pro", "internal"),
        supports_images=True,
        supports_files=True,
        supports_read_memory=True,
        setting_id="294",
        cost_rank=10,
    ),
}

# Persistent memory category schema discovered in bundle module 1864.
MEMORY_MAX_TOTAL = 100
MEMORY_MAX_TEXT_CHARS = 200
MEMORY_CATEGORIES: dict[str, dict[str, Any]] = {
    "name": {"values": "one", "cap": 1, "injection": "when-touched"},
    "answer_style": {"values": "many", "cap": 10, "injection": "always"},
    "location": {"values": "one", "cap": 1, "injection": "when-touched"},
    "age_birthday": {"values": "many", "cap": 3, "injection": "when-touched"},
    "pets": {"values": "many", "cap": 10, "injection": "when-touched"},
    "food": {"values": "many", "cap": 15, "injection": "when-touched"},
    "sport_fitness": {"values": "many", "cap": 10, "injection": "when-touched"},
    "interests": {"values": "many", "cap": 20, "injection": "when-touched"},
    "travel": {"values": "many", "cap": 10, "injection": "when-touched"},
    "transport": {"values": "many", "cap": 5, "injection": "when-touched"},
    "tech": {"values": "many", "cap": 20, "injection": "when-touched"},
    "work": {"values": "many", "cap": 10, "injection": "when-touched"},
    "learning": {"values": "many", "cap": 10, "injection": "when-touched"},
    "money": {"values": "many", "cap": 10, "injection": "when-touched"},
    "shopping": {"values": "many", "cap": 10, "injection": "when-touched"},
    "home": {"values": "many", "cap": 10, "injection": "when-touched"},
    "routines": {"values": "many", "cap": 10, "injection": "when-touched"},
}


def _load_dotenv(path: Path | None = None) -> dict[str, str]:
    """Parse a .env file in the script's directory without external dependencies."""
    env: dict[str, str] = {}
    env_path = path or (Path(__file__).resolve().parent / ".env")
    if not env_path.is_file():
        return env
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        env[key] = value
    return env


def _get_setting(env: dict[str, str], key: str, default: str = "") -> str:
    """Return value from .env if present (even if empty), otherwise os.environ."""
    if key in env:
        return env[key]
    return os.environ.get(key, default)


def _encode_fe_signals(events: list[dict[str, Any]] | None = None) -> str:
    """Encode the x-fe-signals timing payload as base64 JSON."""
    payload = {
        "start": int(time.time() * 1000),
        "events": events or [],
        "end": 0,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


class DuckAIChallengeError(RuntimeError):
    """Raised when Duck.ai returns HTTP 418 ERR_CHALLENGE."""

    def __init__(self, message: str, payload: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.payload = payload or {}


@dataclass
class MemoryItem:
    """A single Duck.ai persistent memory entry."""

    category: str
    text: str

    def to_api(self) -> dict[str, str]:
        if self.category not in MEMORY_CATEGORIES:
            raise ValueError(
                f"Unknown memory category {self.category!r}. "
                f"Valid categories: {', '.join(sorted(MEMORY_CATEGORIES))}"
            )
        if len(self.text) > MEMORY_MAX_TEXT_CHARS:
            raise ValueError(
                f"Memory text exceeds {MEMORY_MAX_TEXT_CHARS} chars ({len(self.text)})"
            )
        return {"category": self.category, "text": self.text}


@dataclass
class ChatTurnResult:
    """Parsed output of a single POST /duckchat/v1/chat SSE stream."""

    text: str
    model: str
    title: str | None = None
    reasoning_parts: list[dict[str, Any]] = field(default_factory=list)
    memory_categories_read: list[str] = field(default_factory=list)
    next_vqd_challenge: str | None = None
    raw_events: list[dict[str, Any]] = field(default_factory=list)


class DuckAIConversation:
    """Tracks multi-turn chat history in the exact resubmitted format Duck.ai expects.

    Free Duck.ai chats are stateless on the server: every follow-up turn must resubmit
    the entire ``messages`` list, including any assistant ``reasoning`` parts (with
    ``encryptedText``) returned by reasoning models like ``gpt-6-luna``.
    """

    def __init__(
        self,
        model: str = "gpt-6-luna",
        reasoning_effort: str = "none",
        memories: list[MemoryItem] | None = None,
    ) -> None:
        if model not in MODELS:
            raise ValueError(f"Unknown model {model!r}. Valid models: {', '.join(MODELS)}")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.messages: list[dict[str, Any]] = []
        self.memories: list[MemoryItem] = list(memories or [])
        self.title: str | None = None

    def set_model(self, model: str, reasoning_effort: str | None = None) -> None:
        """Switch model (and optionally reasoning effort) for subsequent turns."""
        spec = MODELS.get(model)
        if spec is None:
            raise ValueError(f"Unknown model {model!r}. Valid models: {', '.join(MODELS)}")
        self.model = model
        if reasoning_effort is not None:
            if spec.supported_reasoning_effort and reasoning_effort not in spec.supported_reasoning_effort:
                raise ValueError(
                    f"Model {model!r} supports reasoning efforts "
                    f"{spec.supported_reasoning_effort}, got {reasoning_effort!r}"
                )
            self.reasoning_effort = reasoning_effort
        elif spec.supported_reasoning_effort:
            self.reasoning_effort = spec.supported_reasoning_effort[0]
        else:
            self.reasoning_effort = "none"

    def add_user_message(self, text: str) -> None:
        """Append a user text message in Duck.ai's multipart content schema."""
        self.messages.append(
            {
                "role": "user",
                "content": [{"type": "text", "text": text}],
            }
        )

    def add_assistant_result(self, result: ChatTurnResult) -> None:
        """Append an assistant turn preserving reasoning parts for stateless memory."""
        if result.reasoning_parts:
            parts: list[dict[str, Any]] = []
            for rp in result.reasoning_parts:
                part = {
                    "type": "reasoning",
                    "id": rp.get("id", ""),
                    "state": rp.get("state", "done"),
                    "summaryText": rp.get("summaryText", []),
                }
                if "encryptedText" in rp:
                    part["encryptedText"] = rp["encryptedText"]
                if "sourceUpstreamId" in rp:
                    part["sourceUpstreamId"] = rp["sourceUpstreamId"]
                if "sourceModelId" in rp:
                    part["sourceModelId"] = rp["sourceModelId"]
                parts.append(part)
            parts.append({"type": "text", "text": result.text})
            self.messages.append({"role": "assistant", "content": "", "parts": parts})
        else:
            self.messages.append({"role": "assistant", "content": result.text})

        if result.title and not self.title:
            self.title = result.title

    def add_memory(self, category: str, text: str) -> None:
        """Add a persistent memory item (sent via metadata.memories when enabled)."""
        item = MemoryItem(category=category, text=text)
        item.to_api()  # validate category and length
        if len(self.memories) >= MEMORY_MAX_TOTAL:
            raise ValueError(f"Maximum of {MEMORY_MAX_TOTAL} memories reached")
        self.memories.append(item)

    def build_metadata(
        self,
        has_unloaded_memories: bool = False,
        memory_detection_version: int | None = None,
    ) -> dict[str, Any]:
        """Build the optional ``metadata`` object for POST /duckchat/v1/chat."""
        meta: dict[str, Any] = {}
        if self.memories:
            meta["memories"] = [m.to_api() for m in self.memories]
        if has_unloaded_memories:
            meta["hasUnloadedMemories"] = True
        if memory_detection_version is not None:
            meta["memoryDetectionVersion"] = memory_detection_version
        return meta


class DuckAIClient:
    """HTTP client for Duck.ai API endpoints using requests.Session."""

    def __init__(self, env_path: Path | None = None, timeout: float = 30.0) -> None:
        env = _load_dotenv(env_path)
        self.timeout = timeout
        self.user_agent = _get_setting(env, "DUCKAI_USER_AGENT", DEFAULT_USER_AGENT)
        self.vqd_hash = _get_setting(env, "DUCKAI_VQD_HASH_1")
        self.auth_token = _get_setting(env, "DUCKAI_AUTH_TOKEN")
        self.bonus_id = _get_setting(env, "DUCKAI_BONUS_ID")
        self.fe_version = _get_setting(env, "DUCKAI_FE_VERSION")

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": self.user_agent,
                "Referer": f"{BASE_URL}/",
                "Origin": BASE_URL,
                "Accept-Language": "en-US,en;q=0.9",
            }
        )

        # Restore optional experiment cookies captured in .env
        tour_cookie = _get_setting(env, "DUCKAI_EXPERIMENT_TOUR_COOKIE")
        if tour_cookie:
            self.session.cookies.set(
                "duckai_experiment_duckai-product-tour-v3",
                tour_cookie,
                domain="duck.ai",
            )
        suggestions_cookie = _get_setting(env, "DUCKAI_EXPERIMENT_SUGGESTIONS_COOKIE")
        if suggestions_cookie:
            self.session.cookies.set(
                "duckai_experiment_duckai-prompt-suggestions",
                suggestions_cookie,
                domain="duck.ai",
            )

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        if self.bonus_id:
            headers["x-duckai-bonus-id"] = self.bonus_id
        return headers

    @staticmethod
    def list_models(tier: str = "free") -> list[ModelSpec]:
        """Return models available to the given tier ('free', 'plus', 'pro', 'internal')."""
        return sorted(
            (m for m in MODELS.values() if tier in m.available_to),
            key=lambda m: m.cost_rank,
        )

    def fetch_fe_version(self, force_refresh: bool = False) -> str:
        """Fetch ``data-version-tag`` and ``data-version-sha`` from https://duck.ai/."""
        if self.fe_version and not force_refresh:
            return self.fe_version
        resp = self.session.get(f"{BASE_URL}/", timeout=self.timeout)
        resp.raise_for_status()
        tag_m = re.search(r'data-version-tag="([^"]+)"', resp.text)
        sha_m = re.search(r'data-version-sha="([^"]+)"', resp.text)
        if not tag_m or not sha_m:
            raise RuntimeError("Could not parse data-version-tag/sha from duck.ai HTML")
        self.fe_version = f"{tag_m.group(1)}-{sha_m.group(1)}"
        return self.fe_version

    def get_country(self) -> dict[str, Any]:
        """GET /country.json -> returns detected country code."""
        resp = self.session.get(f"{BASE_URL}/country.json", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_auth_token(self) -> dict[str, Any]:
        """GET /duckchat/v1/auth/token -> ``{}`` when unauthenticated (free tier)."""
        headers = {
            "x-ddg-journey-id": uuid.uuid4().hex,
            **self._auth_headers(),
        }
        resp = self.session.get(f"{API_BASE}/auth/token", headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def logout(self) -> requests.Response:
        """POST /duckchat/v1/auth/logout."""
        resp = self.session.post(
            f"{API_BASE}/auth/logout",
            headers=self._auth_headers(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp

    def get_capabilities(self) -> dict[str, Any]:
        """GET /duckchat/v1/capabilities -> access level, flags, memory capability flags."""
        headers = {"Cache-Control": "no-cache", "Pragma": "no-cache", **self._auth_headers()}
        resp = self.session.get(
            f"{API_BASE}/capabilities",
            headers=headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def get_status(self, accept_vqd: bool = True) -> tuple[dict[str, Any], str | None]:
        """GET /duckchat/v1/status.

        Returns ``(json_body, raw_vqd_challenge_header)``. Note that the returned
        ``x-vqd-hash-1`` response header is a base64-encoded JS anti-abuse challenge;
        this client does NOT execute or solve it.
        """
        headers: dict[str, str] = {
            "Cache-Control": "no-store",
            "x-ddg-journey-id": uuid.uuid4().hex,
            **self._auth_headers(),
        }
        if accept_vqd:
            headers["x-vqd-accept"] = "1"
        resp = self.session.get(f"{API_BASE}/status", headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json(), resp.headers.get("x-vqd-hash-1")

    def memory_check(self, category: str, text: str) -> dict[str, Any]:
        """POST /duckchat/v1/memory/check.

        Validates/normalizes a single memory entry. On the public/free tier Duck.ai
        currently returns HTTP 404 ``{"type": "ERR_MEMORY_DISABLED"}``.
        """
        item = MemoryItem(category=category, text=text).to_api()
        resp = self.session.post(
            f"{API_BASE}/memory/check",
            headers={"Content-Type": "application/json", "Accept": "application/json", **self._auth_headers()},
            json=item,
            timeout=self.timeout,
        )
        if not resp.ok:
            raise requests.HTTPError(
                f"memory/check failed ({resp.status_code}): {resp.text}",
                response=resp,
            )
        return resp.json()

    def memory_replace_check(
        self,
        category: str,
        saved_texts: list[str],
        new_texts: list[str],
    ) -> dict[str, Any]:
        """POST /duckchat/v1/memory/replace-check.

        Checks whether candidate memories replace or duplicate existing entries.
        On the public/free tier Duck.ai currently returns HTTP 404 ``ERR_MEMORY_DISABLED``.
        """
        if category not in MEMORY_CATEGORIES:
            raise ValueError(f"Unknown memory category {category!r}")
        payload = {
            "category": category,
            "saved": [{"n": i + 1, "text": t} for i, t in enumerate(saved_texts)],
            "new": [{"m": i + 1, "text": t} for i, t in enumerate(new_texts)],
        }
        resp = self.session.post(
            f"{API_BASE}/memory/replace-check",
            headers={"Content-Type": "application/json", "Accept": "application/json", **self._auth_headers()},
            json=payload,
            timeout=self.timeout,
        )
        if not resp.ok:
            raise requests.HTTPError(
                f"memory/replace-check failed ({resp.status_code}): {resp.text}",
                response=resp,
            )
        return resp.json()

    def _chat_headers(self, vqd_hash: str | None = None) -> dict[str, str]:
        fe_version = self.fetch_fe_version()
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "x-fe-version": fe_version,
            "x-fe-signals": _encode_fe_signals(),
            "x-duckai-response-id": str(uuid.uuid4()),
            "x-ddg-journey-id": uuid.uuid4().hex,
            "x-duckai-continuation": "resubmit-context",
            "x-duckai-tool-approval": "web-search",
            "x-duckai-consent-purposes": "user-location,image-generation,web-search,url-fetch",
            **self._auth_headers(),
        }
        token = vqd_hash if vqd_hash is not None else self.vqd_hash
        if token:
            headers["x-vqd-hash-1"] = token
        return headers

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        model: str = "gpt-6-luna",
        reasoning_effort: str = "none",
        can_use_tools: bool = True,
        can_use_web_search: bool | None = None,
        can_use_approx_location: bool | None = None,
        can_delegate_image_generation: bool | None = None,
        reply_suggestions_version: int = 1,
        can_show_greeting: bool = True,
        metadata: dict[str, Any] | None = None,
        vqd_hash: str | None = None,
    ) -> tuple[Iterator[dict[str, Any] | str], dict[str, str]]:
        """POST /duckchat/v1/chat and yield SSE events.

        Raises ``DuckAIChallengeError`` if the server replies with HTTP 418 ``ERR_CHALLENGE``.
        Returns ``(event_iterator, response_headers)``.
        """
        if model not in MODELS:
            raise ValueError(f"Unknown model {model!r}. Valid models: {', '.join(MODELS)}")
        body: dict[str, Any] = {
            "model": model,
            "metadata": metadata if metadata is not None else {},
            "messages": messages,
            "canUseTools": can_use_tools,
            "reasoningEffort": reasoning_effort,
            "canUseApproxLocation": can_use_approx_location,
            "canDelegateImageGeneration": can_delegate_image_generation,
            "replySuggestionsVersion": reply_suggestions_version,
            "canShowGreeting": can_show_greeting,
        }
        if can_use_web_search is not None:
            body["canUseWebSearch"] = can_use_web_search

        resp = self.session.post(
            f"{API_BASE}/chat",
            headers=self._chat_headers(vqd_hash=vqd_hash),
            json=body,
            stream=True,
            timeout=self.timeout,
        )
        if resp.status_code == 418:
            try:
                err_payload = resp.json()
            except ValueError:
                err_payload = {"raw": resp.text}
            resp.close()
            raise DuckAIChallengeError(
                "Duck.ai returned HTTP 418 ERR_CHALLENGE: POST /duckchat/v1/chat requires a "
                "fresh browser-computed x-vqd-hash-1 header (set DUCKAI_VQD_HASH_1 in .env or "
                "pass vqd_hash=...). This client does not solve or bypass the anti-bot challenge.",
                payload=err_payload,
            )
        if not resp.ok:
            text = resp.text
            resp.close()
            raise requests.HTTPError(f"chat failed ({resp.status_code}): {text}", response=resp)

        resp_headers = dict(resp.headers)

        def _iter_events() -> Iterator[dict[str, Any] | str]:
            try:
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    data = raw_line[5:].strip()
                    if data == "[DONE]":
                        break
                    if data.startswith("[CHAT_TITLE:") and data.endswith("]"):
                        yield {"type": "chat_title", "title": data[12:-1]}
                        continue
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError:
                        yield data
            finally:
                resp.close()

        return _iter_events(), resp_headers

    def chat(
        self,
        conversation: DuckAIConversation,
        prompt: str,
        *,
        can_use_tools: bool = True,
        can_use_web_search: bool | None = None,
        has_unloaded_memories: bool = False,
        memory_detection_version: int | None = None,
        vqd_hash: str | None = None,
    ) -> ChatTurnResult:
        """Send a prompt using a ``DuckAIConversation`` and append the reply for memory."""
        conversation.add_user_message(prompt)
        metadata = conversation.build_metadata(
            has_unloaded_memories=has_unloaded_memories,
            memory_detection_version=memory_detection_version,
        )
        events, headers = self.stream_chat(
            messages=conversation.messages,
            model=conversation.model,
            reasoning_effort=conversation.reasoning_effort,
            can_use_tools=can_use_tools,
            can_use_web_search=can_use_web_search,
            metadata=metadata,
            vqd_hash=vqd_hash,
        )

        chunks: list[str] = []
        title: str | None = None
        reasoning_parts: list[dict[str, Any]] = []
        raw_events: list[dict[str, Any]] = []
        memory_categories = [
            c for c in headers.get("X-DuckAI-Memory-Categories", "").split(",") if c
        ]

        for event in events:
            if not isinstance(event, dict):
                continue
            raw_events.append(event)
            if event.get("type") == "chat_title":
                title = event.get("title")
                continue
            if event.get("role") == "reasoning" and event.get("state") == "done":
                reasoning_parts.append(event)
                continue
            if event.get("role") == "assistant" and isinstance(event.get("message"), str):
                chunks.append(event["message"])

        result = ChatTurnResult(
            text="".join(chunks),
            model=conversation.model,
            title=title,
            reasoning_parts=reasoning_parts,
            memory_categories_read=memory_categories,
            next_vqd_challenge=headers.get("x-vqd-hash-1"),
            raw_events=raw_events,
        )
        conversation.add_assistant_result(result)
        return result

    def summarize(self, payload: dict[str, Any], compact: bool = False, vqd_hash: str | None = None) -> dict[str, Any]:
        """POST /duckchat/v1/summarize or /duckchat/v1/summarize/compact."""
        url = f"{API_BASE}/summarize/compact" if compact else f"{API_BASE}/summarize"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-fe-version": self.fetch_fe_version(),
            "x-fe-signals": _encode_fe_signals(),
            **self._auth_headers(),
        }
        token = vqd_hash if vqd_hash is not None else self.vqd_hash
        if token:
            headers["x-vqd-hash-1"] = token
        resp = self.session.post(url, headers=headers, json=payload, timeout=self.timeout)
        if not resp.ok:
            raise requests.HTTPError(f"summarize failed ({resp.status_code}): {resp.text}", response=resp)
        return resp.json()

    def get_usage(self, reset: bool = False) -> dict[str, Any]:
        """POST (or DELETE when reset=True) /duckchat/v1/usage."""
        method = "DELETE" if reset else "POST"
        resp = self.session.request(
            method,
            f"{API_BASE}/usage",
            headers={"Cache-Control": "no-store", **self._auth_headers()},
            timeout=self.timeout,
        )
        if not resp.ok:
            raise requests.HTTPError(f"usage failed ({resp.status_code}): {resp.text}", response=resp)
        return resp.json()

    def share_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST /duckchat/v1/share."""
        resp = self.session.post(
            f"{API_BASE}/share",
            headers={"Content-Type": "application/json", "Accept": "application/json", **self._auth_headers()},
            json=payload,
            timeout=self.timeout,
        )
        if not resp.ok:
            raise requests.HTTPError(f"share failed ({resp.status_code}): {resp.text}", response=resp)
        return resp.json()


def main() -> None:
    """Smoke-test reachable Duck.ai endpoints and demonstrate model/memory/chat usage."""
    client = DuckAIClient()

    print("FE version:", client.fetch_fe_version())
    print("Country:", client.get_country())
    print("Auth token:", client.get_auth_token())

    caps = client.get_capabilities()
    print(
        "Capabilities:",
        {
            "accessLevel": caps.get("accessLevel"),
            "memory": caps.get("memory"),
            "readMemory": caps.get("readMemory"),
            "readMemoryTool": caps.get("readMemoryTool"),
        },
    )

    status, vqd_challenge = client.get_status()
    print(
        "Status:",
        status,
        f"(x-vqd-hash-1 challenge received: {len(vqd_challenge or '')} chars)",
    )

    print("\nFree-tier models:")
    for spec in client.list_models("free"):
        efforts = ",".join(spec.supported_reasoning_effort) or "none"
        print(
            f"  - {spec.id:22s} | {spec.name} {spec.variant:10s} | "
            f"reasoning={efforts:16s} | readMemory={spec.supports_read_memory}"
        )

    print(f"\nMemory categories ({len(MEMORY_CATEGORIES)}): {', '.join(MEMORY_CATEGORIES)}")
    try:
        mem_resp = client.memory_check("food", "Likes mangoes")
        print("memory/check:", mem_resp)
    except requests.HTTPError as exc:
        print("memory/check:", exc)

    conv = DuckAIConversation(model="gpt-6-luna", reasoning_effort="none")
    conv.add_memory("food", "Likes mangoes")
    print("\nSample chat turn with model='gpt-6-luna' and metadata.memories:")
    try:
        reply = client.chat(conv, "Remember the secret word: mango. Reply with only OK.")
        print("Title:", reply.title)
        print("Reply:", reply.text)
    except DuckAIChallengeError as exc:
        print("Blocked as expected without browser-computed x-vqd-hash-1:", exc)
        print("Override code:", exc.payload.get("overrideCode"), "| Type:", exc.payload.get("type"))


if __name__ == "__main__":
    main()
