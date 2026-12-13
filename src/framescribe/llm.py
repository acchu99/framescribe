"""Summarization providers behind one protocol: Ollama (default), OpenAI-compatible, Anthropic.

Clients only build requests and parse responses. API keys are sent as headers and never
appear in error messages or logs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import httpx

from framescribe.config import LlmSettings, OllamaSettings
from framescribe.errors import LlmError

OPENAI_DEFAULT_BASE = "https://api.openai.com/v1"
ANTHROPIC_DEFAULT_BASE = "https://api.anthropic.com"
_BODY_TAIL = 300


class LlmClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


def _post_json(
    client: httpx.Client, url: str, headers: dict[str, str], payload: dict[str, Any]
) -> dict[str, Any]:
    try:
        response = client.post(url, json=payload, headers=headers)
    except httpx.HTTPError as exc:
        raise LlmError(f"request to {url} failed: {type(exc).__name__}") from exc
    if response.status_code >= 400:
        raise LlmError(f"{url} returned HTTP {response.status_code}: {response.text[:_BODY_TAIL]}")
    try:
        return response.json()
    except ValueError as exc:
        raise LlmError(f"{url} returned a non-JSON response") from exc


def _complete_nonempty(request: Callable[[], str], where: str, hint: str) -> str:
    """Run ``request``; retry once when the reply is empty or whitespace-only.

    Transport and HTTP errors are not retried here; they raise ``LlmError`` immediately.
    """
    for _attempt in range(2):
        text = request().strip()
        if text:
            return text
    raise LlmError(f"{where} returned an empty reply twice; {hint}")


_EMPTY_HINT = "raise llm.max_tokens"


class OllamaClient:
    def __init__(
        self, llm: LlmSettings, ollama: OllamaSettings, client: httpx.Client | None = None
    ) -> None:
        self._llm = llm
        self._ollama = ollama
        self._url = f"{ollama.host.rstrip('/')}/api/chat"
        self._client = client or httpx.Client(timeout=ollama.timeout_s)

    def complete(self, system: str, user: str) -> str:
        return _complete_nonempty(
            lambda: self._request(system, user),
            "Ollama",
            "raise llm.max_tokens or set ollama.think = false",
        )

    def _request(self, system: str, user: str) -> str:
        options: dict[str, Any] = {
            "temperature": self._llm.temperature,
            "num_predict": self._llm.max_tokens,
        }
        if self._ollama.num_ctx:
            options["num_ctx"] = self._ollama.num_ctx
        payload: dict[str, Any] = {
            "model": self._llm.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "keep_alive": self._ollama.keep_alive,
            "options": options,
        }
        if self._ollama.think is not None:
            payload["think"] = self._ollama.think
        data = _post_json(self._client, self._url, {}, payload)
        try:
            return str(data["message"]["content"] or "")
        except (KeyError, TypeError) as exc:
            raise LlmError("unexpected Ollama response shape") from exc


class OpenAIClient:
    """Any server speaking ``/chat/completions`` (hosted or local)."""

    def __init__(self, llm: LlmSettings, client: httpx.Client | None = None) -> None:
        self._llm = llm
        base = (llm.base_url or OPENAI_DEFAULT_BASE).rstrip("/")
        self._url = f"{base}/chat/completions"
        self._key = llm.api_key.get_secret_value() if llm.api_key else None
        self._client = client or httpx.Client(timeout=llm.timeout_s)

    def complete(self, system: str, user: str) -> str:
        return _complete_nonempty(
            lambda: self._request(system, user), "the chat-completions server", _EMPTY_HINT
        )

    def _request(self, system: str, user: str) -> str:
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        payload = {
            "model": self._llm.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self._llm.temperature,
            "max_tokens": self._llm.max_tokens,
        }
        data = _post_json(self._client, self._url, headers, payload)
        try:
            return str(data["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmError("unexpected chat-completions response shape") from exc


class AnthropicClient:
    def __init__(self, llm: LlmSettings, client: httpx.Client | None = None) -> None:
        self._llm = llm
        base = (llm.base_url or ANTHROPIC_DEFAULT_BASE).rstrip("/")
        self._url = f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"
        self._key = llm.api_key.get_secret_value() if llm.api_key else ""
        self._client = client or httpx.Client(timeout=llm.timeout_s)

    def complete(self, system: str, user: str) -> str:
        return _complete_nonempty(
            lambda: self._request(system, user), "the Messages API", _EMPTY_HINT
        )

    def _request(self, system: str, user: str) -> str:
        headers = {"x-api-key": self._key, "anthropic-version": self._llm.anthropic_version}
        payload = {
            "model": self._llm.model,
            "max_tokens": self._llm.max_tokens,
            "temperature": self._llm.temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        data = _post_json(self._client, self._url, headers, payload)
        try:
            blocks = data["content"]
            return "".join(b["text"] for b in blocks if b.get("type") == "text")
        except (KeyError, TypeError) as exc:
            raise LlmError("unexpected Messages API response shape") from exc


def make_llm_client(
    llm: LlmSettings, ollama: OllamaSettings, client: httpx.Client | None = None
) -> LlmClient:
    if llm.provider == "ollama":
        return OllamaClient(llm, ollama, client)
    if llm.provider == "anthropic":
        if llm.api_key is None:
            raise LlmError("the anthropic provider needs an API key (FRAMESCRIBE_API_KEY)")
        return AnthropicClient(llm, client)
    if llm.provider == "openai":
        if llm.api_key is None and llm.base_url is None:
            raise LlmError("the openai provider needs an API key (FRAMESCRIBE_API_KEY)")
        return OpenAIClient(llm, client)
    raise LlmError(f"unknown provider: {llm.provider}")
