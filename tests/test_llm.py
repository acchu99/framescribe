from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from framescribe.config import LlmSettings, OllamaSettings
from framescribe.errors import LlmError
from framescribe.llm import AnthropicClient, OllamaClient, OpenAIClient, make_llm_client


def client_with(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ollama_request_and_response_shape() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": " hi \n"}})

    llm = LlmSettings(model="local-model", temperature=0.1, max_tokens=256)
    ollama = OllamaSettings(host="http://ollama.test:11434/", keep_alive="10m", num_ctx=4096)
    out = OllamaClient(llm, ollama, client_with(handler)).complete("SYS", "USER")
    assert out == "hi"
    req = seen[0]
    assert req.method == "POST" and str(req.url) == "http://ollama.test:11434/api/chat"
    body = json.loads(req.content)
    assert body["model"] == "local-model"
    assert body["stream"] is False
    assert body["keep_alive"] == "10m"
    assert body["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USER"},
    ]
    assert body["options"] == {"temperature": 0.1, "num_predict": 256, "num_ctx": 4096}
    assert "authorization" not in req.headers


def test_ollama_omits_num_ctx_by_default() -> None:
    bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": "ok"}})

    OllamaClient(LlmSettings(), OllamaSettings(), client_with(handler)).complete("s", "u")
    assert "num_ctx" not in bodies[0]["options"]


def test_openai_compatible_request_and_response_shape() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})

    llm = LlmSettings(
        provider="openai",
        model="chat-model-test",
        api_key=SecretStr("sk-test-key"),
        base_url="http://llm.test/v1/",
        max_tokens=512,
    )
    assert OpenAIClient(llm, client_with(handler)).complete("S", "U") == "answer"
    req = seen[0]
    assert str(req.url) == "http://llm.test/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-test-key"
    body = json.loads(req.content)
    assert body["model"] == "chat-model-test" and body["max_tokens"] == 512
    assert body["messages"][0] == {"role": "system", "content": "S"}
    assert body["messages"][1] == {"role": "user", "content": "U"}


def test_openai_default_base_url_and_keyless_local_server() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

    hosted = LlmSettings(provider="openai", model="m", api_key=SecretStr("k"))
    OpenAIClient(hosted, client_with(handler)).complete("s", "u")
    assert str(seen[0].url) == "https://api.openai.com/v1/chat/completions"

    local = LlmSettings(provider="openai", model="m", base_url="http://localhost:8000/v1")
    OpenAIClient(local, client_with(handler)).complete("s", "u")
    assert "authorization" not in seen[1].headers


def test_anthropic_request_and_response_shape() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200,
            json={
                "content": [
                    {"type": "text", "text": "part one "},
                    {"type": "tool_use", "id": "x"},
                    {"type": "text", "text": "part two"},
                ]
            },
        )

    llm = LlmSettings(
        provider="anthropic", model="model-test", api_key=SecretStr("ak-test"), max_tokens=700
    )
    out = AnthropicClient(llm, client_with(handler)).complete("SYSTEM", "USER")
    assert out == "part one part two"
    req = seen[0]
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == "ak-test"
    assert req.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in req.headers
    body = json.loads(req.content)
    assert body["system"] == "SYSTEM"  # system prompt is top-level, not a message
    assert body["messages"] == [{"role": "user", "content": "USER"}]
    assert body["max_tokens"] == 700 and body["model"] == "model-test"


@pytest.mark.parametrize(
    ("base", "expected"),
    [
        ("http://proxy.test", "http://proxy.test/v1/messages"),
        ("http://proxy.test/v1", "http://proxy.test/v1/messages"),
    ],
)
def test_anthropic_base_url_override(base: str, expected: str) -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "x"}]})

    llm = LlmSettings(provider="anthropic", model="m", api_key=SecretStr("k"), base_url=base)
    AnthropicClient(llm, client_with(handler)).complete("s", "u")
    assert str(seen[0].url) == expected


def test_http_errors_become_llm_errors_without_leaking_the_key() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="invalid api key")

    llm = LlmSettings(provider="openai", model="m", api_key=SecretStr("sk-never-print"))
    with pytest.raises(LlmError, match="HTTP 401") as info:
        OpenAIClient(llm, client_with(handler)).complete("s", "u")
    assert "sk-never-print" not in str(info.value)


def test_transport_failure_and_bad_shapes() -> None:
    def refuse(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(LlmError, match="ConnectError"):
        OllamaClient(LlmSettings(), OllamaSettings(), client_with(refuse)).complete("s", "u")

    def weird(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    with pytest.raises(LlmError, match="response shape"):
        OllamaClient(LlmSettings(), OllamaSettings(), client_with(weird)).complete("s", "u")
    with pytest.raises(LlmError, match="response shape"):
        OpenAIClient(
            LlmSettings(provider="openai", model="m", base_url="http://x"), client_with(weird)
        ).complete("s", "u")


def test_make_llm_client_dispatch_and_key_requirements() -> None:
    assert isinstance(make_llm_client(LlmSettings(), OllamaSettings()), OllamaClient)
    key = SecretStr("k")
    assert isinstance(
        make_llm_client(LlmSettings(provider="openai", model="m", api_key=key), OllamaSettings()),
        OpenAIClient,
    )
    assert isinstance(
        make_llm_client(
            LlmSettings(provider="anthropic", model="m", api_key=key), OllamaSettings()
        ),
        AnthropicClient,
    )
    with pytest.raises(LlmError, match="API key"):
        make_llm_client(LlmSettings(provider="anthropic", model="m"), OllamaSettings())
    with pytest.raises(LlmError, match="API key"):
        make_llm_client(LlmSettings(provider="openai", model="m"), OllamaSettings())
