import json

import httpx
import pytest

from src.clients.ollama_service import OllamaClient
from src.clients.openai_service import OpenAIClient
from src.clients.protocols import ProviderError
from src.config.settings import ProviderConfig


def provider(name, http):
    endpoint = (
        "https://fixture.invalid/v1" if name == "openai" else "http://localhost:11434"
    )
    config = ProviderConfig(name, "fixture-model", endpoint, 9)
    if name == "openai":
        return OpenAIClient(config, http, "offline-placeholder", 80, 0.2)
    return OllamaClient(config, http, 80, 0.2)


@pytest.mark.parametrize("name", ["openai", "ollama"])
def test_embedding_and_generation_contracts(name):
    requests = []

    def respond(request):
        requests.append(request)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[0.2, -0.4]]})
        if request.url.path == "/v1/embeddings":
            return httpx.Response(200, json={"data": [{"embedding": [0.2, -0.4]}]})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200, json={"message": {"content": " fixture answer "}}
            )
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": " fixture answer "}}]}
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = provider(name, http)
        assert client.embed("synthetic text") == [0.2, -0.4]
        assert (
            client.chat("system instructions", "synthetic question") == "fixture answer"
        )

    embedding, chat = requests
    assert embedding.extensions["timeout"]["read"] == 9
    assert chat.extensions["timeout"]["read"] == 9
    embedding_payload = json.loads(embedding.content)
    generation_payload = json.loads(chat.content)
    assert embedding_payload["model"] == generation_payload["model"] == "fixture-model"
    assert embedding_payload["input"] == "synthetic text"
    assert generation_payload["messages"] == [
        {"role": "system", "content": "system instructions"},
        {"role": "user", "content": "synthetic question"},
    ]
    if name == "ollama":
        assert "authorization" not in embedding.headers
        assert embedding_payload["truncate"] is False
        assert generation_payload["stream"] is False
        assert generation_payload["options"] == {"num_predict": 80, "temperature": 0.2}
    else:
        assert embedding.headers["authorization"] == "Bearer offline-placeholder"
        assert embedding_payload["encoding_format"] == "float"
        assert generation_payload["max_completion_tokens"] == 80


@pytest.mark.parametrize("name", ["openai", "ollama"])
@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("timeout", "timed out.*9s"),
        ("unavailable", "connect"),
        ("status", "HTTP 503"),
        ("bad-payload", "invalid"),
        ("redirect", "HTTP 307|invalid"),
    ],
)
def test_provider_errors_are_actionable_and_do_not_leak_response(
    name, failure, message
):
    calls = []

    def respond(request):
        calls.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("sensitive provider details", request=request)
        if failure == "unavailable":
            raise httpx.ConnectError("sensitive provider details", request=request)
        if failure == "status":
            return httpx.Response(503, json={"error": "sensitive provider details"})
        if failure == "redirect":
            return httpx.Response(
                307, headers={"Location": "https://other.invalid/path"}
            )
        return httpx.Response(200, json={"error": "sensitive provider details"})

    with httpx.Client(
        transport=httpx.MockTransport(respond), follow_redirects=False
    ) as http:
        with pytest.raises(ProviderError, match=message) as caught:
            provider(name, http).embed("sensitive provider details")
    assert len(calls) == 1
    assert "sensitive provider details" not in str(caught.value)


@pytest.mark.parametrize("name", ["openai", "ollama"])
def test_empty_answer_reports_provider_error(name):
    payload = (
        {"message": {"content": ""}}
        if name == "ollama"
        else {"choices": [{"message": {"content": None}}]}
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    ) as http:
        with pytest.raises(ProviderError, match="no answer"):
            provider(name, http).chat("system", "question")
