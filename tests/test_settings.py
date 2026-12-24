import pytest
from pydantic import ValidationError

from src.config.settings import Settings


def test_settings_can_load_without_credentials():
    settings = Settings()
    with pytest.raises(ValueError, match="Set OPENAI_API_KEY"):
        settings.provider_config("embedding")


def test_roles_resolve_independent_model_endpoint_and_timeout():
    settings = Settings(
        embedding_provider="ollama",
        embedding_model="local-fixture",
        embedding_base_url="http://127.0.0.1:12000/",
        embedding_timeout=12,
        llm_provider="openai",
        llm_model="test-model",
        llm_base_url="https://fixture.invalid/v1",
        llm_timeout=35,
        openai_api_key="offline-placeholder",
    )
    embedding = settings.provider_config("embedding")
    generation = settings.provider_config("generation")
    assert (
        embedding.provider,
        embedding.model,
        embedding.endpoint,
        embedding.timeout,
    ) == (
        "ollama",
        "local-fixture",
        "http://127.0.0.1:12000",
        12,
    )
    assert (
        generation.provider,
        generation.model,
        generation.endpoint,
        generation.timeout,
    ) == (
        "openai",
        "test-model",
        "https://fixture.invalid/v1",
        35,
    )
    assert not embedding.needs_consent
    assert generation.needs_consent


def test_local_defaults_and_no_key_requirement():
    settings = Settings(embedding_provider="ollama", llm_provider="ollama")
    assert settings.provider_config("embedding").model == "nomic-embed-text"
    assert (
        settings.provider_config("generation").model == "qwen3:4b-instruct-2507-q4_K_M"
    )


@pytest.mark.parametrize(
    "endpoint",
    [
        "file:///tmp/model",
        "http://token@localhost",
        "https://localhost?token=placeholder",
        "https://localhost/#route",
        "http://localhost:bad",
        "https://@localhost",
    ],
)
def test_reject_invalid_or_credentialed_endpoints(endpoint):
    settings = Settings(embedding_provider="ollama", embedding_base_url=endpoint)
    with pytest.raises(ValueError, match="endpoint"):
        settings.provider_config("embedding")


def test_requires_https_for_openai_key_transfer():
    settings = Settings(
        openai_api_key="offline-placeholder", openai_base_url="http://localhost:8000/v1"
    )
    with pytest.raises(ValueError, match="Use HTTPS"):
        settings.provider_config("generation")


def test_ollama_cloud_models_are_rejected():
    with pytest.raises(ValueError, match="locally installed"):
        Settings(llm_provider="ollama", llm_model="demo:cloud").provider_config(
            "generation"
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"embedding_provider": "anything"},
        {"request_timeout": 0},
        {"llm_timeout": float("inf")},
        {"top_k": -1},
        {"max_chunk_size": 0},
        {"max_chunk_size": 8001},
        {"context_budget": -5},
    ],
)
def test_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValidationError):
        Settings(**kwargs)
