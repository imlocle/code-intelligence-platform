from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["openai", "ollama", "offline"]


@dataclass(frozen=True)
class ProviderConfig:
    provider: ProviderName
    model: str
    endpoint: str
    timeout: float

    @property
    def needs_consent(self) -> bool:
        return self.provider == "openai" or (
            self.provider == "ollama"
            and httpx.URL(self.endpoint).host not in {"localhost", "127.0.0.1", "::1"}
        )


class Settings(BaseSettings):
    embedding_provider: ProviderName = "openai"
    llm_provider: Literal["openai", "ollama"] = "openai"
    embedding_model: str | None = None
    llm_model: str | None = None
    embedding_base_url: str | None = None
    llm_base_url: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: SecretStr | None = None
    request_timeout: float = Field(default=60, gt=0, allow_inf_nan=False)
    embedding_timeout: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    llm_timeout: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_tokens: int = Field(default=500, ge=1)
    temperature: float = Field(default=0.2, ge=0, le=2)
    index_file: Path = Path(".code_index.json")
    max_chunk_size: int = Field(default=500, ge=1, le=8_000)
    top_k: int = Field(default=5, ge=1)
    context_budget: int = Field(default=8_000, ge=1)
    max_file_bytes: int = Field(default=1_048_576, ge=1)
    skip_dirs: list[str] = Field(default_factory=list)
    exclude_patterns: list[str] = Field(default_factory=list)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    def provider_config(
        self, role: Literal["embedding", "generation"]
    ) -> ProviderConfig:
        if role == "embedding" and self.embedding_provider == "offline":
            return ProviderConfig("offline", "token-hash-v1", "", self.request_timeout)

        if role == "embedding":
            provider = self.embedding_provider
            model = self.embedding_model
            endpoint = self.embedding_base_url
            timeout = self.embedding_timeout
            defaults = {
                "openai": "text-embedding-3-small",
                "ollama": "nomic-embed-text",
            }
        else:
            provider = self.llm_provider
            model = self.llm_model
            endpoint = self.llm_base_url
            timeout = self.llm_timeout
            defaults = {
                "openai": "gpt-4o-mini",
                "ollama": "qwen3:4b-instruct-2507-q4_K_M",
            }

        if provider == "openai" and (
            not self.openai_api_key
            or not self.openai_api_key.get_secret_value().strip()
        ):
            raise ValueError(
                "Set OPENAI_API_KEY for OpenAI or select Ollama or --offline."
            )

        base_url = endpoint or (
            self.openai_base_url if provider == "openai" else self.ollama_base_url
        )
        try:
            url = httpx.URL(base_url)
            authority = urlsplit(base_url).netloc
        except (httpx.InvalidURL, ValueError):
            raise ValueError(f"Invalid {role} provider endpoint.") from None
        if (
            url.scheme not in {"http", "https"}
            or not url.host
            or url.userinfo
            or "@" in authority
            or "?" in base_url
            or "#" in base_url
        ):
            raise ValueError(
                f"Use an HTTP(S) {role} endpoint without credentials, query or fragment."
            )
        if provider == "openai" and url.scheme != "https":
            raise ValueError(
                "Use HTTPS for OpenAI endpoints to protect OPENAI_API_KEY."
            )

        model_name = model.strip() if model is not None else defaults[provider]
        if not model_name:
            raise ValueError(f"Set a nonempty {role} model.")
        if provider == "ollama" and model_name.lower().endswith((":cloud", "-cloud")):
            raise ValueError(
                "Select a locally installed Ollama model instead of a cloud model."
            )

        return ProviderConfig(
            provider, model_name, str(url).rstrip("/"), timeout or self.request_timeout
        )
