from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration settings for the codebase QA CLI."""

    openai_api_key: str
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    max_tokens: int = 500
    temperature: float = 0.7
    index_file: str = ".code_index.json"
    max_chunk_size: int = 500
    top_k: int = 5
    skip_dirs: List[str] = [
        ".venv",
        "__pycache__",
        "node_modules",
        ".git",
        "build",
        "dist",
        "venv",
        "python",
    ]
    state_file: str = ".code_index_state.json"

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()
