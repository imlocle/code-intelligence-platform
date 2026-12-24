from typing import Protocol


class ProviderError(RuntimeError):
    """A provider request or response failed."""


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...


class Generator(Protocol):
    def chat(self, system_prompt: str, user_prompt: str) -> str: ...
