import httpx

from src.clients.protocols import ProviderError
from src.config.settings import ProviderConfig


class OllamaClient:
    def __init__(
        self,
        config: ProviderConfig,
        http_client: httpx.Client,
        max_tokens: int,
        temperature: float,
    ):
        self.config = config
        self.client = http_client
        self.max_tokens = max_tokens
        self.temperature = temperature

    def _post(self, path: str, payload: dict) -> dict:
        try:
            response = self.client.post(
                f"{self.config.endpoint}/api/{path}",
                json=payload,
                timeout=self.config.timeout,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException:
            raise ProviderError(
                f"Ollama request timed out (timeout {self.config.timeout:g}s)."
            ) from None
        except httpx.HTTPStatusError as error:
            raise ProviderError(
                f"Ollama returned HTTP {error.response.status_code}. "
                "Check the endpoint and whether the selected model is installed."
            ) from None
        except httpx.RequestError:
            raise ProviderError(
                "Could not connect to Ollama. Check that the server is running."
            ) from None
        except ValueError:
            raise ProviderError("Ollama returned invalid JSON.") from None
        if not isinstance(data, dict):
            raise ProviderError("Ollama returned an invalid response.")
        return data

    def embed(self, text: str) -> list[float]:
        result = self._post(
            "embed", {"model": self.config.model, "input": text, "truncate": False}
        )
        vectors = result.get("embeddings")
        if (
            not isinstance(vectors, list)
            or len(vectors) != 1
            or not isinstance(vectors[0], list)
        ):
            raise ProviderError("Ollama returned an invalid embedding response.")
        return vectors[0]

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        result = self._post(
            "chat",
            {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {
                    "num_predict": self.max_tokens,
                    "temperature": self.temperature,
                },
            },
        )
        message = result.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderError(
                "Ollama returned no answer. Check the model and MAX_TOKENS."
            )
        return content.strip()
