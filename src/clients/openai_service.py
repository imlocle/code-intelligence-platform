from typing import NoReturn

import httpx
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, OpenAI

from src.clients.protocols import ProviderError
from src.config.settings import ProviderConfig


class OpenAIClient:
    def __init__(
        self,
        config: ProviderConfig,
        http_client: httpx.Client,
        api_key: str,
        max_tokens: int,
        temperature: float,
    ):
        self.config = config
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = OpenAI(
            api_key=api_key,
            base_url=config.endpoint,
            timeout=config.timeout,
            max_retries=0,
            http_client=http_client,
        )

    def embed(self, text: str) -> list[float]:
        try:
            result = self.client.embeddings.create(
                model=self.config.model, input=text, encoding_format="float"
            )
            return result.data[0].embedding
        except (APIError, AttributeError, IndexError, TypeError, ValueError) as error:
            self._raise_request_error(error)

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        try:
            result = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_completion_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            content = result.choices[0].message.content
        except (APIError, AttributeError, IndexError, TypeError, ValueError) as error:
            self._raise_request_error(error)
        if not isinstance(content, str) or not content.strip():
            raise ProviderError(
                "OpenAI returned no answer. Check the model and MAX_TOKENS."
            )
        return content.strip()

    def _raise_request_error(self, error: Exception) -> NoReturn:
        if isinstance(error, APITimeoutError):
            message = f"request timed out (timeout {self.config.timeout:g}s)"
        elif isinstance(error, APIConnectionError):
            message = "could not connect. Check the endpoint and network"
        elif isinstance(error, APIStatusError):
            message = f"returned HTTP {error.status_code}. Check credentials, model access and limits"
        else:
            message = "returned an invalid response"
        raise ProviderError(f"OpenAI {message}.") from None
