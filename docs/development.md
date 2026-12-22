# Development

| Component | Responsibility |
| --- | --- |
| [main.py](../main.py) | Parses the directory, question, `--top-k`, and `--resume` arguments and runs the pipeline |
| [FileRepository](../src/repositories/file_repository.py) | Walks Python files, chunks their source, and extracts recognized FastAPI routes |
| [IndexService](../src/services/index_service.py) and [IndexRepository](../src/repositories/index_repository.py) | Embed chunks and store the index with its directory identifier |
| [RetrievalService](../src/services/retrieval_service.py) | Ranks indexed chunks by cosine similarity and prefers route chunks for route-related questions |
| [QAService](../src/services/qa_service.py) and [the provider client](../src/clients/openai_service.py) | Assemble the answer prompt and handle provider requests |

By default, `.code_index.json` stores paths, source chunks, and embeddings. `.code_index_state.json` tracks file-scanning progress. Both paths are relative to the working directory by default and can be set with `INDEX_FILE` and `STATE_FILE`. Use separate paths if you need to retain indexes for multiple projects.

## Local tests

Use `make test` or `make test PYTEST_ARGS="-q tests/utils"`. The Makefile supplies a dummy API key because settings are loaded at import time. The suite uses mocks for provider interactions.

## Known startup blocker

The checked-in OpenAI adapter defines `OpenAIClient` in `src/clients/openai_service.py`. The CLI, index service, and retrieval service import it from the missing `src.clients.openai_client` module. The QA service imports `OpenAIService`, which the existing adapter does not define. These import mismatches block CLI startup and pytest collection before any API calls.
