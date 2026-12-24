# Development

| Component | Responsibility |
| --- | --- |
| [CLI](../main.py) | Parse arguments, validate active provider configuration, authorize transfers, and wire the pipeline. |
| [Settings](../src/config/settings.py) | Read environment and dotenv values at runtime and resolve provider defaults per role. |
| [Source scanner](../src/repositories/file_repository.py) and [AST chunker](../src/repositories/python_chunks.py) | Apply exclusions, read Python source, and produce bounded excerpts with original line ranges. |
| [Index service](../src/services/index_service.py) and [index repository](../src/repositories/index_repository.py) | Validate embeddings, reuse compatible vectors, and publish atomic snapshots. |
| [Retriever](../src/services/retrieval_service.py) and [question answering](../src/services/qa_service.py) | Rank and deduplicate chunks, select evidence within the budget, and build the answer prompt. |
| [Provider protocols](../src/clients/protocols.py), [OpenAI](../src/clients/openai_service.py), and [Ollama](../src/clients/ollama_service.py) | Expose embedding and generation operations and handle transport and provider errors. |

## Development checks

Use Python 3.13 or 3.14. Run `make install`, `make check`, and `make demo`. Run focused tests with `make test PYTEST_ARGS="-q tests/services"`. The tests reject real socket connections and use HTTP mocks or synthetic local fixtures. The [CI workflow](../.github/workflows/ci.yml) uses both supported versions and read-only repository permissions.

The original Python 3.13 checkout installed successfully but failed CLI startup and pytest collection. Three modules imported a nonexistent `src.clients.openai_client`, and QA referenced an undefined `OpenAIService`. Separately, settings required an API key at import time. The CLI now constructs settings and provider clients when the requested operation needs them, and the services use small provider protocols.

## Index compatibility and recovery

The versioned JSON snapshot retains the `directory` and `index` fields and adds `schema_version`, embedding provider, model, endpoint, and vector dimensions. Entries include deterministic chunk IDs, original source text, relative filenames and line ranges. A matching provider name, configured model and endpoint establish compatibility. If weights change behind the same name and dimensions, explicitly rebuild the index.

| Situation | Recovery |
| --- | --- |
| Python files changed, moved or disappeared | Use `--resume`. The project is scanned again and only current excerpts are retained. |
| Saved embedding provider, model, or endpoint changed | Use `--rebuild` or another `--index-file`. |
| Legacy index or malformed entries with known project ownership | Use `--rebuild` to replace it. |
| Unreadable JSON, unexpected schema, or a different project root | Keep the file for inspection and select a different path. |
| Indexing interrupted or an embedding request failed | Run again with `--resume` to reuse the last successful snapshot. New embeddings from the interrupted run may need to be computed again. |

The original scan-progress file is obsolete. Recording a file as scanned before its embeddings were committed could omit chunks on retry. The current workflow holds a per-index lock from ownership check through save, writes a private temporary file in the same directory, and replaces the snapshot only after successful embedding. A crash before replacement can leave a temporary file. While no writer is active, remove orphaned temporary files if needed.

## Provider references

OpenAI uses the official Python SDK with the embeddings and Chat Completions APIs. Ollama uses its native JSON endpoints over HTTPX, so an additional Ollama SDK is unnecessary. Provider requests time out according to the role settings and are attempted once. The tests exercise response handling through both adapters. Live model availability, network configuration, and account access depend on the deployment.

- [OpenAI Python SDK v2](https://github.com/openai/openai-python/tree/v2.0.0)
- [OpenAI embeddings API](https://developers.openai.com/api/reference/resources/embeddings/methods/create)
- [OpenAI Chat Completions API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- [Ollama embeddings API](https://docs.ollama.com/api/embed)
- [Ollama chat API](https://docs.ollama.com/api/chat)
