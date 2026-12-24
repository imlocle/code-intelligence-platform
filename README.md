# Code Intelligence Platform

Code Intelligence Platform is a Python CLI for finding where a codebase implements a behavior and asking questions about the relevant source. It indexes Python definitions and statically recognized FastAPI routes, combines semantic retrieval with identifier matching, and presents evidence with project-relative paths and line ranges. It can generate answers using OpenAI or a self-hosted Ollama model.

I built this to explore how retrieval-augmented generation can help a developer navigate an unfamiliar Python service. I wanted to see which code supported an answer, so I kept source attribution through indexing, ranking, and generation. I kept the index on disk and the pipeline in a CLI so that running and inspecting it takes a local checkout.

## Install and try it offline

Use Python 3.13 or 3.14 and Make.

```sh
python3.13 -m venv .venv
make install
make demo
```

The demo indexes a [synthetic order desk](examples/order_desk) with FastAPI routes, an order service, and an in-memory repository. The CLI parses the example without installing or starting FastAPI. The following output is from `make demo`. The first run asks where API routes are defined. The second uses `--resume` and asks how the application retrieves a user.

```text
Offline retrieval (deterministic, no model inference)
app.py:13-15 | health | GET /health
@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
Offline retrieval (deterministic, no model inference)
service.py:14-18 | OrderService.retrieve_user
    def retrieve_user(self, user_id: int) -> dict:
        user = self.repository.get_user(user_id)
        if user is None:
            raise RecordNotFound("User does not exist")
        return user
```

Offline mode uses deterministic token features and prints the actual retrieved source. It makes no network requests and runs no language model. Try these questions with the installed CLI.

```sh
.venv/bin/code-query --offline examples/order_desk "Where are API routes defined?"
.venv/bin/code-query --offline --resume examples/order_desk "How does the application retrieve a user?"
.venv/bin/code-query --offline --resume examples/order_desk "Which service handles order processing?"
.venv/bin/code-query --offline --resume examples/order_desk "What happens when a requested record does not exist?"
```

## How it works

```mermaid
flowchart LR
    CLI["CLI and settings"] --> Scan["Source scanner and Python AST"]
    Scan --> Index["Index service"]
    Index <-->|"Read or replace snapshot"| JSON[("Local JSON index")]
    Index -->|"New chunk text"| Embed["Embedding adapter"]
    CLI -->|"Question"| Embed
    Embed -->|"Query vector"| Rank["Cosine ranking and identifier matching"]
    Index -->|"Indexed chunks"| Rank
    Rank --> Context["Budgeted source excerpts"]
    Context -->|"Retrieval only"| Output["Cited output"]
    Context -->|"Generation enabled"| QA["Question answering service"]
    QA <-->|"Prompt and answer"| Model["Generation adapter"]
    QA --> Output
```

1. The scanner reads eligible Python files without importing them. It uses the AST to identify classes, sync and async functions, and common FastAPI decorators. Chunks preserve source text, definition names, and line ranges. Module documentation is included. Files with invalid syntax can still contribute raw text.
2. The index service embeds each distinct chunk body once per build. With `--resume`, it rescans the current source and reuses embeddings whose exact text matches a compatible snapshot. Edits, deletions, renames, and exclusion changes update the saved results.
3. Retrieval ranks chunks by cosine similarity with boosts for matching identifiers and route metadata. It removes duplicate excerpts and fits whole snippets within a context budget. Generation receives an instruction to cite the source, label inferences, and treat indexed text as untrusted data.

## Provider configuration

Copy [`.env.example`](.env.example) to `.env` in the working directory or set shell environment variables. Shell settings take precedence. Configure embedding and generation independently.

| Setting | Default or behavior |
| --- | --- |
| `EMBEDDING_PROVIDER` | `openai`, `ollama`, or `offline`. The default is `openai`. |
| `LLM_PROVIDER` | `openai` or `ollama`. The default is `openai`. |
| `EMBEDDING_MODEL` | `text-embedding-3-small` for OpenAI and `nomic-embed-text` for Ollama. |
| `LLM_MODEL` | `gpt-4o-mini` for OpenAI and `qwen3:4b-instruct-2507-q4_K_M` for Ollama. |
| `OPENAI_API_KEY` | Required for an active OpenAI role. |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1`. OpenAI endpoints require HTTPS. |
| `OLLAMA_BASE_URL` | `http://localhost:11434`. Use a trusted private endpoint or HTTPS for a remote server. |
| `EMBEDDING_BASE_URL`, `LLM_BASE_URL` | Override the base URL for either role. Use an Ollama base URL without the trailing `/api`. |
| `REQUEST_TIMEOUT`, `EMBEDDING_TIMEOUT`, `LLM_TIMEOUT` | Timeout in seconds. The shared default is 60. A role-specific setting overrides it. |
| `MAX_TOKENS`, `TEMPERATURE` | Generation options. Default to 500 and 0.2. Choose a model that supports them. |

### OpenAI

With an authorized API key set in `.env` or the shell, run this on source you are authorized to send.

```sh
.venv/bin/code-query --allow-remote --index-file .code_index.openai.json examples/order_desk "How are orders quoted?"
```

### Ollama

Install the selected models on your Ollama server. These settings use its native API. For private source, configure Ollama with `OLLAMA_NO_CLOUD=1` on the server and use models installed there. [Ollama local-only configuration](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features)

```sh
export EMBEDDING_PROVIDER=ollama
export EMBEDDING_MODEL=nomic-embed-text
export LLM_PROVIDER=ollama
export LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M
export OLLAMA_BASE_URL=http://localhost:11434

.venv/bin/code-query --index-file .code_index.ollama.json examples/order_desk "What happens when a user does not exist?"
```

Add `--allow-remote` for a non-loopback Ollama endpoint. The CLI reports connection, HTTP, and timeout errors for the configured provider. Each role uses its selected provider throughout the run.

## CLI reference

```text
code-query [OPTIONS] DIRECTORY QUESTION
```

| Option | Behavior |
| --- | --- |
| `--top-k N` | Limit ranked chunks. Defaults to `TOP_K` or 5. |
| `--resume` | Rescan and reuse embeddings from the last complete compatible index. |
| `--rebuild` | Explicitly replace your project's saved index. Use after changing embedding configuration or upgrading a legacy index. |
| `--index-file PATH` | Override `INDEX_FILE`. Defaults to `.code_index.json` or `.code_index.offline.json` in offline mode. |
| `--exclude PATTERN` | Add a repeatable, project-relative gitignore pattern. |
| `--retrieve-only` | Show evidence with the selected embedding provider and skip generation. |
| `--offline` | Use deterministic retrieval and built-in defaults without reading the environment or `.env` for application settings. Explicit CLI options still apply. |
| `--allow-remote` | Authorize data transfer to active OpenAI or non-loopback Ollama endpoints. |
| `--help` | Show help without credentials. |

Use `CONTEXT_BUDGET` to set the serialized evidence size in characters (default 8,000). `MAX_CHUNK_SIZE` limits source characters per excerpt (default 500). `MAX_FILE_BYTES` limits source file size (default 1 MiB). `SKIP_DIRS` and `EXCLUDE_PATTERNS` accept JSON arrays in the environment.

## Privacy and index handling

- Embedding providers receive source chunk text and the question. Generation providers receive the question and selected excerpts with relative paths, line numbers, symbols, and route metadata. The CLI describes each active remote transfer before making requests and requires `--allow-remote`.
- The scanner excludes symlinks, non-Python files, virtual environments, common generated files, and common credential and key locations. It uses project and nested `.gitignore` rules in addition to user exclusions. File filtering cannot identify secrets embedded in ordinary Python source. Review your target and exclusions before authorizing any transfer.
- JSON indexes hold source snippets, an absolute project root, embedding vectors, and provider metadata. Keep indexes private. Use separate paths for different projects or embedding models. The repository ignores the default index files, their lock files, and matched temporary files. Add custom paths to your ignore rules.
- An interrupted build preserves the previous complete index. If a malformed file prevents the CLI from establishing ownership, move it aside or select a different path. See [index compatibility and recovery](docs/development.md#index-compatibility-and-recovery) and [SECURITY.md](SECURITY.md).

## Development

```sh
make run        # CLI help
make test       # Offline tests with mocked network responses
make lint       # Ruff lint
make format     # Ruff format
make docs-check # Internal Markdown links
make check      # Tests, lint, format checks, and links
```

See the [development guide](docs/development.md) for repository boundaries and failure behavior.

## Engineering decisions and limitations

I chose a versioned JSON snapshot because it makes cache behavior and source attribution easy to inspect. Search scans the vectors in memory and indexing sends one request per distinct new chunk. This design targets small Python repositories.

I used AST parsing to recover definitions and line ranges without starting the application. Route detection covers common statically declared FastAPI and APIRouter instances. Router prefixes, aliases imported from other modules, and runtime registration may require reading the surrounding code.

I combined semantic ranking with a small identifier boost because exact names matter when navigating code. Similarity is a ranking signal. An answer can still misinterpret code, omit context, or cite evidence incorrectly. Generation output shows which sources were sent so readers can verify claims. The context bound is in characters and does not account for model-specific tokenization.

I would next measure retrieval on a labeled set of code questions, add batched embedding calls for larger repositories, and expand route resolution to follow router imports and static prefixes.
