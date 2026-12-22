# Code Intelligence Platform

A Python CLI for asking questions about a local Python codebase. It indexes source chunks and recognized FastAPI routes, ranks them against the question, and sends selected chunks to OpenAI to generate an answer.

## Local setup

Use Python 3.13 or newer and Make.

```sh
python3.13 -m venv .venv
make install
make test
```

The current checkout has an import mismatch that blocks CLI startup and test collection once dependencies are installed. See the [development guide](docs/development.md#known-startup-blocker) for details.

After the startup issue is resolved, set `OPENAI_API_KEY` in an ignored `.env` file at the repository root or export it in your shell. The default model settings in [settings.py](src/config/settings.py) can be overridden with `EMBEDDING_MODEL` and `LLM_MODEL`.

```sh
make run
.venv/bin/python main.py --top-k 5 /path/to/codebase "How is this code structured?"
```

Use `--resume` to reuse the saved index for the same directory argument. Rebuild without `--resume` after changing source files or the embedding model.

Embedding calls send source chunks and the question to OpenAI. The answer request also sends retrieved chunks and their file paths. Run the CLI only on code you are authorized to send. Keep local index and progress files private.

See the [development guide](docs/development.md) and [AGENTS.md](AGENTS.md).
