# Code Intelligence Platform

- Keep Click argument parsing and orchestration in `main.py`. Put file scanning and index persistence in repositories, indexing and retrieval in services, and provider calls in `src/clients/`.
- Keep model and indexing settings in `src/config/settings.py`. Preserve the index format and its directory matching when changing resume behavior.
- Use synthetic code and mock the provider in tests. Keep keys, indexed source contents, local state, and generated embeddings out of Git. Obtain authorization before sending repository code to an external provider.
- Run `make test` after installing dependencies. Keep startup or test failures documented in the [development guide](docs/development.md) and use targeted tests for behavior changes.
- Update [README.md](README.md) and the Makefile help when arguments or setup commands change. Obtain explicit authorization before committing or pushing.
