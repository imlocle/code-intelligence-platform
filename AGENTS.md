# Code Intelligence Platform

- Keep Click arguments and orchestration in `main.py`. Keep scanning and persistence in repositories, indexing and retrieval in services, and provider calls in `src/clients/`.
- Load application settings at runtime. Resolve credentials only for active provider roles. Keep help and the offline demo usable without a provider.
- Keep remote transfer disclosure and opt-in ahead of requests. Use synthetic source and mocked transports in tests. Never include credentials, business source, local model endpoints, or generated indexes in the repository.
- Preserve project ownership checks and versioned index recovery behavior. Use the [development guide](docs/development.md#index-compatibility-and-recovery) when changing index compatibility.
- Run `make check` and `make demo`. Update [README.md](README.md), [SECURITY.md](SECURITY.md), and Makefile help when their documented behavior changes. Obtain explicit authorization before committing or pushing.
