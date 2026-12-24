# Security

## Reporting a vulnerability

Use [GitHub's private vulnerability reporting form](https://github.com/imlocle/code-intelligence-platform/security/advisories/new) if it is available. If private reporting is unavailable, open a public issue asking the maintainer for a private channel and omit the technical details. Use synthetic examples and remove credentials, endpoint details, source code, and index contents from reports.

## Data and provider trust

Read [privacy and index handling](README.md#privacy-and-index-handling) before running a provider-backed command. `--offline` runs retrieval without networking. Remote provider selection is explicit, and the CLI requires `--allow-remote` before it contacts OpenAI or a non-loopback Ollama endpoint. HTTP redirects and environment proxies are disabled. Use a trusted server and disable Ollama cloud features when keeping inference local.

Treat the project tree, index directory, and any stored index as local data you control. The scanner excludes symlinks and common sensitive paths. It does not detect confidential literals inside arbitrary source files or offer isolation from a directory that another process can modify during a scan. Keep provider keys in the environment or an ignored `.env` file. Keep generated indexes out of Git and off shared paths.

The CLI does not import indexed modules or execute model output. Indexed text is untrusted input to generation. Review answers and citations before acting on them.
