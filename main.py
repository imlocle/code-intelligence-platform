from pathlib import Path

import click
import httpx
from pydantic import ValidationError
from pydantic_settings import SettingsError

from src.clients.offline import OfflineEmbedder
from src.clients.ollama_service import OllamaClient
from src.clients.openai_service import OpenAIClient
from src.clients.protocols import ProviderError
from src.config.settings import ProviderConfig, Settings
from src.models import EmbeddingIdentity
from src.repositories.file_repository import FileRepository
from src.repositories.index_repository import IndexError, IndexRepository
from src.services.index_service import IndexService
from src.services.output_service import format_sources, terminal_text
from src.services.qa_service import INSUFFICIENT_EVIDENCE, QAService, select_context
from src.services.retrieval_service import RetrievalService


def _client(
    config: ProviderConfig, settings: Settings, http: httpx.Client
) -> OllamaClient | OpenAIClient:
    if config.provider == "ollama":
        return OllamaClient(config, http, settings.max_tokens, settings.temperature)
    assert settings.openai_api_key is not None
    return OpenAIClient(
        config,
        http,
        settings.openai_api_key.get_secret_value(),
        settings.max_tokens,
        settings.temperature,
    )


@click.command()
@click.argument(
    "directory", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.argument("question")
@click.option(
    "--top-k",
    type=click.IntRange(min=1),
    help="Maximum results. Defaults to TOP_K (5).",
)
@click.option(
    "--resume",
    is_flag=True,
    help="Rescan and reuse embeddings from the last complete index.",
)
@click.option(
    "--rebuild", is_flag=True, help="Explicitly replace this project's saved index."
)
@click.option(
    "--index-file",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Override INDEX_FILE.",
)
@click.option(
    "--exclude",
    multiple=True,
    metavar="PATTERN",
    help="Exclude a project-relative gitignore pattern.",
)
@click.option(
    "--retrieve-only",
    is_flag=True,
    help="Show ranked evidence without calling a generation model.",
)
@click.option(
    "--offline",
    is_flag=True,
    help="Use deterministic retrieval with no network or generation.",
)
@click.option(
    "--allow-remote",
    is_flag=True,
    help="Authorize source or question transfer to the configured remote providers.",
)
def main(
    directory: Path,
    question: str,
    top_k: int | None,
    resume: bool,
    rebuild: bool,
    index_file: Path | None,
    exclude: tuple[str, ...],
    retrieve_only: bool,
    offline: bool,
    allow_remote: bool,
) -> None:
    """Index local Python source and ask a question about DIRECTORY."""
    if resume and rebuild:
        raise click.UsageError("Use either --resume or --rebuild.")
    question = question.strip()
    if not question:
        raise click.BadParameter("Question cannot be blank.", param_hint="QUESTION")

    try:
        # Explicit offline mode ignores dotenv and provider environment settings.
        settings = (
            Settings.model_construct(embedding_provider="offline")
            if offline
            else Settings()
        )
        embedding = settings.provider_config("embedding")
        offline_mode = embedding.provider == "offline"
        generation = (
            None
            if offline_mode or retrieve_only
            else settings.provider_config("generation")
        )
        remote = []
        if embedding.needs_consent:
            remote.append(
                f"Embedding sends source chunk text and your question to {embedding.endpoint}."
            )
        if generation and generation.needs_consent:
            remote.append(
                f"Generation sends your question, retrieved source, paths, line numbers and symbols to {generation.endpoint}."
            )
        if remote:
            disclosure = terminal_text(" ".join(remote))
            if not allow_remote:
                raise click.ClickException(
                    f"{disclosure} Pass --allow-remote to authorize this transfer."
                )
            click.echo(disclosure, err=True)
        default_index = (
            Path(".code_index.offline.json")
            if offline_mode and "index_file" not in settings.model_fields_set
            else settings.index_file
        )
        index_repo = IndexRepository(index_file or default_index)
        file_repo = FileRepository(
            max_chunk_size=settings.max_chunk_size,
            skip_dirs=settings.skip_dirs,
            exclude_patterns=[*settings.exclude_patterns, *exclude],
            max_file_bytes=settings.max_file_bytes,
        )
        identity = EmbeddingIdentity(
            provider=embedding.provider,
            model=embedding.model,
            endpoint=embedding.endpoint,
        )
        with httpx.Client(trust_env=False, follow_redirects=False) as http:
            embedder = (
                OfflineEmbedder()
                if offline_mode
                else _client(embedding, settings, http)
            )
            snapshot = IndexService(embedder, file_repo, index_repo).build_index(
                directory, identity, resume=resume, rebuild=rebuild
            )
            chunks = RetrievalService(embedder).get_top_chunks(
                snapshot, question, top_k or settings.top_k
            )
            context = select_context(chunks, settings.context_budget)
            sources = [chunk for chunk, _ in context]
            if generation is None:
                if offline_mode:
                    click.echo("Offline retrieval (deterministic, no model inference)")
                else:
                    click.echo("Retrieved source")
                click.echo(
                    format_sources(sources, excerpts=True)
                    if sources
                    else INSUFFICIENT_EVIDENCE
                )
            else:
                answer = (
                    QAService(_client(generation, settings, http)).answer(
                        question, context
                    )
                    if context
                    else INSUFFICIENT_EVIDENCE
                )
                click.echo(f"=== Answer ===\n{terminal_text(answer)}")
                if sources:
                    click.echo(
                        f"\nSources supplied to the model\n{format_sources(sources)}"
                    )
    except ValidationError as error:
        # Pydantic's default error display can include credentials in the input.
        invalid = ", ".join(
            ".".join(map(str, detail["loc"])) for detail in error.errors()
        )
        raise click.ClickException(
            f"Invalid settings: {invalid}. Check .env or your environment."
        ) from None
    except SettingsError:
        raise click.ClickException(
            "Could not read settings. Use JSON arrays for list-valued settings."
        ) from None
    except (IndexError, ProviderError, ValueError, OSError) as error:
        raise click.ClickException(terminal_text(str(error))) from None


if __name__ == "__main__":
    main()
