import click

from src.clients.openai_client import OpenAIClient
from src.services.index_service import IndexService
from src.services.output_service import OutputService
from src.services.qa_service import QAService
from src.services.retrieval_service import RetrievalService


@click.command()
@click.argument(
    "directory", type=click.Path(exists=True, file_okay=False, dir_okay=True)
)
@click.argument("question")
@click.option("--top-k", default=5, show_default=True)
@click.option(
    "--resume",
    is_flag=True,
    default=False,
    help="Resume indexing from the last saved progress if available.",
)
def main(directory: str, question: str, top_k: int, resume: bool) -> None:
    """Codebase QA CLI.

    Processes a codebase directory and a user question to provide answers using OpenAI's API.

    Args:
        directory: Path to the codebase directory (must exist).
        question: Question about the codebase.
    """
    try:
        openai_client = OpenAIClient()

        index_service = IndexService(openai_client)
        index = index_service.build_index(directory=directory, resume=resume)

        retrieval_service = RetrievalService(openai_client)
        chunks = retrieval_service.get_top_chunks(index, question, top_k)

        qa_service = QAService(openai_client)
        answer = qa_service.answer(question, chunks)

        click.echo(OutputService.format_answer(answer))
    except Exception as e:
        click.echo(OutputService.format_error(str(e)))
        raise click.Abort()


if __name__ == "__main__":
    main()
