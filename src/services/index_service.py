from pathlib import Path

from src.clients.protocols import Embedder, ProviderError
from src.models import EmbeddingIdentity, IndexedChunk, IndexSnapshot
from src.repositories.file_repository import FileRepository
from src.repositories.index_repository import IndexRepository
from src.utils.vectors import VectorError, unit_vector


class IndexService:
    def __init__(
        self, embedder: Embedder, file_repo: FileRepository, index_repo: IndexRepository
    ):
        self.embedder = embedder
        self.file_repo = file_repo
        self.index_repo = index_repo

    def build_index(
        self,
        directory: str | Path,
        embedding: EmbeddingIdentity,
        *,
        resume: bool = False,
        rebuild: bool = False,
    ) -> IndexSnapshot:
        root = Path(directory).resolve()
        with self.index_repo.locked():
            previous = self.index_repo.load(root, embedding, rebuild=rebuild)
            reusable = previous if resume and not rebuild else None
            embeddings = (
                {entry.content: entry.embedding for entry in reusable.index}
                if reusable
                else {}
            )
            dimensions = reusable.dimensions if reusable else None
            entries = []
            for chunk in self.file_repo.get_code_chunks(root):
                vector = embeddings.get(chunk.content)
                if vector is None:
                    try:
                        vector = self.embedder.embed(chunk.content)
                        unit_vector(vector, dimensions)
                    except VectorError as error:
                        hint = (
                            " Run with --rebuild if the server's embedding model changed."
                            if reusable
                            else ""
                        )
                        raise ProviderError(
                            f"Invalid embedding for {ascii(chunk.citation)}: {error}{hint}"
                        ) from None
                    dimensions = len(vector)
                    embeddings[chunk.content] = vector
                entries.append(IndexedChunk(**chunk.model_dump(), embedding=vector))

            snapshot = IndexSnapshot(
                directory=str(root),
                embedding=embedding,
                dimensions=dimensions if entries else None,
                index=entries,
            )
            if not resume or snapshot != previous:
                self.index_repo.save(snapshot)
            return snapshot
