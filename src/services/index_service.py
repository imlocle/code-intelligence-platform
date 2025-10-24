from typing import List, Dict, Any
from tqdm import tqdm
from src.clients.openai_client import OpenAIClient
from src.repositories.file_repository import FileRepository
from src.repositories.index_repository import IndexRepository
from src.config.settings import settings


class IndexService:
    """Builds or loads an index of code chunks with embeddings."""

    def __init__(self, openai_client: OpenAIClient, index_file: str = None):
        self.openai_client = openai_client
        self.file_repo = FileRepository()
        self.index_repo = IndexRepository(index_file or settings.index_file)

    def build_index(self, directory: str, resume: bool = False) -> List[Dict[str, Any]]:
        """Build or resume an index of codebase chunks with embeddings."""
        try:
            existing_index = self.index_repo.load(directory=directory) if resume else []
            indexed_files = {item["file"] for item in existing_index}

            chunks = self.file_repo.get_code_chunks(directory)
            new_chunks = []

            for chunk in tqdm(chunks, desc="Embedding Code Chunks"):
                if resume and chunk["file"] in indexed_files:
                    # Skip already indexed files
                    continue
                try:
                    embedding = self.openai_client.embed(chunk["content"])
                    new_chunks.append(
                        {
                            "file": chunk["file"],
                            "content": chunk["content"],
                            "embedding": embedding,
                            "type": chunk.get("type", "raw"),
                        }
                    )
                except Exception as e:
                    print(f"Error: Embedding Chunk: {chunk['file']}: {e}")
                    continue

            final_index = existing_index + new_chunks

            # Save the updated index if new chunks were processed
            if new_chunks or not existing_index:
                self.index_repo.save(index=final_index, directory=directory)

            return final_index
        except Exception as e:
            raise Exception(f"Error: Build Index: Failed: {e}")
