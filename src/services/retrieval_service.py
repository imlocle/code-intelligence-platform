import numpy as np
from typing import List, Dict, Any
from src.clients.openai_client import OpenAIClient
from src.config.settings import settings


class RetrievalService:
    """Handles semantic search: retrieving top code chunks for a query."""

    def __init__(self, openai_client: OpenAIClient):
        self.openai_client = openai_client

    def get_top_chunks(
        self, index: List[Dict[str, Any]], query: str, top_k: int = None
    ) -> List[Dict[str, Any]]:
        """Given a query, return the most semantically similar code chunks."""
        try:
            top_k = top_k or settings.top_k
            query_embedding = self.openai_client.embed(query)

            # Check query for route-related
            is_route_query = any(
                keyword in query.lower() for keyword in ["route", "endpoint", "api"]
            )

            if is_route_query:
                route_chunks = [
                    entry for entry in index if entry.get("type") == "route"
                ]
                if route_chunks:
                    scored = []
                    for entry in route_chunks:
                        if not all(key in entry for key in ["content", "embedding"]):
                            print(f"Error: Invalid index entry: {entry}")
                            continue
                        score = self._cosine_similarity(
                            query_embedding, entry["embedding"]
                        )
                        scored.append((score, entry))
                    scored.sort(key=lambda x: x[0], reverse=True)
                    return [entry for _, entry in scored[:top_k]]

            scored = []
            for entry in index:
                if not all(key in entry for key in ["content", "embedding"]):
                    print(f"Error: Invalid index entry: {entry}")
                    continue
                score = self._cosine_similarity(query_embedding, entry.get("embedding"))
                scored.append((score, entry))

            scored.sort(key=lambda x: x[0], reverse=True)
            return [entry for _, entry in scored[:top_k]]
        except Exception as e:
            raise Exception(f"Error: Retrieve Chunks: Failed: {e}")

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        try:
            v1 = np.array(vec1)
            v2 = np.array(vec2)
            return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        except Exception as e:
            raise Exception(f"Error: Cosine Similarity: Failed: {e}")
