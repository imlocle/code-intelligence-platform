import math

from src.clients.protocols import Embedder, ProviderError
from src.models import IndexedChunk, IndexSnapshot
from src.utils.terms import terms
from src.utils.vectors import VectorError, unit_vector

_ROUTE_WORDS = {"route", "routes", "api", "endpoint", "endpoints"}


class RetrievalService:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder

    def get_top_chunks(
        self, snapshot: IndexSnapshot, query: str, top_k: int = 5
    ) -> list[IndexedChunk]:
        if top_k < 1:
            raise ValueError("top-k must be positive.")
        if not snapshot.index:
            return []

        query_terms = terms(query)
        route_query = bool(query_terms & _ROUTE_WORDS)
        offline = snapshot.embedding.provider == "offline"
        ranked = []
        try:
            query_vector = unit_vector(self.embedder.embed(query), snapshot.dimensions)
            for chunk in snapshot.index:
                vector = unit_vector(chunk.embedding, snapshot.dimensions)
                similarity = math.fsum(
                    a * b for a, b in zip(query_vector, vector, strict=True)
                )
                metadata = " ".join(
                    [
                        chunk.file,
                        chunk.symbol,
                        *(f"{route.method} {route.path}" for route in chunk.routes),
                    ]
                )
                identifier_hits = query_terms & terms(metadata)
                source_hits = query_terms & terms(chunk.content)
                route_boost = 0.15 if route_query and chunk.routes else 0
                lexical = (0.6 * len(identifier_hits) + 0.25 * len(source_hits)) / max(
                    len(query_terms), 1
                )
                if not (identifier_hits or source_hits or route_boost) and (
                    offline or similarity <= 0
                ):
                    continue
                ranked.append((similarity + lexical + route_boost, chunk))
        except VectorError as error:
            raise ProviderError(
                f"Cannot rank embeddings: {error} Check the model and rebuild if it changed."
            ) from None

        ranked.sort(
            key=lambda item: (-item[0], item[1].file, item[1].start_line, item[1].id)
        )
        selected = []
        seen_content: set[str] = set()
        for _, chunk in ranked:
            if chunk.content in seen_content:
                continue
            selected.append(chunk)
            seen_content.add(chunk.content)
            if len(selected) == top_k:
                break
        return selected
