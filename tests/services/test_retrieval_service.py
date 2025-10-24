import pytest
from src.services.retrieval_service import RetrievalService


class DummyOpenAIClient:
    """Mock OpenAI client for embedding generation."""

    def __init__(self, embedding):
        self._embedding = embedding
        self.called_with = None

    def embed(self, text: str):
        self.called_with = text
        return self._embedding


def test_cosine_similarity_basic():
    """Should compute cosine similarity correctly."""
    service = RetrievalService(openai_client=None)

    v1 = [1, 0]
    v2 = [1, 0]
    sim = service._cosine_similarity(v1, v2)
    assert sim == pytest.approx(1.0)

    v3 = [0, 1]
    sim_orthogonal = service._cosine_similarity(v1, v3)
    assert sim_orthogonal == pytest.approx(0.0)

    v4 = [-1, 0]
    sim_opposite = service._cosine_similarity(v1, v4)
    assert sim_opposite == pytest.approx(-1.0)


def test_cosine_similarity_handles_error():
    """Should raise a wrapped exception on invalid input."""
    service = RetrievalService(openai_client=None)
    with pytest.raises(Exception) as exc:
        service._cosine_similarity([1, 2], None)
    assert "Cosine Similarity" in str(exc.value)


def test_get_top_chunks_returns_sorted_results():
    """Should return top_k most similar chunks, sorted by score."""
    mock_embedding = [1.0, 0.0]
    client = DummyOpenAIClient(embedding=mock_embedding)
    service = RetrievalService(openai_client=client)

    index = [
        {"file": "a.py", "content": "code A", "embedding": [1.0, 0.0]},
        {"file": "b.py", "content": "code B", "embedding": [0.0, 1.0]},
        {"file": "c.py", "content": "code C", "embedding": [0.5, 0.5]},
    ]

    results = service.get_top_chunks(index, query="test query", top_k=2)

    assert client.called_with == "test query"

    assert len(results) == 2
    assert results[0]["file"] == "a.py"
    assert results[1]["file"] == "c.py"


def test_get_top_chunks_handles_exception(monkeypatch):
    """Should wrap and raise exception if embedding or similarity fails."""

    class BadClient:
        def embed(self, text):
            raise RuntimeError("OpenAI down")

    service = RetrievalService(openai_client=BadClient())

    with pytest.raises(Exception) as exc:
        service.get_top_chunks([], query="anything")
    assert "Retrieve Chunks" in str(exc.value)
