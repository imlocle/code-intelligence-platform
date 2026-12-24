import pytest

from src.clients.protocols import ProviderError
from src.models import EmbeddingIdentity, IndexedChunk, IndexSnapshot, Route
from src.services.retrieval_service import RetrievalService
from src.utils.vectors import VectorError, cosine_similarity, unit_vector


def snapshot(*rows, provider="openai"):
    return IndexSnapshot(
        directory="/fixture",
        embedding=EmbeddingIdentity(provider=provider, model="fixture", endpoint=""),
        dimensions=2 if rows else None,
        index=[
            IndexedChunk(
                id=f"{number:064x}",
                file=file,
                start_line=1,
                end_line=1,
                kind="module",
                content=content,
                embedding=vector,
                **metadata,
            )
            for number, (file, content, vector, metadata) in enumerate(rows)
        ],
    )


def test_cosine_similarity_basic():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine_similarity([1e300, 0], [1e-300, 0]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "vector",
    [None, [], [0, 0], [1], [float("nan"), 1], [1, float("inf")], [True, 0], ["1", 2]],
)
def test_cosine_similarity_handles_error(vector):
    with pytest.raises(VectorError):
        cosine_similarity([1, 2], vector)
    if vector != [1]:
        with pytest.raises(VectorError):
            unit_vector(vector)


def test_get_top_chunks_returns_sorted_results(mocker):
    client = mocker.Mock(embed=mocker.Mock(return_value=[1.0, 0.0]))
    index = snapshot(
        ("a.py", "code A", [1.0, 0.0], {}),
        ("b.py", "code B", [0.0, 1.0], {}),
        ("c.py", "code C", [0.5, 0.5], {}),
    )
    results = RetrievalService(client).get_top_chunks(
        index, query="test query", top_k=2
    )
    client.embed.assert_called_once_with("test query")
    assert [result.file for result in results] == ["a.py", "c.py"]


def test_get_top_chunks_surfaces_provider_failure(mocker):
    client = mocker.Mock()
    client.embed.side_effect = ProviderError("provider down")
    index = snapshot(("a.py", "value = 1", [1.0, 0.0], {}))
    with pytest.raises(ProviderError, match="provider down"):
        RetrievalService(client).get_top_chunks(index, query="anything")


def test_route_boost_keeps_related_nonroute_evidence_and_deduplicates(mocker):
    client = mocker.Mock(embed=mocker.Mock(return_value=[1, 0]))
    index = snapshot(
        ("z.py", "return items", [1.0, 0.0], {}),
        ("b.py", "return items", [1.0, 0.0], {}),
        (
            "routes.py",
            "@orders.get('/items')",
            [1.0, 0.0],
            {"routes": [Route(method="GET", path="/items")]},
        ),
    )
    result = RetrievalService(client).get_top_chunks(
        index, query="list API routes", top_k=5
    )
    assert [item.file for item in result] == ["routes.py", "b.py"]


def test_identifier_boost_and_empty_evidence(mocker):
    client = mocker.Mock(embed=mocker.Mock(return_value=[1, 0]))
    index = snapshot(
        ("x.py", "unrelated code", [1.0, 0.0], {}),
        (
            "catalog.py",
            "return inventory",
            [0.85, 0.5],
            {"symbol": "Catalog.fetch_items"},
        ),
        provider="offline",
    )
    service = RetrievalService(client)
    assert [
        result.file for result in service.get_top_chunks(index, query="fetch_items")
    ] == ["catalog.py"]
    assert service.get_top_chunks(index, query="unmatched_question") == []
    client.embed.reset_mock()
    assert service.get_top_chunks(snapshot(), "anything") == []
    client.embed.assert_not_called()


def test_incompatible_query_embedding_reports_rebuild(mocker):
    client = mocker.Mock(embed=mocker.Mock(return_value=[1]))
    index = snapshot(("x.py", "value = 1", [1.0, 0.0], {}))
    with pytest.raises(ProviderError, match="dimension changed.*rebuild"):
        RetrievalService(client).get_top_chunks(index, "value")
