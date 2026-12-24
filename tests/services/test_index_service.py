from pathlib import Path

import pytest

from src.clients.protocols import ProviderError
from src.models import EmbeddingIdentity
from src.repositories.file_repository import FileRepository
from src.repositories.index_repository import IndexError, IndexRepository
from src.services.index_service import IndexService


@pytest.fixture
def identity():
    return EmbeddingIdentity(
        provider="openai", model="mock-embed", endpoint="https://fixture.invalid/v1"
    )


@pytest.fixture
def service(tmp_path, mock_openai_client):
    return IndexService(
        mock_openai_client, FileRepository(), IndexRepository(tmp_path / "index.json")
    )


def test_build_index_reuses_unchanged_embeddings(
    service, identity, mock_openai_client, mocker
):
    Path("x.py").write_text("print('x')\n")
    first = service.build_index(".", identity)
    mock_openai_client.embed.reset_mock()
    save = mocker.spy(service.index_repo, "save")

    second = service.build_index(Path.cwd(), identity, resume=True)

    assert second == first
    mock_openai_client.embed.assert_not_called()
    save.assert_not_called()


def test_build_index_creates_new_index(service, identity, mock_openai_client, mocker):
    Path("a.py").write_text("print('a')\n")
    Path("b.py").write_text("print('b')\n")
    save = mocker.spy(service.index_repo, "save")
    result = service.build_index(".", identity)
    assert [(entry.file, entry.embedding) for entry in result.index] == [
        ("a.py", [0.1, 0.2, 0.3]),
        ("b.py", [0.1, 0.2, 0.3]),
    ]
    assert mock_openai_client.embed.call_count == 2
    save.assert_called_once_with(result)


def test_build_index_preserves_previous_snapshot_on_embedding_error(
    service,
    identity,
    mock_openai_client,
):
    Path("source.py").write_text("original = True\n")
    original = service.build_index(".", identity)
    before = service.index_repo.index_file.read_bytes()
    Path("source.py").write_text("original = False\n")
    mock_openai_client.embed.side_effect = ProviderError("Embedding failed")

    with pytest.raises(ProviderError, match="Embedding failed"):
        service.build_index(".", identity, resume=True)

    assert service.index_repo.index_file.read_bytes() == before
    assert service.index_repo.load(Path.cwd(), identity) == original


def test_build_index_surfaces_top_level_errors(service, identity, mocker):
    mocker.patch.object(service.index_repo, "load", side_effect=IndexError("boom"))
    with pytest.raises(IndexError, match="boom"):
        service.build_index(".", identity, resume=True)
    service.embedder.embed.assert_not_called()


def test_resume_edits_deletes_and_renames(service, identity, mock_openai_client):
    Path("delete.py").write_text("deleted = True\n")
    Path("edit.py").write_text("edit = 1\n")
    Path("rename.py").write_text("renamed = True\n")
    service.build_index(".", identity)
    mock_openai_client.embed.reset_mock()
    Path("delete.py").unlink()
    Path("edit.py").write_text("edit = 2\n")
    Path("rename.py").rename("moved.py")
    Path("copy.py").write_text("renamed = True\n")
    current = service.build_index(".", identity, resume=True)
    assert [(chunk.file, chunk.content) for chunk in current.index] == [
        ("copy.py", "renamed = True\n"),
        ("edit.py", "edit = 2\n"),
        ("moved.py", "renamed = True\n"),
    ]
    mock_openai_client.embed.assert_called_once_with("edit = 2\n")
    assert service.index_repo.load(Path.cwd(), identity) == current


def test_resume_clears_index_after_last_file_is_deleted(service, identity):
    Path("source.py").write_text("exists = True\n")
    service.build_index(".", identity)
    Path("source.py").unlink()
    rebuilt = service.build_index(".", identity, resume=True)
    assert rebuilt.index == [] and rebuilt.dimensions is None
    assert service.index_repo.load(Path.cwd(), identity) == rebuilt


@pytest.mark.parametrize("field", ["provider", "model", "endpoint"])
def test_provider_changes_require_rebuild(service, identity, mock_openai_client, field):
    Path("source.py").write_text("value = 1\n")
    service.build_index(".", identity)
    mock_openai_client.embed.reset_mock()
    different = identity.model_copy(update={field: "changed"})
    for resume in (False, True):
        with pytest.raises(IndexError, match="has changed"):
            service.build_index(".", different, resume=resume)
    mock_openai_client.embed.assert_not_called()
    assert service.build_index(".", different, rebuild=True).embedding == different
    mock_openai_client.embed.assert_called_once()


def test_reject_dimension_change_during_resume(service, identity, mock_openai_client):
    Path("source.py").write_text("value = 1\n")
    old = service.build_index(".", identity)
    Path("source.py").write_text("value = 2\n")
    mock_openai_client.embed.return_value = [1.0, 2.0]
    with pytest.raises(ProviderError, match="dimension changed.*--rebuild"):
        service.build_index(".", identity, resume=True)
    assert service.index_repo.load(Path.cwd(), identity) == old
