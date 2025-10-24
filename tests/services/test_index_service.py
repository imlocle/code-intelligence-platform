import pytest
from src.services.index_service import IndexService


def test_build_index_returns_cached_index(tmp_path, mocker, mock_openai_client):
    """If index_repo.load() returns data, build_index should return it without recomputing."""
    fake_index = [{"file": "x.py", "content": "print('x')", "embedding": [1, 2, 3]}]

    mock_index_repo = mocker.patch("src.services.index_service.IndexRepository")
    mock_index_repo.return_value.load.return_value = fake_index

    service = IndexService(mock_openai_client, index_file=str(tmp_path / "index.json"))
    result = service.build_index(str(tmp_path))

    assert result == fake_index
    mock_index_repo.return_value.save.assert_not_called()
    mock_openai_client.embed.assert_not_called()


def test_build_index_creates_new_index(tmp_path, mocker, mock_openai_client):
    """If no index exists, build_index should process chunks and save embeddings."""
    chunks = [
        {"file": "a.py", "content": "print('a')"},
        {"file": "b.py", "content": "print('b')"},
    ]

    mock_index_repo = mocker.patch("src.services.index_service.IndexRepository")
    mock_index_repo.return_value.load.return_value = []
    mock_index_repo.return_value.save = mocker.Mock()

    mock_file_repo = mocker.patch("src.services.index_service.FileRepository")
    mock_file_repo.return_value.get_code_chunks.return_value = chunks

    service = IndexService(mock_openai_client, index_file=str(tmp_path / "index.json"))
    result = service.build_index(str(tmp_path))

    assert len(result) == 2
    assert all("embedding" in entry for entry in result)
    mock_openai_client.embed.assert_called()
    mock_index_repo.return_value.save.assert_called_once()


def test_build_index_handles_embedding_errors(
    tmp_path, mocker, mock_openai_client, capsys
):
    """If embedding fails for a chunk, it should continue gracefully."""
    chunks = [{"file": "bad.py", "content": "oops"}]

    mock_index_repo = mocker.patch("src.services.index_service.IndexRepository")
    mock_index_repo.return_value.load.return_value = []
    mock_index_repo.return_value.save = mocker.Mock()

    mock_file_repo = mocker.patch("src.services.index_service.FileRepository")
    mock_file_repo.return_value.get_code_chunks.return_value = chunks

    mock_openai_client.embed.side_effect = Exception("Embedding failed")

    service = IndexService(mock_openai_client, index_file=str(tmp_path / "index.json"))
    result = service.build_index(str(tmp_path))

    captured = capsys.readouterr()
    assert result == []
    assert "Error: Embedding Chunk: bad.py" in captured.out


def test_build_index_wraps_top_level_errors(tmp_path, mocker, mock_openai_client):
    """If IndexRepository.load() itself errors, a wrapped exception should be raised."""
    mock_index_repo = mocker.patch("src.services.index_service.IndexRepository")
    mock_index_repo.return_value.load.side_effect = RuntimeError("boom")

    service = IndexService(mock_openai_client, index_file=str(tmp_path / "index.json"))

    with pytest.raises(Exception) as excinfo:
        service.build_index(str(tmp_path))

    assert "Error: Build Index: Failed" in str(excinfo.value)
