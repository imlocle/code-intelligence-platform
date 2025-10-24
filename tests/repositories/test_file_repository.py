import pytest
from src.repositories.file_repository import FileRepository


def test_get_code_chunks_reads_and_chunks(tmp_path, mocker):
    """Should read .py files and split contents into chunks."""
    file1 = tmp_path / "a.py"
    file1.write_text("print('hello world')" * 5)

    file2 = tmp_path / "b.py"
    file2.write_text("print('another')" * 3)

    mocker.patch(
        "src.repositories.file_repository.list_python_files",
        return_value=[file1, file2],
    )
    mocker.patch(
        "src.repositories.file_repository.read_file_safe",
        side_effect=[file1.read_text(), file2.read_text()],
    )
    mock_chunk_text = mocker.patch(
        "src.repositories.file_repository.chunk_text",
        side_effect=lambda txt, _: [txt[:10], txt[10:]],
    )

    repo = FileRepository(max_chunk_size=10)
    chunks = repo.get_code_chunks(str(tmp_path))

    assert len(chunks) == 4
    assert all("file" in chunk and "content" in chunk for chunk in chunks)
    mock_chunk_text.assert_called()


def test_get_code_chunks_invalid_directory():
    """Should raise FileNotFoundError if directory is invalid."""
    repo = FileRepository()
    with pytest.raises(Exception) as excinfo:
        repo.get_code_chunks("not_a_real_dir")
    assert "Error: Codebase:" in str(excinfo.value)


def test_get_code_chunks_handles_file_read_error(tmp_path, mocker, capsys):
    """Should skip files that fail to read and continue gracefully."""
    file1 = tmp_path / "bad.py"
    file1.write_text("print('bad')")

    mocker.patch(
        "src.repositories.file_repository.list_python_files", return_value=[file1]
    )
    mocker.patch(
        "src.repositories.file_repository.read_file_safe",
        side_effect=Exception("read error"),
    )
    mocker.patch(
        "src.repositories.file_repository.chunk_text", return_value=["fake chunk"]
    )

    repo = FileRepository(max_chunk_size=10)
    result = repo.get_code_chunks(str(tmp_path))

    captured = capsys.readouterr()
    assert result == []
    assert "Error: File:" in captured.out


def test_get_code_chunks_wraps_unexpected_error(tmp_path, mocker):
    """Should wrap unexpected errors in a top-level Exception."""
    mocker.patch(
        "src.repositories.file_repository.list_python_files",
        side_effect=RuntimeError("boom"),
    )

    repo = FileRepository()
    with pytest.raises(Exception) as excinfo:
        repo.get_code_chunks(str(tmp_path))

    assert "Error: Codebase:" in str(excinfo.value)
