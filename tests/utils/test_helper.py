import pytest

from src.repositories.file_repository import FileRepository
from src.repositories.python_chunks import chunk_text


def test_list_python_files_finds_py_files(tmp_path):
    file1 = tmp_path / "a.py"
    file2 = tmp_path / "nested" / "b.py"
    file2.parent.mkdir()
    file1.touch()
    file2.touch()
    (tmp_path / "notes.txt").touch()
    assert list(FileRepository().list_python_files(tmp_path)) == [file1, file2]


def test_list_python_files_invalid_directory():
    with pytest.raises(FileNotFoundError, match="Project directory does not exist"):
        list(FileRepository().list_python_files("non_existent_dir"))


def test_read_file_safe_reads_content(tmp_path):
    path = tmp_path / "example.py"
    content = "print('hello world')"
    path.write_text(content)
    assert FileRepository()._read(path, path.name) == content


def test_read_file_safe_handles_missing_file():
    from pathlib import Path

    assert (
        FileRepository()._read(Path("does_not_exist.py"), "does_not_exist.py") is None
    )


def test_chunk_text_splits_correctly():
    text = "a" * 120
    chunks = list(chunk_text(text, max_length=50))
    assert [len(part) for _, _, part in chunks] == [50, 50, 20]
    assert [(start, end) for start, end, _ in chunks] == [(1, 1)] * 3
    assert "".join(part for _, _, part in chunks) == text


def test_chunk_text_ignores_empty_chunks():
    assert list(chunk_text(" " * 50, max_length=20)) == []


def test_chunk_text_uses_default_limit():
    chunks = list(chunk_text("x" * 1200))
    assert [len(part) for _, _, part in chunks] == [500, 500, 200]


def test_chunk_text_tracks_whole_lines_and_long_line_pieces():
    assert list(chunk_text("hi\nhello world\nyo\n", max_length=4)) == [
        (1, 1, "hi\n"),
        (2, 2, "hell"),
        (2, 2, "o wo"),
        (2, 2, "rld\n"),
        (3, 3, "yo\n"),
    ]
