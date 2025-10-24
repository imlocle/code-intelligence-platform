import pytest

from src.utils import helper


# Fixtures
@pytest.fixture(autouse=True)
def mock_settings(monkeypatch):
    """Automatically mock settings for all tests in this file."""

    class DummySettings:
        max_chunk_size = 50

    monkeypatch.setattr(helper, "settings", DummySettings)
    yield


# list_python_files
def test_list_python_files_finds_py_files(tmp_path):
    # Create a fake directory structure
    file1 = tmp_path / "a.py"
    file2 = tmp_path / "nested" / "b.py"
    file2.parent.mkdir(exist_ok=True)

    file1.write_text("print('a')")
    file2.write_text("print('b')")

    result = helper.list_python_files(str(tmp_path))
    assert str(file1) in result
    assert str(file2) in result
    assert all(f.endswith(".py") for f in result)


def test_list_python_files_invalid_directory():
    with pytest.raises(FileNotFoundError):
        helper.list_python_files("non_existent_dir")


# read_file_safe
def test_read_file_safe_reads_content(tmp_path):
    file = tmp_path / "test.py"
    content = "print('hello world')"
    file.write_text(content)

    result = helper.read_file_safe(str(file))
    assert result == content


def test_read_file_safe_handles_missing_file(capsys):
    result = helper.read_file_safe("does_not_exist.py")
    captured = capsys.readouterr()

    assert result == ""
    assert "Error: Reading: File:" in captured.out


# chunk_text
def test_chunk_text_splits_correctly():
    text = "a" * 120  # 120 characters
    chunks = helper.chunk_text(text, max_length=50)

    # Split into chunks with overlap
    assert len(chunks) >= 3
    assert all(isinstance(c, str) for c in chunks)


def test_chunk_text_ignores_empty_chunks():
    text = " " * 50
    chunks = helper.chunk_text(text, max_length=20)
    assert chunks == []


def test_chunk_text_uses_default_from_settings():
    text = "x" * 120
    chunks = helper.chunk_text(text)

    assert len(chunks) > 0
    assert all(len(c) <= 50 for c in chunks)
