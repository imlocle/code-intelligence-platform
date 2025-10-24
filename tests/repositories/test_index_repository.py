import pytest
import json
from pathlib import Path
from src.repositories.index_repository import IndexRepository
from src.config.settings import Settings


@pytest.fixture
def temp_dir(tmp_path):
    """Create a temporary directory."""
    return tmp_path


@pytest.fixture
def settings(temp_dir):
    """Provide a mock Settings instance with a test-specific index file."""
    return Settings(
        openai_api_key="mock-key",
        embedding_model="text-embedding-3-small",
        index_file=str(temp_dir / "index.json"),
        max_chunk_size=500,
        top_k=5,
    )


def test_save_and_load_valid_index(temp_dir, settings):
    """Should save a valid index to JSON and load it back correctly."""
    index_file = temp_dir / "index.json"
    repo = IndexRepository(index_file=str(index_file))
    directory = str(temp_dir.resolve())

    index_data = [
        {"file": "a.py", "content": "print('hi')", "embedding": [0.1, 0.2]},
        {"file": "b.py", "content": "print('bye')", "embedding": [0.3, 0.4]},
    ]

    repo.save(index_data, directory)
    assert index_file.exists()

    loaded = repo.load(directory)
    assert isinstance(loaded, list)
    assert loaded == index_data

    with index_file.open("r", encoding="utf-8") as f:
        saved_data = json.load(f)
    assert saved_data["directory"] == directory
    assert saved_data["index"] == index_data


def test_load_returns_none_for_missing_file(temp_dir, settings):
    """Should return empty list if index file does not exist."""
    index_file = temp_dir / "nonexistent.json"
    repo = IndexRepository(index_file=str(index_file))
    directory = str(temp_dir.resolve())

    result = repo.load(directory)
    assert result == []


def test_save_creates_parent_directories(tmp_path, settings):
    """Should create parent directories if they don't exist when saving."""
    nested_dir = tmp_path / "nested" / "deep"
    index_file = nested_dir / "index.json"
    directory = str(tmp_path.resolve())

    repo = IndexRepository(index_file=str(index_file))
    index_data = [{"file": "x.py", "content": "data", "embedding": [1, 2, 3]}]

    repo.save(index_data, directory)
    assert index_file.exists()
    loaded = json.loads(index_file.read_text())
    assert loaded["directory"] == directory
    assert loaded["index"] == index_data
