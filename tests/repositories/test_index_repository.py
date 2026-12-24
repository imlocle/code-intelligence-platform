import json
import os
from pathlib import Path

import pytest

from src.models import EmbeddingIdentity, IndexedChunk, IndexSnapshot
from src.repositories.index_repository import IndexError, IndexRepository


@pytest.fixture
def snapshot(tmp_path):
    return IndexSnapshot(
        directory=str(tmp_path.resolve()),
        embedding=EmbeddingIdentity(
            provider="ollama", model="fixture", endpoint="http://localhost:11434"
        ),
        dimensions=2,
        index=[
            IndexedChunk(
                id="a" * 64,
                file="a.py",
                start_line=1,
                end_line=1,
                kind="module",
                content="print('hi')",
                embedding=[0.1, 0.2],
            ),
            IndexedChunk(
                id="b" * 64,
                file="b.py",
                start_line=2,
                end_line=3,
                kind="function",
                content="print('bye')",
                embedding=[0.3, 0.4],
            ),
        ],
    )


def test_save_and_load_valid_index(tmp_path, snapshot):
    index_file = tmp_path / "index.json"
    repo = IndexRepository(index_file)
    with repo.locked():
        repo.save(snapshot)
        assert repo.load(tmp_path, snapshot.embedding) == snapshot
    assert json.loads(index_file.read_text()) == snapshot.model_dump()
    if os.name == "posix":
        assert index_file.stat().st_mode & 0o077 == 0


def test_load_returns_none_for_missing_file(tmp_path, snapshot):
    repo = IndexRepository(tmp_path / "missing.json")
    assert repo.load(tmp_path, snapshot.embedding) is None


def test_save_creates_parent_directories(tmp_path, snapshot):
    index_file = tmp_path / "nested" / "deep" / "index.json"
    repo = IndexRepository(index_file)
    with repo.locked():
        repo.save(snapshot)
    assert json.loads(index_file.read_text()) == snapshot.model_dump()


def test_atomic_replace_preserves_old_index_on_failure(tmp_path, snapshot, mocker):
    index_file = tmp_path / "index.json"
    repo = IndexRepository(index_file)
    with repo.locked():
        repo.save(snapshot)
        original = index_file.read_bytes()
        mocker.patch(
            "src.repositories.index_repository.os.replace",
            side_effect=OSError("interrupted"),
        )
        with pytest.raises(OSError, match="interrupted"):
            repo.save(snapshot.model_copy(update={"directory": "/elsewhere"}))
    assert index_file.read_bytes() == original
    assert list(tmp_path.glob("*.tmp")) == []


def test_lock_rejects_concurrent_writer(tmp_path):
    path = tmp_path / "index.json"
    with IndexRepository(path).locked(), pytest.raises(IndexError, match="busy"):
        with IndexRepository(path).locked():
            pytest.fail("The second writer acquired the lock.")


def test_index_path_cannot_follow_symlink(tmp_path):
    path = tmp_path / "index.json"
    target = tmp_path / "other.json"
    target.write_text("keep")
    path.symlink_to(target)
    with pytest.raises(IndexError, match="regular file"):
        with IndexRepository(path).locked():
            pytest.fail("The symlink was accepted.")
    assert target.read_text() == "keep"


def test_cannot_overwrite_index_of_another_project(tmp_path, snapshot):
    path = tmp_path / "index.json"
    repo = IndexRepository(path)
    repo.save(snapshot)
    with pytest.raises(IndexError, match="different project"):
        repo.load(tmp_path / "other", snapshot.embedding, rebuild=True)
    assert json.loads(path.read_text())["directory"] == str(tmp_path)


def test_legacy_index_requires_explicit_rebuild(tmp_path, snapshot):
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"directory": str(tmp_path), "index": []}))
    repo = IndexRepository(path)
    with pytest.raises(IndexError, match="legacy.*--rebuild"):
        repo.load(tmp_path, snapshot.embedding)
    assert repo.load(tmp_path, snapshot.embedding, rebuild=True) is None


@pytest.mark.parametrize(
    "mode", ["invalid-json", "foreign-json", "bad-dimensions", "future-schema", "nan"]
)
def test_corruption_and_unknown_formats(tmp_path, snapshot, mode):
    path = tmp_path / "index.json"
    data = snapshot.model_dump()
    if mode == "bad-dimensions":
        data["dimensions"] = 3
    elif mode == "future-schema":
        data["schema_version"] = 99
    elif mode == "foreign-json":
        data = {"unrelated": True}
    elif mode == "nan":
        data["index"][0]["embedding"][0] = float("nan")
    path.write_text("{" if mode == "invalid-json" else json.dumps(data))
    repo = IndexRepository(path)
    with pytest.raises(IndexError):
        repo.load(tmp_path, snapshot.embedding)
    if mode in {"bad-dimensions", "nan"}:
        assert repo.load(tmp_path, snapshot.embedding, rebuild=True) is None
    else:
        with pytest.raises(IndexError):
            repo.load(tmp_path, snapshot.embedding, rebuild=True)
    assert path.exists()


def test_canonical_root_matches_relative_invocation(tmp_path, snapshot):
    repo = IndexRepository(tmp_path / "index.json")
    repo.save(snapshot)
    assert repo.load(Path(".").resolve(), snapshot.embedding) == snapshot
