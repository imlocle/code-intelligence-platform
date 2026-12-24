import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout
from pydantic import ValidationError

from src.models import EmbeddingIdentity, IndexSnapshot
from src.utils.vectors import VectorError, unit_vector


class IndexError(RuntimeError):
    """The selected index cannot safely be used or replaced."""


class IndexRepository:
    def __init__(self, index_file: str | Path):
        self.index_file = Path(index_file).absolute()

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Serialize ownership checks and publication for cooperating CLI processes."""
        lock_path = self.index_file.with_name(self.index_file.name + ".lock")
        if self.index_file.suffix != ".json":
            raise IndexError(
                "Choose a .json index path with --index-file or INDEX_FILE."
            )
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        if lock_path.is_symlink():
            raise IndexError(
                "The index lock path is a symlink. Choose a different --index-file."
            )
        try:
            with FileLock(lock_path, timeout=0):
                if self.index_file.is_symlink() or (
                    self.index_file.exists() and not self.index_file.is_file()
                ):
                    raise IndexError(
                        "Choose an index path that is a regular file or does not exist."
                    )
                yield
        except Timeout:
            raise IndexError(
                "This index is busy. Wait for the other process or use another --index-file."
            ) from None

    def load(
        self, directory: Path, embedding: EmbeddingIdentity, *, rebuild: bool = False
    ) -> IndexSnapshot | None:
        try:
            data = json.loads(self.index_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (UnicodeError, ValueError, RecursionError):
            raise IndexError(
                "Cannot read index ownership. Move the corrupt file aside or choose another --index-file."
            ) from None

        if (
            not isinstance(data, dict)
            or "index" not in data
            or not isinstance(data.get("directory"), str)
        ):
            raise IndexError("Unrecognized index. Choose another --index-file.")
        if (
            not Path(data["directory"]).is_absolute()
            or Path(data["directory"]).resolve() != directory
        ):
            raise IndexError(
                "The index belongs to a different project. Choose another --index-file."
            )

        if "schema_version" not in data:
            if rebuild:
                return None
            raise IndexError(
                "The legacy index has no embedding metadata. Run again with --rebuild."
            )
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise IndexError("Unsupported index schema. Use a different --index-file.")
        if rebuild:
            return None

        try:
            snapshot = IndexSnapshot.model_validate(data)
            if snapshot.index:
                if snapshot.dimensions is None or snapshot.dimensions < 1:
                    raise VectorError("Missing vector dimensions.")
                ids = set()
                for entry in snapshot.index:
                    unit_vector(entry.embedding, snapshot.dimensions)
                    if entry.id in ids:
                        raise VectorError("Duplicate chunk IDs.")
                    ids.add(entry.id)
            elif snapshot.dimensions is not None:
                raise VectorError("Unexpected vector dimensions on an empty index.")
        except (ValidationError, VectorError):
            raise IndexError(
                "The saved index is corrupt. Run again with --rebuild."
            ) from None
        if snapshot.embedding != embedding:
            raise IndexError(
                "The saved embedding provider, model or endpoint has changed. "
                "Use --rebuild or select a separate --index-file."
            )
        return snapshot

    def save(self, snapshot: IndexSnapshot) -> None:
        """Publish a complete snapshot with one replace on the same filesystem."""
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.index_file.parent,
                prefix=f".{self.index_file.name}.",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary_path = Path(output.name)
                json.dump(
                    snapshot.model_dump(), output, ensure_ascii=True, allow_nan=False
                )
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_path, self.index_file)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
