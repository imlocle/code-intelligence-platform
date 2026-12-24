import fnmatch
import io
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path

from pathspec import GitIgnoreSpec

from src.models import Chunk
from src.repositories.python_chunks import python_chunks

_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    ".tox",
    ".nox",
    "__pycache__",
    "__pypackages__",
    "site-packages",
    "node_modules",
    "build",
    "dist",
    "target",
    "htmlcov",
    "wheels",
    "secrets",
    "credentials",
    "embeddings",
}
_SENSITIVE = (
    ".env*",
    "*secret*.py",
    "*credential*.py",
    "*password*.py",
    "private_key*.py",
    "local_settings.py",
    "*.generated.py",
    "*_pb2.py",
    "*_pb2_grpc.py",
    ".code_index*",
    "id_rsa*",
    "id_ed25519*",
)


class FileRepository:
    def __init__(
        self,
        max_chunk_size: int = 500,
        skip_dirs: list[str] | None = None,
        exclude_patterns: list[str] | None = None,
        max_file_bytes: int = 1_048_576,
    ):
        self.max_chunk_size = max_chunk_size
        self.skip_dirs = _SKIP_DIRS | {name.lower() for name in skip_dirs or []}
        self.exclusions = GitIgnoreSpec.from_lines(exclude_patterns or [])
        self.max_file_bytes = max_file_bytes

    def list_python_files(self, directory: str | Path) -> Iterator[Path]:
        root = Path(directory).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Project directory does not exist: {root}")

        def visit(
            parent: Path, specs: tuple[tuple[Path, GitIgnoreSpec], ...]
        ) -> Iterator[Path]:
            ignore_file = parent / ".gitignore"
            if not ignore_file.is_symlink() and ignore_file.is_file():
                try:
                    with ignore_file.open(encoding="utf-8") as source:
                        text = source.read(1_048_577)
                    if len(text) > 1_048_576:
                        raise ValueError("ignore file is too large")
                    specs = (
                        *specs,
                        (parent, GitIgnoreSpec.from_lines(text.splitlines())),
                    )
                except (OSError, UnicodeError, ValueError):
                    raise ValueError(
                        f"Cannot read ignore rules in {ascii(ignore_file.relative_to(root).as_posix())}."
                    ) from None
            for path in sorted(parent.iterdir()):
                if path.is_symlink():
                    continue
                name = path.name.lower()
                if any(fnmatch.fnmatchcase(name, pattern) for pattern in _SENSITIVE):
                    continue
                is_dir = path.is_dir()
                if is_dir and (
                    name in self.skip_dirs or (path / "pyvenv.cfg").is_file()
                ):
                    continue
                if not is_dir and (path.suffix != ".py" or not path.is_file()):
                    continue
                suffix = "/" if is_dir else ""
                if self.exclusions.match_file(
                    path.relative_to(root).as_posix() + suffix
                ):
                    continue
                for base, spec in reversed(specs):
                    ignored = spec.check_file(
                        path.relative_to(base).as_posix() + suffix
                    ).include
                    if ignored is not None:
                        break
                else:
                    ignored = False
                if ignored:
                    continue
                if is_dir:
                    yield from visit(path, specs)
                else:
                    yield path

        yield from visit(root, ())

    def _read(self, file: Path, relative: str) -> str | None:
        try:
            # Check file type again before reading. The scanner never resolves child symlinks.
            if file.is_symlink() or not file.is_file():
                return None
            with file.open("rb") as source:
                data = source.read(self.max_file_bytes + 1)
            if len(data) > self.max_file_bytes:
                raise ValueError("file exceeds MAX_FILE_BYTES")
            encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
            text = data.decode(encoding)
            if "\0" in text:
                raise ValueError("binary data")
            return text.replace("\r\n", "\n").replace("\r", "\n")
        except (OSError, SyntaxError, ValueError, LookupError) as error:
            # Avoid printing source bytes or a codec error containing their contents.
            reason = (
                str(error)
                if type(error) is ValueError
                else "unreadable file or unsupported source encoding"
            )
            print(f"Warning: skipped {ascii(relative)} ({reason}).", file=sys.stderr)
            return None

    def get_code_chunks(self, directory: str | Path) -> Iterator[Chunk]:
        root = Path(directory).resolve()
        for file in self.list_python_files(root):
            relative = file.relative_to(root).as_posix()
            text = self._read(file, relative)
            if text:
                yield from python_chunks(text, relative, self.max_chunk_size)
