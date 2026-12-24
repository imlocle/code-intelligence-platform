from pathlib import Path

import pytest

from src.repositories.file_repository import FileRepository


def test_get_code_chunks_reads_and_chunks(tmp_path):
    first = "print('hello world')" * 5
    second = "print('another')" * 3
    (tmp_path / "a.py").write_text(first)
    (tmp_path / "b.py").write_text(second)
    repo = FileRepository(max_chunk_size=10)
    chunks = list(repo.get_code_chunks(tmp_path))

    assert len(chunks) == 15
    assert all(
        1 <= len(chunk.content) <= 10 and chunk.start_line == chunk.end_line == 1
        for chunk in chunks
    )
    assert "".join(chunk.content for chunk in chunks if chunk.file == "a.py") == first
    assert "".join(chunk.content for chunk in chunks if chunk.file == "b.py") == second
    assert chunks == list(repo.get_code_chunks(tmp_path))
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_get_code_chunks_invalid_directory():
    with pytest.raises(FileNotFoundError, match="Project directory does not exist"):
        list(FileRepository().get_code_chunks("not_a_real_dir"))


def test_get_code_chunks_handles_file_read_error(tmp_path, mocker, capsys):
    file = tmp_path / "bad.py"
    file.write_text("print('bad')")
    real_open = Path.open

    def fail_for_source(self, *args, **kwargs):
        if self == file:
            raise PermissionError("denied")
        return real_open(self, *args, **kwargs)

    mocker.patch.object(Path, "open", fail_for_source)
    assert list(FileRepository().get_code_chunks(tmp_path)) == []
    assert "skipped 'bad.py'" in capsys.readouterr().err


def test_get_code_chunks_surfaces_unexpected_error(tmp_path, mocker):
    mocker.patch.object(
        FileRepository, "list_python_files", side_effect=RuntimeError("boom")
    )
    with pytest.raises(RuntimeError, match="boom"):
        list(FileRepository().get_code_chunks(tmp_path))


def test_ast_metadata_routes_and_module_docstrings(tmp_path):
    text = (
        '"""Application docs."""\n'
        "import fastapi as api\n"
        "from fastapi import APIRouter as Router\n"
        "application = api.FastAPI()\n"
        "resource: Router = Router()\n"
        "\n"
        '@application.get("/")\n'
        '@resource.api_route(path="/items", methods=["PATCH", "HEAD"])\n'
        "async def entries():\n"
        "    return []\n"
        "\n"
        "class Catalog:\n"
        "    def find(self):\n"
        "        return 1\n"
        "\n"
        "@resource.websocket(path=SOCKET_PATH)\n"
        "async def feed():\n"
        "    pass\n"
    )
    (tmp_path / "app.py").write_text(text)
    chunks = list(FileRepository().get_code_chunks(tmp_path))
    assert chunks[0].kind == "module" and '"""Application docs."""' in chunks[0].content
    routes = {chunk.symbol: chunk for chunk in chunks if chunk.kind == "route"}
    assert routes["entries"].citation == "app.py:7-10"
    assert [(route.method, route.path) for route in routes["entries"].routes] == [
        ("GET", "/"),
        ("PATCH", "/items"),
        ("HEAD", "/items"),
    ]
    assert routes["feed"].routes[0].path == "<dynamic>"
    assert any(chunk.kind == "class" and chunk.symbol == "Catalog" for chunk in chunks)
    assert any(
        chunk.kind == "function" and chunk.symbol == "Catalog.find" for chunk in chunks
    )


def test_source_encoding_syntax_size_and_empty_files(tmp_path, capsys):
    (tmp_path / "latin.py").write_bytes(b"# coding: latin-1\ncaf\xe9 = True\n")
    (tmp_path / "weird.py").write_bytes(b"# coding: invented-encoding\n")
    (tmp_path / "invalid.py").write_text("def oops(:\n")
    (tmp_path / "large.py").write_text("#" * 200)
    (tmp_path / "binary.py").write_bytes(b"binary\x00")
    (tmp_path / "empty.py").touch()
    chunks = {
        chunk.file: chunk
        for chunk in FileRepository(max_file_bytes=64).get_code_chunks(tmp_path)
    }
    assert set(chunks) == {"invalid.py", "latin.py"}
    assert chunks["invalid.py"].kind == "raw"
    assert "café" in chunks["latin.py"].content
    warnings = capsys.readouterr().err
    assert all(
        name in warnings for name in ("invalid.py", "weird.py", "large.py", "binary.py")
    )


def test_exclusions_gitignore_nested_custom_and_symlinks(tmp_path):
    root = tmp_path / "project"
    files = [
        ".env",
        ".env.dev.py",
        ".git/hook.py",
        ".venv/module.py",
        "node_modules/widget.py",
        "nested/custom-venv/pyvenv.cfg",
        "nested/custom-venv/hidden.py",
        "secret_config.py",
        "credentials/data.py",
        "private_key_dev.py",
        "server.pem",
        "generated_pb2.py",
        "dist/copied.py",
        ".code_index.json",
        "nested/__pycache__/junk.py",
        "root_hidden.py",
        "nested/keep_hidden.py",
        "nested/local_hidden.py",
        "custom/drop.py",
        "skip_dir/skip.py",
        "public.py",
    ]
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value = 1\n")
    (root / ".gitignore").write_text(
        "*_hidden.py\n!nested/keep_hidden.py\n!secret_config.py\n"
    )
    (root / "nested/.gitignore").write_text("local*.py\n")
    outside = tmp_path / "outside.py"
    outside.touch()
    (root / "linked.py").symlink_to(outside)
    (root / "linked_dir").symlink_to(tmp_path, target_is_directory=True)
    repo = FileRepository(exclude_patterns=["custom/"], skip_dirs=["skip_dir"])
    assert [chunk.file for chunk in repo.get_code_chunks(root)] == [
        "nested/keep_hidden.py",
        "public.py",
    ]
