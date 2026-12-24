import ast
import json
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Literal

from src.models import Chunk, Route

Kind = Literal["module", "class", "function", "async_function", "route", "raw"]
Definition = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
_HTTP_METHODS = {"get", "post", "put", "patch", "delete", "options", "head", "trace"}


@dataclass
class Scope:
    start: int
    end: int
    kind: Kind
    symbol: str
    routes: list[Route] = field(default_factory=list)


def _routers(tree: ast.Module) -> set[str]:
    constructors: set[str] = set()
    modules: set[str] = set()
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "fastapi"
            and node.level == 0
        ):
            constructors.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name in {"FastAPI", "APIRouter"}
            )
        if isinstance(node, ast.Import):
            modules.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "fastapi"
            )
    routers = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if not isinstance(node.value, ast.Call):
            continue
        factory = node.value.func
        if (isinstance(factory, ast.Name) and factory.id in constructors) or (
            isinstance(factory, ast.Attribute)
            and isinstance(factory.value, ast.Name)
            and factory.value.id in modules
            and factory.attr in {"FastAPI", "APIRouter"}
        ):
            routers.update(
                target.id for target in targets if isinstance(target, ast.Name)
            )
    return routers


def _routes(
    node: ast.FunctionDef | ast.AsyncFunctionDef, routers: set[str]
) -> list[Route]:
    routes = []
    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Call) or not isinstance(
            decorator.func, ast.Attribute
        ):
            continue
        receiver = decorator.func.value
        if not isinstance(receiver, ast.Name) or receiver.id not in routers:
            continue
        path = (
            decorator.args[0]
            if decorator.args
            else next(
                (
                    argument.value
                    for argument in decorator.keywords
                    if argument.arg == "path"
                ),
                None,
            )
        )
        route_path = (
            path.value
            if isinstance(path, ast.Constant) and isinstance(path.value, str)
            else "<dynamic>"
        )
        method = decorator.func.attr
        if method in _HTTP_METHODS | {"websocket"}:
            routes.append(Route(method=method.upper(), path=route_path))
        elif method == "api_route":
            methods = next(
                (
                    argument.value
                    for argument in decorator.keywords
                    if argument.arg == "methods"
                ),
                None,
            )
            if methods is None:
                routes.append(Route(method="GET", path=route_path))
            elif isinstance(methods, (ast.List, ast.Tuple, ast.Set)):
                routes.extend(
                    Route(method=item.value.upper(), path=route_path)
                    for item in methods.elts
                    if isinstance(item, ast.Constant) and isinstance(item.value, str)
                )
            else:
                routes.append(Route(method="API_ROUTE", path=route_path))
    return routes


class _ScopeVisitor(ast.NodeVisitor):
    def __init__(self, routers: set[str]):
        self.routers = routers
        self.scopes: list[Scope] = []
        self.parents: list[str] = []

    def _visit_definition(self, node: Definition) -> None:
        if isinstance(node, ast.ClassDef):
            routes = []
            kind: Kind = "class"
        else:
            routes = _routes(node, self.routers)
            kind = (
                "async_function"
                if isinstance(node, ast.AsyncFunctionDef)
                else "function"
            )
            if routes:
                kind = "route"
        self.parents.append(node.name)
        start = min(
            [node.lineno, *(decorator.lineno for decorator in node.decorator_list)]
        )
        self.scopes.append(
            Scope(
                start,
                node.end_lineno or node.lineno,
                kind,
                ".".join(self.parents),
                routes,
            )
        )
        self.generic_visit(node)
        self.parents.pop()

    visit_ClassDef = _visit_definition
    visit_FunctionDef = _visit_definition
    visit_AsyncFunctionDef = _visit_definition


def _scope_segments(
    scopes: list[Scope], line_count: int
) -> Iterator[tuple[int, int, Scope]]:
    """Partition source by the deepest definition active on each line."""
    starts: dict[int, list[int]] = defaultdict(list)
    ends: dict[int, list[int]] = defaultdict(list)
    for index, scope in enumerate(scopes):
        starts[scope.start].append(index)
        ends[scope.end + 1].append(index)

    active: set[int] = set()
    boundaries = sorted(starts.keys() | ends.keys() | {line_count + 1})
    for start, following in zip(boundaries, boundaries[1:]):
        active.difference_update(ends[start])
        active.update(starts[start])
        yield start, following - 1, scopes[max(active)]


def chunk_text(text: str, max_length: int = 500) -> Iterator[tuple[int, int, str]]:
    """Pack whole lines when they fit and split oversized lines without losing attribution."""
    if max_length < 1:
        raise ValueError("max_length must be positive.")
    pending = ""
    first_line = 1
    # Python source uses LF after text-mode newline normalization.
    lines = text.split("\n")
    for line_no, line in enumerate(lines, 1):
        if line_no < len(lines):
            line += "\n"
        if pending and len(pending) + len(line) > max_length:
            if pending.strip():
                yield first_line, line_no - 1, pending
            pending = ""
        if not pending:
            first_line = line_no
        if len(line) > max_length:
            for offset in range(0, len(line), max_length):
                piece = line[offset : offset + max_length]
                if piece.strip():
                    yield line_no, line_no, piece
        elif line:
            pending += line
    if pending.strip():
        last_line = len(lines) - int(lines[-1] == "")
        yield first_line, last_line, pending


def python_chunks(text: str, file: str, limit: int) -> Iterator[Chunk]:
    lines = text.split("\n")
    lines = [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    if not lines:
        return
    scopes = [Scope(1, len(lines), "module", "")]
    try:
        tree = ast.parse(text, filename=file)
        visitor = _ScopeVisitor(_routers(tree))
        visitor.visit(tree)
        scopes.extend(visitor.scopes)
    except (SyntaxError, ValueError, RecursionError):
        print(
            f"Warning: {ascii(file)} could not be parsed. Indexing its text without AST metadata.",
            file=sys.stderr,
        )
        scopes[0].kind = "raw"

    for start, end, scope in _scope_segments(scopes, len(lines)):
        segment = "".join(lines[start - 1 : end])
        for ordinal, (first, last, content) in enumerate(chunk_text(segment, limit)):
            start_line = start + first - 1
            end_line = start + last - 1
            identity = json.dumps(
                [file, start_line, end_line, ordinal, content]
            ).encode()
            yield Chunk(
                id=sha256(identity).hexdigest(),
                file=file,
                start_line=start_line,
                end_line=end_line,
                content=content,
                kind=scope.kind,
                symbol=scope.symbol,
                routes=scope.routes,
            )
