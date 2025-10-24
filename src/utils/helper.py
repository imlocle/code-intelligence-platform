import ast
from pathlib import Path
from typing import List, Dict, Any
from src.config.settings import settings


def read_file_safe(file_path: str) -> str:
    """Read a file's contents safely, handling encoding and access errors."""
    try:
        with Path(file_path).open("r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"Error: Reading: File: {file_path}: {e}")
        return ""


def chunk_text(text: str, max_length: int = None) -> List[str]:
    """Break text into smaller chunks for embeddings."""
    max_length = max_length or settings.max_chunk_size
    chunks = []
    overlap = max_length // 10  # 10% overlap
    for i in range(0, len(text), max_length - overlap):
        chunk = text[i : i + max_length]
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def parse_fastapi_routes(file_path: str) -> List[Dict[str, Any]]:
    """Parse FastAPI route definitions from a Python file using AST."""
    content = read_file_safe(file_path)
    if not content:
        return []

    try:
        tree = ast.parse(content, filename=file_path)
        routes = []

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for decorator in node.decorator_list:
                    if isinstance(decorator, ast.Call) and isinstance(
                        decorator.func, ast.Attribute
                    ):
                        method = decorator.func.attr
                        if method in ("get", "post", "put", "delete") and isinstance(
                            decorator.func.value, ast.Name
                        ):
                            if decorator.func.value.id in ("app", "router"):
                                path = (
                                    decorator.args[0].s if decorator.args else "Unknown"
                                )
                                routes.append(
                                    {
                                        "file": str(file_path),
                                        "route_path": path,
                                        "method": method.upper(),
                                        "function": node.name,
                                        "code": ast.unparse(node),
                                    }
                                )
        return routes
    except (SyntaxError, ValueError) as e:
        print(f"Failed to parse {file_path}: {e}")
        return []
