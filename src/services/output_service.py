import unicodedata
from collections.abc import Sequence

from src.models import Chunk


def terminal_text(text: str) -> str:
    """Render provider and source text without terminal control sequences."""
    return "".join(
        char
        if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cf", "Cs"}
        else ascii(char)[1:-1]
        for char in text
    )


def format_sources(chunks: Sequence[Chunk], *, excerpts: bool = False) -> str:
    blocks = []
    for chunk in chunks:
        route_labels = ", ".join(
            f"{route.method} {route.path}" for route in chunk.routes
        )
        label = " | ".join(
            value for value in (chunk.citation, chunk.symbol, route_labels) if value
        )
        if excerpts:
            label = f"{label}\n{chunk.content.rstrip()}"
        blocks.append(label)
    return terminal_text(("\n\n" if excerpts else "\n").join(blocks))
