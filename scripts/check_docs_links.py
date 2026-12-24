"""Check repository-relative Markdown links and GitHub-style heading anchors."""

import re
import sys
from collections import Counter
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from markdown_it.token import Token

ROOT = Path(__file__).resolve().parents[1]
PARSER = MarkdownIt("commonmark").enable("table")


@cache
def tokens(path: Path) -> list[Token]:
    return PARSER.parse(path.read_text(encoding="utf-8"))


@cache
def heading_anchors(path: Path) -> set[str]:
    anchors: set[str] = set()
    repeats: Counter[str] = Counter()
    parsed = tokens(path)
    for index, token in enumerate(parsed):
        if token.type != "heading_open":
            continue
        heading = "".join(
            child.content
            for child in parsed[index + 1].children or []
            if child.type in {"text", "code_inline", "image"}
        )
        slug = re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-")
        candidate = slug
        while candidate in anchors:
            repeats[slug] += 1
            candidate = f"{slug}-{repeats[slug]}"
        anchors.add(candidate)
    return anchors


def local_links(path: Path) -> Iterator[tuple[int, str]]:
    for token in tokens(path):
        for child in token.children or []:
            if child.type not in {"link_open", "image"}:
                continue
            url = child.attrGet("href" if child.type == "link_open" else "src")
            if url:
                yield (token.map[0] + 1 if token.map else 1), url


def main() -> int:
    markdown = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")])
    failures = []
    for document in markdown:
        for line, link in local_links(document):
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (
                (document.parent / unquote(url.path)).resolve()
                if url.path
                else document
            )
            if (
                not target.is_relative_to(ROOT)
                or not target.exists()
                or (
                    url.fragment
                    and target.suffix == ".md"
                    and unquote(url.fragment) not in heading_anchors(target)
                )
            ):
                failures.append(
                    f"{document.relative_to(ROOT)}:{line}: invalid internal link {link}"
                )
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"Internal links checked in {len(markdown)} Markdown files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
