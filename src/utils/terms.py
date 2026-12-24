import re

_WORDS = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_STOP_WORDS = frozenset(
    "a an and are as at be by can code def does for from how if in into is it of on "
    "or return service the this to was what when where which who with".split()
)


def terms(text: str) -> set[str]:
    """Include full identifiers and their underscore-separated parts."""
    identifiers = set(_WORDS.findall(text.lower()))
    parts = {
        part for identifier in identifiers for part in identifier.split("_") if part
    }
    return (identifiers | parts) - _STOP_WORDS
