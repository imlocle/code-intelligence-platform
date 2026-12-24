import math


class VectorError(ValueError):
    """An embedding cannot be used for cosine similarity."""


def unit_vector(vector: object, dimensions: int | None = None) -> list[float]:
    if not isinstance(vector, list) or not vector:
        raise VectorError("Expected a nonempty embedding vector.")
    if dimensions is not None and len(vector) != dimensions:
        raise VectorError(
            f"Embedding dimension changed from {dimensions} to {len(vector)}."
        )
    for value in vector:
        try:
            valid = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            valid = False
        if not valid:
            raise VectorError("Embedding values must be finite numbers.")

    scale = max(abs(value) for value in vector)
    if not scale:
        raise VectorError("Cannot use a zero embedding vector.")
    scaled = [value / scale for value in vector]
    norm = math.sqrt(math.fsum(value * value for value in scaled))
    return [value / norm for value in scaled]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    return math.fsum(
        a * b
        for a, b in zip(unit_vector(left), unit_vector(right, len(left)), strict=True)
    )
