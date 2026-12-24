from hashlib import blake2b

from src.utils.terms import terms


class OfflineEmbedder:
    """A deterministic bag-of-words fixture for local retrieval demos."""

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * 512
        vector[0] = 1.0
        for term in terms(text):
            bucket = int.from_bytes(blake2b(term.encode(), digest_size=4).digest())
            vector[1 + bucket % (len(vector) - 1)] += 1
        return vector
