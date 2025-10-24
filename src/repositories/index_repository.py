import json
from pathlib import Path
from typing import List, Dict, Any
from src.config.settings import settings


class IndexRepository:
    """Handles saving and loading the index of code chunks and embeddings."""

    def __init__(self, index_file: str = None):
        self.index_file = Path(index_file or settings.index_file)

    def load(self, directory: str) -> List[Dict[str, Any]]:
        """Load index from file, validating directory match."""
        if not self.index_file.exists():
            return []
        try:
            with self.index_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("directory") != directory:
                return []
            index = data.get("index", [])
            for item in index:
                if not all(key in item for key in ["file", "content", "embedding"]):
                    return []
            return index
        except Exception as e:
            print(f"Error: Index: Load: Failed: {self.index_file}: {e}")
            return []

    def save(self, index: List[Dict[str, Any]], directory: str) -> None:
        """Save index to file with directory metadata."""
        data = {"directory": directory, "index": index}
        try:
            self.index_file.parent.mkdir(parents=True, exist_ok=True)
            with self.index_file.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            raise Exception(f"Error: Index: Save: Failed: {self.index_file}: {e}")
