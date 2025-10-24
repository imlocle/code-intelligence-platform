import json
from pathlib import Path
from typing import List, Dict, Any, Set
from tqdm import tqdm
from src.config.settings import settings
from src.utils.helper import read_file_safe, chunk_text, parse_fastapi_routes


class FileRepository:
    """Handles reading codebase files and producing text chunks with routes.

    Scans Python files in a directory, splits their contents into chunks,
    and parses FastAPI routes for embedding by IndexService.
    """

    def __init__(self, max_chunk_size: int = None, skip_dirs: List[str] = None):
        self.max_chunk_size = max_chunk_size or settings.max_chunk_size
        self.skip_dirs: Set[str] = set(skip_dirs or settings.skip_dirs)
        self.state = self._load_state()

    def _load_state(self) -> Dict[str, Any]:
        """Load previous indexing state if it exists."""
        state_path = Path(settings.state_file)
        if state_path.exists():
            try:
                with open(state_path, "r") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_state(self, directory: str, processed_files: List[str]):
        """Save current indexing progress to disk."""
        state = {
            "directory": str(Path(directory).resolve()),
            "processed_files": processed_files,
        }
        with open(settings.state_file, "w") as f:
            json.dump(state, f, indent=2)

    def _clear_state(self):
        """Delete state file after finishing indexing."""
        state_path = Path(settings.state_file)
        if state_path.exists():
            state_path.unlink()

    def _should_skip(self, file_path: Path) -> bool:
        """Check if a file is inside a skipped directory."""
        parts = set(file_path.parts)
        return (
            not file_path.is_file()
            or not file_path.suffix == ".py"
            or bool(parts & self.skip_dirs)
        )

    def get_code_chunks(
        self, directory: str, resume: bool = True
    ) -> List[Dict[str, Any]]:
        """Walk through the codebase, read .py files, chunk contents, and parse routes."""
        try:
            dir_path = Path(directory).resolve()
            if not dir_path.is_dir():
                raise FileNotFoundError(f"Error: Directory: Not Found: {directory}")

            processed_files = []
            if resume and self.state.get("directory") == str(dir_path):
                processed_files = self.state.get("processed_files", [])
                if processed_files:
                    print(
                        f"Resuming indexing from last session. {len(processed_files)} files already processed."
                    )
            else:
                print("Starting fresh indexing session.")
                self._clear_state()

            chunks = []
            python_files = [
                p for p in dir_path.rglob("*.py") if not self._should_skip(p)
            ]

            for file in tqdm(python_files, desc="Processing Files"):
                if str(file) in processed_files:
                    print(f"Skipping: {file}")
                    continue
                try:
                    content = read_file_safe(str(file))
                    if content:
                        # Add raw text
                        for chunk in chunk_text(content, self.max_chunk_size):
                            chunks.append(
                                {
                                    "file": str(file),
                                    "content": chunk,
                                    "type": "raw",
                                }
                            )
                        # Add parsed FastAPI routes
                        routes = parse_fastapi_routes(str(file))
                        for route in routes:
                            chunks.append(
                                {
                                    "file": route["file"],
                                    "content": f"Route: {route['method']} {route['route_path']}\nFunction: {route['function']}\nCode:\n{route['code']}",
                                    "type": "route",
                                }
                            )

                    processed_files.append(str(file))
                    self._save_state(directory, processed_files)

                except Exception as e:
                    print(f"Error: File: {file}: {e}")
                    continue

            self._clear_state()
            print("Indexing complete. State cleared.")
            return chunks
        except Exception as e:
            raise Exception(f"Error: Codebase: {e}")
