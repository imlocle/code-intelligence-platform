from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Route(BaseModel):
    method: str
    path: str


class Chunk(BaseModel):
    """A bounded excerpt of source, with its original location."""

    model_config = ConfigDict(strict=True, extra="forbid")

    id: str = Field(pattern=r"^[0-9a-f]{64}$")
    file: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    content: str = Field(min_length=1)
    kind: Literal["module", "class", "function", "async_function", "route", "raw"]
    symbol: str = ""
    routes: list[Route] = Field(default_factory=list)

    @field_validator("file")
    @classmethod
    def relative_source_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
            raise ValueError("expected a project-relative Python path")
        return value

    @model_validator(mode="after")
    def line_range(self) -> "Chunk":
        if self.end_line < self.start_line:
            raise ValueError("invalid source line range")
        return self

    @property
    def citation(self) -> str:
        return f"{self.file}:{self.start_line}-{self.end_line}"


class IndexedChunk(Chunk):
    embedding: list[float]


class EmbeddingIdentity(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    provider: str
    model: str
    endpoint: str


class IndexSnapshot(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: Literal[1] = 1
    directory: str
    embedding: EmbeddingIdentity
    dimensions: int | None
    index: list[IndexedChunk]
