"""Validated configuration. Secrets are never part of it; they come from the environment."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "askharry" / "config.yaml"


class _Section(BaseModel):
    # hide_input_in_errors: a key pasted into the config must not be echoed back
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class PathsConfig(_Section):
    books_dir: Path = Field(strict=False)
    chroma_dir: Path = Field(strict=False)

    @field_validator("books_dir", "chroma_dir")
    @classmethod
    def resolve_from_repo_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else REPO_ROOT / value


class IngestConfig(_Section):
    loader: str
    min_page_chars: int = Field(ge=0)
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    batch_size: int = Field(gt=0)

    @model_validator(mode="after")
    def overlap_below_size(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class VectorStoreConfig(_Section):
    collection: str


class EmbeddingsConfig(_Section):
    provider: str
    model: str


class LlmConfig(_Section):
    provider: str
    model: str
    temperature: float = Field(ge=0)


class RetrievalConfig(_Section):
    top_k: int = Field(gt=0)
    search: Literal["similarity", "mmr"]


class PromptsConfig(_Section):
    system: str


class AppConfig(_Section):
    paths: PathsConfig
    ingest: IngestConfig
    vectorstore: VectorStoreConfig
    embeddings: EmbeddingsConfig
    llm: LlmConfig
    retrieval: RetrievalConfig
    prompts: PromptsConfig


def load_config(path: Path | str = DEFAULT_CONFIG) -> AppConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return AppConfig.model_validate(data)
