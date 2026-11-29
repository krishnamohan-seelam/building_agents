"""Small interfaces, each shaped by the code that uses it."""

from pathlib import Path
from typing import Protocol

from langchain_core.documents import Document


class UnreadableBookError(Exception):
    """A loader could not open a file as a PDF."""


class DocumentLoader(Protocol):
    dropped_pages: int  # pages dropped by the most recent load()

    def load(self, path: Path) -> list[Document]: ...


class Cleaner(Protocol):
    def clean(self, docs: list[Document]) -> list[Document]: ...


class Chunker(Protocol):
    def split(self, docs: list[Document]) -> list[Document]: ...


class VectorStoreWriter(Protocol):
    def add(self, chunks: list[Document]) -> int: ...

    def reset(self) -> None: ...

    def count(self) -> int: ...


class Retriever(Protocol):
    def retrieve(self, query: str) -> list[Document]: ...


class AnswerGenerator(Protocol):
    def generate(self, question: str, context: list[Document]) -> str: ...
