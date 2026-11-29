"""Write side of the Chroma collection."""

from typing import cast

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from askharry.core.metadata import ChunkMetadata


class ChromaWriter:
    def __init__(
        self, collection: str, persist_dir: str, embeddings: Embeddings, batch_size: int
    ) -> None:
        self._store = Chroma(
            collection_name=collection,
            persist_directory=persist_dir,
            embedding_function=embeddings,
        )
        self._batch_size = batch_size

    def add(self, chunks: list[Document]) -> int:
        for start in range(0, len(chunks), self._batch_size):
            batch = chunks[start : start + self._batch_size]
            ids = [cast(ChunkMetadata, c.metadata)["id"] for c in batch]
            self._store.add_documents(batch, ids=ids)
        return len(chunks)

    def reset(self) -> None:
        self._store.reset_collection()

    def count(self) -> int:
        return len(self._store.get(include=[])["ids"])
