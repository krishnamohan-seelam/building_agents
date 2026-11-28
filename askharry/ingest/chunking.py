"""Splits each page on its own, so every chunk cites exactly one page."""

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class RecursiveChunker:
    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    def split(self, docs: list[Document]) -> list[Document]:
        chunks = []
        for doc in docs:
            for index, text in enumerate(self._splitter.split_text(doc.page_content)):
                key = f"{doc.metadata['source']}|{doc.metadata['page']}|{index}"
                metadata = {
                    **doc.metadata,
                    "chunk_index": index,
                    "id": hashlib.sha1(key.encode()).hexdigest(),
                }
                chunks.append(Document(page_content=text, metadata=metadata))
        return chunks
