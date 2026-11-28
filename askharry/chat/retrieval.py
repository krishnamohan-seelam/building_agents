"""Read side of the Chroma collection."""

from langchain_chroma import Chroma
from langchain_core.documents import Document


class ChromaRetriever:
    def __init__(self, store: Chroma, top_k: int, search: str) -> None:
        self._retriever = store.as_retriever(search_type=search, search_kwargs={"k": top_k})

    def retrieve(self, query: str) -> list[Document]:
        return self._retriever.invoke(query)
