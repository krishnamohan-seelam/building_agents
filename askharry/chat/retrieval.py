"""Read side of the Chroma collection."""

from langchain_chroma import Chroma
from langchain_core.documents import Document


class ChromaRetriever:
    def __init__(self, store: Chroma, top_k: int, search: str) -> None:
        search_kwargs = {"k": top_k}
        if search == "mmr":
            # MMR picks k from fetch_k candidates (default 20), so it needs more than k to choose from.
            search_kwargs["fetch_k"] = 4 * top_k
        self._retriever = store.as_retriever(search_type=search, search_kwargs=search_kwargs)

    def retrieve(self, query: str) -> list[Document]:
        return self._retriever.invoke(query)
