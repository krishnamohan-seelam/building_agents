"""Composition root for chat: the only chat module that picks concrete classes."""

import chromadb
from langchain_chroma import Chroma

from askharry.chat.generation import LlmAnswerGenerator
from askharry.chat.graph import build_graph
from askharry.chat.retrieval import ChromaRetriever
from askharry.core.config import AppConfig
from askharry.core.providers import build_chat_model, build_embeddings


class StoreNotReadyError(Exception):
    def __init__(self) -> None:
        super().__init__("The book index is missing or empty: run `python -m askharry.ingest` first.")


def _has_chunks(config: AppConfig) -> bool:
    directory = config.paths.chroma_dir
    if not directory.exists():  # opening a client would create it
        return False
    client = chromadb.PersistentClient(path=str(directory))
    name = config.vectorstore.collection
    existing = [getattr(c, "name", c) for c in client.list_collections()]
    return name in existing and client.get_collection(name).count() > 0


def build_retriever(config: AppConfig) -> ChromaRetriever:
    if not _has_chunks(config):
        raise StoreNotReadyError()
    store = Chroma(
        collection_name=config.vectorstore.collection,
        persist_directory=str(config.paths.chroma_dir),
        embedding_function=build_embeddings(config.embeddings),
    )
    return ChromaRetriever(store, config.retrieval.top_k, config.retrieval.search)


def build_app(config: AppConfig):
    retriever = build_retriever(config)  # first, so a missing index is reported before anything else
    generator = LlmAnswerGenerator(build_chat_model(config.llm), config.prompts.system)
    return build_graph(retriever, generator)
