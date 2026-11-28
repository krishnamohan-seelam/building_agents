"""Embedding and chat model factories. Register a new function to add a provider."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from askharry.core.config import EmbeddingsConfig, LlmConfig
from askharry.core.registry import Registry

embedding_providers: Registry = Registry("embeddings provider")
chat_providers: Registry = Registry("llm provider")


@embedding_providers.register("openai")
def openai_embeddings(config: EmbeddingsConfig) -> Embeddings:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=config.model)


@chat_providers.register("openai")
def openai_chat(config: LlmConfig) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=config.model, temperature=config.temperature)


def build_embeddings(config: EmbeddingsConfig) -> Embeddings:
    return embedding_providers.get(config.provider)(config)


def build_chat_model(config: LlmConfig) -> BaseChatModel:
    return chat_providers.get(config.provider)(config)
