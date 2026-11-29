"""Turns a question and retrieved chunks into a cited answer."""

import re
from typing import cast

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from askharry.core.metadata import PageMetadata


def source_label(metadata: PageMetadata) -> str:
    chapter = metadata.get("chapter", "")
    number = re.match(r"Chapter (\d+)", chapter)
    parts = [
        metadata["book"],
        f"ch. {number.group(1)}" if number else chapter,
        f"p. {metadata['page']}",
    ]
    return f"[{', '.join(p for p in parts if p)}]"


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"{source_label(cast(PageMetadata, d.metadata))}\n{d.page_content}" for d in docs
    )


class LlmAnswerGenerator:
    def __init__(self, model: BaseChatModel, system_prompt: str) -> None:
        self._model = model
        self._system_prompt = system_prompt

    def build_messages(self, question: str, context: list[Document]) -> list[BaseMessage]:
        # Messages, not a template: braces in book text or the prompt stay literal.
        return [
            SystemMessage(self._system_prompt),
            HumanMessage(f"Context:\n{format_context(context)}\n\nQuestion: {question}"),
        ]

    def generate(self, question: str, context: list[Document]) -> str:
        return str(self._model.invoke(self.build_messages(question, context)).content)
