"""Text normalisation, so quotes typed in a question match the book text."""

import re

from langchain_core.documents import Document

_PUNCTUATION = str.maketrans(
    {"“": '"', "”": '"', "‘": "'", "’": "'", "…": "..."}
)
# Group 1 is the hyphen: an ordinary one belongs to the word ("black-haired"), so it stays.
_HYPHEN_BREAK = re.compile(r"(?<=\w)([-\u00ad])[ \t]*\n[ \t]*(?=[a-z])")


def _collapse(match: re.Match) -> str:
    newlines = match.group().count("\n")
    return "\n\n" if newlines > 1 else "\n" if newlines else " "


class TextCleaner:
    def clean(self, docs: list[Document]) -> list[Document]:
        return [
            Document(page_content=self._clean_text(d.page_content), metadata=dict(d.metadata))
            for d in docs
        ]

    def _clean_text(self, text: str) -> str:
        text = _HYPHEN_BREAK.sub(r"\1", text.translate(_PUNCTUATION)).replace("\u00ad", "")
        return re.sub(r"\s+", _collapse, text).strip()
