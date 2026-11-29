"""PDF loaders. Both label pages from the PDF bookmarks and differ only in text extraction."""

import logging
from pathlib import Path
from typing import Callable

import pymupdf
from langchain_core.documents import Document

from askharry.core.metadata import BookLabels, PageMetadata
from askharry.core.protocols import UnreadableBookError
from askharry.core.registry import Registry

logger = logging.getLogger(__name__)
loaders: Registry = Registry("loader")

BOOK_PREFIX = "Harry Potter and the"


class TocPageLabeler:
    """Maps a 1-based PDF page to its book and chapter using the bookmarks."""

    def __init__(self, toc: list[list], fallback_title: str) -> None:
        self._fallback = fallback_title
        self.has_books = any(
            level == 1 and title.startswith(BOOK_PREFIX) for level, title, *_ in toc
        )
        self._labels: list[tuple[int, BookLabels | None]] = []  # start page; None: outside a book
        book, book_no = "", 0
        for level, title, page, *_ in toc:
            if level == 1:
                if title.startswith(BOOK_PREFIX):
                    book_no += 1
                    book = title
                else:
                    book = ""
                labels = BookLabels(book=book, book_no=book_no, chapter="") if book else None
                self._labels.append((page, labels))
            elif level == 2 and book:
                labels = BookLabels(book=book, book_no=book_no, chapter=title)
                self._labels.append((page, labels))

    def label(self, page: int) -> BookLabels | None:
        """Return the page's labels, or None when it is outside every book."""
        if not self.has_books:  # no bookmarks, or none that names a book
            return {"book": self._fallback, "book_no": 0, "chapter": ""}
        current = None
        for start, labels in self._labels:
            if start > page:
                break
            current = labels
        return current.copy() if current else None  # a copy, so callers can't change the table


class TocPageAssembler:
    """Turns raw page texts into labelled documents, dropping near-empty pages."""

    def __init__(self, min_page_chars: int) -> None:
        self.min_page_chars = min_page_chars

    def assemble(self, path: Path, page_texts: list[str]) -> tuple[list[Document], int]:
        """Return the documents and the number of pages dropped."""
        with pymupdf.open(path) as pdf:
            toc = pdf.get_toc()
        labeler = TocPageLabeler(toc, fallback_title=path.stem)
        if toc and not labeler.has_books:
            logger.warning(
                "%s: no bookmark counts as a book; loading it under the filename", path.name
            )

        docs, dropped = [], 0
        for page, text in enumerate(page_texts, start=1):
            labels = labeler.label(page)
            if labels is None:
                continue
            if len(text.strip()) < max(self.min_page_chars, 1):
                dropped += 1
                continue
            metadata: PageMetadata = {"source": path.name, **labels, "page": page}
            docs.append(Document(page_content=text, metadata=dict(metadata)))

        if dropped:
            logger.warning("%s: dropped %d near-empty pages", path.name, dropped)
        return docs, dropped


class TocPdfLoader:
    """Loads a PDF with any function that returns one text per page."""

    def __init__(self, extract_texts: Callable[[Path], list[str]], min_page_chars: int) -> None:
        self._extract_texts = extract_texts
        self._assembler = TocPageAssembler(min_page_chars)
        self.dropped_pages = 0

    def load(self, path: Path) -> list[Document]:
        try:
            texts = self._extract_texts(path)
            docs, self.dropped_pages = self._assembler.assemble(Path(path), texts)
        except pymupdf.FileDataError as error:  # includes empty files
            raise UnreadableBookError(
                f"Could not open {Path(path).name}. Is it a valid PDF?"
            ) from error
        return docs


def _pymupdf_texts(path: Path) -> list[str]:
    from langchain_community.document_loaders import PyMuPDFLoader

    return [d.page_content for d in PyMuPDFLoader(str(path), mode="page").load()]


def _pymupdf4llm_texts(path: Path) -> list[str]:
    import pymupdf4llm

    return [c["text"] for c in pymupdf4llm.to_markdown(str(path), page_chunks=True)]


@loaders.register("pymupdf")
def pymupdf_loader(min_page_chars: int = 20) -> TocPdfLoader:
    return TocPdfLoader(_pymupdf_texts, min_page_chars)


@loaders.register("pymupdf4llm")
def pymupdf4llm_loader(min_page_chars: int = 20) -> TocPdfLoader:
    return TocPdfLoader(_pymupdf4llm_texts, min_page_chars)
