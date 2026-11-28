"""Shared fixtures. The fixture PDF is generated here and holds no copyrighted text."""

import pymupdf
import pytest

BOOK_ONE = "Harry Potter and the Test Stone"
BOOK_TWO = "Harry Potter and the Second Fixture"


def make_pdf(path, pages, toc=None):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if toc:
        doc.set_toc(toc)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def books_dir(tmp_path):
    folder = tmp_path / "books"
    folder.mkdir()
    return folder


@pytest.fixture
def fixture_pdf(books_dir):
    """4 pages: front matter, a chapter page, an empty page, a second book."""
    pages = [
        "Title page of an invented collection of test books.",
        "The lighthouse keeper polished the brass lamp every single evening.",
        "",
        "A purple bicycle waited beside the bakery until the morning came.",
    ]
    toc = [
        [1, "Title Page", 1],
        [1, BOOK_ONE, 2],
        [2, "Chapter 1 - The Lamp", 2],
        [1, BOOK_TWO, 4],
        [2, "Chapter 1 - The Bicycle", 4],
    ]
    return make_pdf(books_dir / "fixture.pdf", pages, toc)


@pytest.fixture
def config_dict(tmp_path, books_dir):
    return {
        "paths": {"books_dir": str(books_dir), "chroma_dir": str(tmp_path / "chroma")},
        "ingest": {
            "loader": "pymupdf",
            "min_page_chars": 20,
            "chunk_size": 1000,
            "chunk_overlap": 200,
            "batch_size": 200,
        },
        "vectorstore": {"collection": "test_books"},
        "embeddings": {"provider": "openai", "model": "text-embedding-3-small"},
        "llm": {"provider": "openai", "model": "gpt-4o-mini", "temperature": 0},
        "retrieval": {"top_k": 5, "search": "similarity"},
        "prompts": {"system": "Answer only from the context."},
    }


@pytest.fixture
def config(config_dict):
    from askharry.core.config import AppConfig

    return AppConfig.model_validate(config_dict)


@pytest.fixture
def fake_embeddings():
    """Deterministic embeddings that count calls, replacing the registered OpenAI factory."""
    from langchain_core.embeddings import DeterministicFakeEmbedding

    class CountingEmbedding(DeterministicFakeEmbedding):
        calls: int = 0

        def embed_documents(self, texts):
            self.calls += 1
            return super().embed_documents(texts)

    return CountingEmbedding(size=16)
