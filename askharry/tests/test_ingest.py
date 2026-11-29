import hashlib

import pytest
from langchain_core.documents import Document

from askharry.core.metadata import ChunkMetadata, PageMetadata
from askharry.core.protocols import UnreadableBookError
from askharry.ingest.chunking import RecursiveChunker
from askharry.ingest.cleaning import TextCleaner
from askharry.ingest.loaders import TocPageLabeler, loaders
from askharry.tests.conftest import BOOK_ONE, BOOK_TWO, make_pdf


@pytest.fixture(params=loaders.names())
def loader(request):
    return loaders.get(request.param)(min_page_chars=20)


def test_load_1_one_document_per_non_empty_book_page(loader, fixture_pdf):
    docs = loader.load(fixture_pdf)

    assert [d.metadata["page"] for d in docs] == [2, 4]
    assert all(d.page_content.strip() for d in docs)
    assert loader.dropped_pages == 1


def test_load_2_metadata_contract(loader, fixture_pdf):
    first, second = loader.load(fixture_pdf)

    assert first.metadata == {
        "source": "fixture.pdf",
        "book": BOOK_ONE,
        "book_no": 1,
        "chapter": "Chapter 1 - The Lamp",
        "page": 2,
    }
    assert (second.metadata["book"], second.metadata["book_no"]) == (BOOK_TWO, 2)
    for doc in (first, second):
        assert set(doc.metadata) == PageMetadata.__required_keys__
    for chunk in RecursiveChunker(chunk_size=200, chunk_overlap=50).split([first, second]):
        assert set(chunk.metadata) == ChunkMetadata.__required_keys__


def test_load_3_front_matter_is_skipped(loader, fixture_pdf):
    assert not any("Title page" in d.page_content for d in loader.load(fixture_pdf))


def test_load_4_bookmarks_without_any_book(loader, books_dir):
    pages = ["A first invented page with enough words to be kept."]
    path = make_pdf(books_dir / "other.pdf", pages, [[1, "Chapter 1", 1]])

    (doc,) = loader.load(path)

    assert doc.metadata == {
        "source": "other.pdf",
        "book": "other",
        "book_no": 0,
        "chapter": "",
        "page": 1,
    }


def test_load_4_pdf_without_bookmarks(loader, books_dir):
    path = make_pdf(books_dir / "plain.pdf", ["A plain page with enough words to be kept."])

    (doc,) = loader.load(path)

    assert doc.metadata == {
        "source": "plain.pdf",
        "book": "plain",
        "book_no": 0,
        "chapter": "",
        "page": 1,
    }


def test_clean_1_normalises_quotes_whitespace_and_hyphens():
    raw = "“Hi”   ‘there’… some\u00ad\nthing  oth\u00ad\ner\n\n\n\nend"

    (doc,) = TextCleaner().clean([Document(page_content=raw)])

    assert doc.page_content == "\"Hi\" 'there'... something other\n\nend"


def test_clean_1_line_break_keeps_ordinary_hyphen_and_drops_soft_hyphen():
    raw = "a black-\nhaired boy, twenty- \n four, some\u00ad\nthing"

    (doc,) = TextCleaner().clean([Document(page_content=raw)])

    assert doc.page_content == "a black-haired boy, twenty-four, something"


def test_clean_2_metadata_is_unchanged():
    original = Document(page_content="a   b", metadata={"page": 3})

    (doc,) = TextCleaner().clean([original])

    assert doc.metadata == {"page": 3}
    assert original.page_content == "a   b"


def page_doc(page, words=200):
    text = " ".join(f"p{page}w{i}" for i in range(words))
    return Document(page_content=text, metadata={"source": "f.pdf", "page": page})


def test_chunk_1_size_limit_and_overlap():
    chunks = RecursiveChunker(chunk_size=200, chunk_overlap=50).split([page_doc(1)])

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)
    for left, right in zip(chunks, chunks[1:]):
        assert right.page_content.split()[0] in left.page_content.split()


def test_chunk_2_metadata_index_and_deterministic_id():
    chunker = RecursiveChunker(chunk_size=200, chunk_overlap=50)
    chunks = chunker.split([page_doc(7)])

    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert chunks[1].metadata["source"] == "f.pdf"
    assert chunks[1].metadata["id"] == hashlib.sha1(b"f.pdf|7|1").hexdigest()
    assert chunker.split([page_doc(7)]) == chunks


def test_chunk_3_chunks_never_cross_pages():
    chunks = RecursiveChunker(chunk_size=200, chunk_overlap=50).split([page_doc(1), page_doc(2)])

    for chunk in chunks:
        assert all(w.startswith(f"p{chunk.metadata['page']}w") for w in chunk.page_content.split())


def test_load_3_non_book_section_after_a_book_is_skipped():
    toc = [[1, BOOK_ONE, 1], [2, "Chapter 1 - A", 1], [1, "Extras", 3], [2, "Notes", 4]]
    labeler = TocPageLabeler(toc, fallback_title="file")

    assert labeler.label(2) == {"book": BOOK_ONE, "book_no": 1, "chapter": "Chapter 1 - A"}
    assert labeler.label(3) is None
    assert labeler.label(4) is None


@pytest.mark.parametrize("content", [b"", b"not a pdf at all"], ids=["empty", "junk"])
def test_load_5_unreadable_pdf_is_named(loader, books_dir, content):
    path = books_dir / "broken.pdf"
    path.write_bytes(content)

    with pytest.raises(UnreadableBookError, match="broken.pdf"):
        loader.load(path)


@pytest.mark.parametrize(
    "toc, warns",
    [([[1, "Chapter 1", 1]], True), (None, False), ([[1, BOOK_ONE, 1]], False)],
    ids=["no-book-bookmark", "no-bookmarks", "book-bookmark"],
)
def test_load_4_warns_when_no_bookmark_counts_as_a_book(loader, books_dir, caplog, toc, warns):
    text = "An invented page about a quiet orchard behind the old mill."
    path = make_pdf(books_dir / "orchard.pdf", [text], toc)

    assert len(loader.load(path)) == 1

    assert ("orchard.pdf: no bookmark counts as a book" in caplog.text) is warns
