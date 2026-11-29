"""The metadata that ingest writes and chat reads. The spec (S2.2, S4.2) defines each key.

These types describe the dicts for editors and type checkers; they check nothing at run time.
"""

from typing import TypedDict


class BookLabels(TypedDict):
    book: str
    book_no: int
    chapter: str


class PageMetadata(BookLabels):
    source: str
    page: int


class ChunkMetadata(PageMetadata):
    chunk_index: int
    id: str
