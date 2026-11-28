"""Sequences load -> clean -> chunk -> store, and skips the work when nothing changed."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from askharry.core.protocols import Chunker, Cleaner, DocumentLoader, VectorStoreWriter


class NoBooksError(Exception):
    pass


class EmptyBookError(Exception):
    pass


@dataclass
class IngestReport:
    pages_loaded: int = 0
    pages_dropped: int = 0
    chunks_written: int = 0
    skipped: bool = False


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class IngestPipeline:
    def __init__(
        self,
        loader: DocumentLoader,
        cleaner: Cleaner,
        chunker: Chunker,
        writer: VectorStoreWriter,
        books_dir: Path,
        manifest_path: Path,
        settings: dict,
    ) -> None:
        """``settings`` holds every option that changes the index; a change forces a re-index."""
        self.loader = loader
        self.cleaner = cleaner
        self.chunker = chunker
        self.writer = writer
        self.books_dir = books_dir
        self.manifest_path = manifest_path
        self.settings = settings

    def run(self, rebuild: bool = False) -> IngestReport:
        books = sorted(self.books_dir.glob("*.pdf"))
        if not books:
            raise NoBooksError(f"No PDF files found in {self.books_dir}")

        inputs = {"files": {b.name: _sha256(b) for b in books}, "settings": self.settings}
        if not rebuild and self._is_current(inputs):
            return IngestReport(skipped=True)

        report = IngestReport()
        chunks = []
        for book in books:
            pages = self.loader.load(book)
            report.pages_loaded += len(pages)
            report.pages_dropped += self.loader.dropped_pages
            book_chunks = self.chunker.split(self.cleaner.clean(pages))
            if not book_chunks:  # stop here, while the old index is still intact
                raise EmptyBookError(
                    f"No text to index in {book.name} (is it a scanned PDF?). "
                    "The index was not changed."
                )
            chunks.extend(book_chunks)

        # No manifest until the write succeeds, so an interrupted run is redone.
        self.manifest_path.unlink(missing_ok=True)
        self.writer.reset()  # otherwise chunks from older inputs would stay behind
        report.chunks_written = self.writer.add(chunks)

        manifest = {**inputs, "chunks": report.chunks_written}
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return report

    def _is_current(self, inputs: dict) -> bool:
        if not self.manifest_path.exists():
            return False
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        chunks = manifest.pop("chunks", None)
        return manifest == inputs and chunks == self.writer.count()
