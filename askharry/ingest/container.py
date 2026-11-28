"""Composition root for ingest: the only ingest module that picks concrete classes."""

from askharry.core.config import AppConfig
from askharry.core.providers import build_embeddings
from askharry.ingest.chunking import RecursiveChunker
from askharry.ingest.cleaning import TextCleaner
from askharry.ingest.loaders import loaders
from askharry.ingest.pipeline import IngestPipeline
from askharry.ingest.store import ChromaWriter


def build_pipeline(config: AppConfig) -> IngestPipeline:
    ingest = config.ingest
    return IngestPipeline(
        loader=loaders.get(ingest.loader)(min_page_chars=ingest.min_page_chars),
        cleaner=TextCleaner(),
        chunker=RecursiveChunker(ingest.chunk_size, ingest.chunk_overlap),
        writer=ChromaWriter(
            collection=config.vectorstore.collection,
            persist_dir=str(config.paths.chroma_dir),
            embeddings=build_embeddings(config.embeddings),
            batch_size=ingest.batch_size,
        ),
        books_dir=config.paths.books_dir,
        manifest_path=config.paths.chroma_dir / "manifest.json",
        settings={
            **ingest.model_dump(exclude={"batch_size"}),
            "collection": config.vectorstore.collection,
            "embeddings": config.embeddings.model_dump(),
        },
    )
