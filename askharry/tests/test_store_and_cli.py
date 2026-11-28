from unittest.mock import patch

import pytest
import yaml

from askharry.chat import __main__ as chat_cli_main
from askharry.chat.container import StoreNotReadyError, build_retriever
from askharry.core.providers import embedding_providers
from askharry.ingest import __main__ as ingest_main
from askharry.ingest.container import build_pipeline
from askharry.ingest.pipeline import EmptyBookError
from askharry.tests.conftest import make_pdf


@pytest.fixture(autouse=True)
def fake_provider(fake_embeddings):
    """Swap the OpenAI embeddings factory for the fake one; no API calls."""
    with patch.dict(embedding_providers._items, {"openai": lambda cfg: fake_embeddings}):
        yield


@pytest.fixture
def config_path(tmp_path, config_dict):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config_dict), encoding="utf-8")
    return str(path)


def test_store_1_reported_count_matches_collection(config, fixture_pdf):
    pipeline = build_pipeline(config)

    report = pipeline.run()

    assert (report.pages_loaded, report.pages_dropped, report.chunks_written) == (2, 1, 2)
    assert pipeline.writer.count() == 2
    assert not report.skipped


def test_store_2_unchanged_inputs_make_no_embedding_calls(config, fixture_pdf, fake_embeddings):
    build_pipeline(config).run()
    calls = fake_embeddings.calls

    report = build_pipeline(config).run()

    assert report.skipped
    assert fake_embeddings.calls == calls


def test_store_3_rebuild_clears_first(config, fixture_pdf):
    pipeline = build_pipeline(config)
    pipeline.run()

    with patch.object(pipeline.writer, "reset", wraps=pipeline.writer.reset) as reset:
        pipeline.run(rebuild=True)

    reset.assert_called_once()
    assert pipeline.writer.count() == 2


def test_changed_settings_leave_no_stale_chunks(config, fixture_pdf):
    build_pipeline(config).run()
    small = config.model_copy(deep=True)
    small.ingest.chunk_size, small.ingest.chunk_overlap = 30, 5

    pipeline = build_pipeline(small)
    report = pipeline.run()

    assert not report.skipped
    assert pipeline.writer.count() == report.chunks_written > 2


def test_pdf_without_chunks_leaves_the_index_untouched(config, fixture_pdf, books_dir):
    build_pipeline(config).run()
    manifest = config.paths.chroma_dir / "manifest.json"
    before = manifest.read_text(encoding="utf-8")
    make_pdf(books_dir / "scanned.pdf", [""])
    pipeline = build_pipeline(config)

    with pytest.raises(EmptyBookError, match="scanned.pdf"):
        pipeline.run()

    assert pipeline.writer.count() == 2
    assert manifest.read_text(encoding="utf-8") == before


def test_retriever_returns_at_most_top_k_with_metadata(config, fixture_pdf):
    build_pipeline(config).run()
    config.retrieval.top_k = 1

    (doc,) = build_retriever(config).retrieve("brass lamp")

    assert doc.metadata["book"].startswith("Harry Potter and the")


def test_cli_1_ingest_prints_summary(config_path, fixture_pdf, capsys):
    assert ingest_main.main(["--config", config_path]) == 0

    output = capsys.readouterr().out
    for label in ("Pages loaded: 2", "Pages dropped: 1", "Chunks written: 2", "Time taken:"):
        assert label in output


def test_cli_1_ingest_without_pdfs_exits_1(config_path, capsys):
    assert ingest_main.main(["--config", config_path]) == 1
    assert "No PDF files" in capsys.readouterr().out


def test_cli_1_ingest_with_an_empty_pdf_exits_1(config_path, books_dir, capsys):
    make_pdf(books_dir / "scanned.pdf", [""])

    assert ingest_main.main(["--config", config_path]) == 1
    assert "scanned.pdf" in capsys.readouterr().out


def test_cli_2_single_question(config_path, capsys):
    class StubGraph:
        def invoke(self, state):
            return {**state, "context": [], "answer": "stub answer"}

    with patch.object(chat_cli_main, "build_app", return_value=StubGraph()):
        code = chat_cli_main.main(["--config", config_path, "--question", "hi"])

    assert code == 0
    assert "stub answer" in capsys.readouterr().out


def test_cli_3_missing_store_exits_1(config, config_path, capsys):
    with pytest.raises(StoreNotReadyError):
        build_retriever(config)
    assert not config.paths.chroma_dir.exists()

    assert chat_cli_main.main(["--config", config_path, "--question", "hi"]) == 1
    assert "python -m askharry.ingest" in capsys.readouterr().out
