import logging
from unittest.mock import patch

import pytest
import yaml
from langchain_core.language_models import FakeListChatModel
from rich.console import Console

from askharry.chat import __main__ as askharry_chat_main
from askharry.chat.container import StoreNotReadyError, build_retriever
from askharry.core.providers import chat_providers, embedding_providers
from askharry.ingest import __main__ as ingest_main
from askharry.ingest.container import build_pipeline
from askharry.ingest.pipeline import EmptyBookError
from askharry.tests.conftest import BOOK_ONE, make_pdf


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


def change_pdf(config, pdf):
    toc = [[1, BOOK_ONE, 1]]
    make_pdf(pdf, ["A replacement page about a green kettle on the stove."], toc)


def change_embedding_model(config, pdf):
    config.embeddings.model = "another-model"


@pytest.mark.parametrize("change", [change_pdf, change_embedding_model])
def test_store_4_changed_inputs_reindex(config, fixture_pdf, change):
    build_pipeline(config).run()
    change(config, fixture_pdf)

    pipeline = build_pipeline(config)
    report = pipeline.run()

    assert not report.skipped
    assert pipeline.writer.count() == report.chunks_written > 0


def test_store_4_changed_collection_reindexes(config, fixture_pdf):
    other = config.model_copy(deep=True)
    other.vectorstore.collection = "other_books"
    build_pipeline(other).run()
    build_pipeline(config).run()  # the manifest now refers to the first collection

    assert build_pipeline(other).writer.count() == 2  # so the count alone looks current
    assert not build_pipeline(other).run().skipped


def test_store_4_batch_size_alone_does_not_reindex(config, fixture_pdf):
    build_pipeline(config).run()
    config.ingest.batch_size = 1

    assert build_pipeline(config).run().skipped


def test_store_4_changed_settings_leave_no_stale_chunks(config, fixture_pdf):
    build_pipeline(config).run()
    small = config.model_copy(deep=True)
    small.ingest.chunk_size, small.ingest.chunk_overlap = 30, 5

    pipeline = build_pipeline(small)
    report = pipeline.run()

    assert not report.skipped
    assert pipeline.writer.count() == report.chunks_written > 2


def test_store_5_pdf_without_chunks_leaves_the_index_untouched(config, fixture_pdf, books_dir):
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


def test_cli_1_skipped_run_prints_summary(config_path, fixture_pdf, capsys):
    ingest_main.main(["--config", config_path])
    capsys.readouterr()

    assert ingest_main.main(["--config", config_path]) == 0

    output = capsys.readouterr().out
    expected = ("Nothing changed", "Pages loaded: 0", "Pages dropped: 0", "Chunks written: 0")
    for label in (*expected, "Time taken:"):
        assert label in output


def test_cli_1_ingest_without_pdfs_exits_1(config_path, capsys):
    assert ingest_main.main(["--config", config_path]) == 1
    assert "No PDF files" in capsys.readouterr().out


def test_cli_1_ingest_with_an_empty_pdf_exits_1(config_path, books_dir, capsys):
    make_pdf(books_dir / "scanned.pdf", [""])

    assert ingest_main.main(["--config", config_path]) == 1
    assert "scanned.pdf" in capsys.readouterr().out


def test_cli_1_ingest_with_an_unreadable_pdf_exits_1(
    config, config_path, fixture_pdf, books_dir, capsys
):
    assert ingest_main.main(["--config", config_path]) == 0
    manifest = config.paths.chroma_dir / "manifest.json"
    before = manifest.read_text(encoding="utf-8")
    (books_dir / "broken.pdf").write_bytes(b"not a pdf at all")
    capsys.readouterr()

    assert ingest_main.main(["--config", config_path]) == 1

    output = capsys.readouterr().out
    assert "broken.pdf" in output
    assert "The index was not changed" in output
    assert manifest.read_text(encoding="utf-8") == before
    assert build_pipeline(config).writer.count() == 2


def test_cli_2_single_question(config_path, capsys):
    class StubGraph:
        def invoke(self, state):
            return {**state, "context": [], "answer": "stub answer"}

    with patch.object(askharry_chat_main, "build_app", return_value=StubGraph()):
        code = askharry_chat_main.main(["--config", config_path, "--question", "hi"])

    assert code == 0
    assert "stub answer" in capsys.readouterr().out


def test_cli_2_without_question_opens_the_repl(config_path, capsys):
    class StubGraph:
        def invoke(self, state):
            return {**state, "context": [], "answer": f"reply to {state['question']}"}

    with (
        patch.object(askharry_chat_main, "build_app", return_value=StubGraph()),
        patch.object(Console, "input", side_effect=["who?", "exit"]) as prompt,
    ):
        code = askharry_chat_main.main(["--config", config_path])

    assert code == 0
    assert prompt.call_count == 2
    output = capsys.readouterr().out
    assert "reply to who?" in output
    assert "Goodbye!" in output


def test_cfg_3_api_key_never_reaches_output_or_manifest(
    config, config_path, fixture_pdf, fake_embeddings, monkeypatch, capsys, caplog
):
    """Covers askharry's own code. Fake providers stand in for the OpenAI library."""
    key = "sk-sentinel-not-a-real-key"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    caplog.set_level(logging.DEBUG)
    model = FakeListChatModel(responses=["an answer"])

    assert ingest_main.main(["--config", config_path]) == 0
    with patch.dict(chat_providers._items, {"openai": lambda cfg: model}):
        assert askharry_chat_main.main(["--config", config_path, "--question", "lamp?"]) == 0
        with (
            patch.object(type(fake_embeddings), "embed_query", side_effect=RuntimeError("down")),
            patch.object(Console, "input", side_effect=["lamp?", "exit"]),
        ):
            assert askharry_chat_main.main(["--config", config_path]) == 0

    captured = capsys.readouterr()
    assert "down" in captured.out  # the failure really was reported
    manifest = (config.paths.chroma_dir / "manifest.json").read_text(encoding="utf-8")
    for text in (captured.out, captured.err, caplog.text, manifest):
        assert key not in text


def test_cli_3_missing_store_exits_1(config, config_path, capsys):
    with pytest.raises(StoreNotReadyError):
        build_retriever(config)
    assert not config.paths.chroma_dir.exists()

    assert askharry_chat_main.main(["--config", config_path, "--question", "hi"]) == 1
    assert "python -m askharry.ingest" in capsys.readouterr().out
