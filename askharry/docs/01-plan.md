# Phase 1 — Plan: a RAG chatbot over the Harry Potter novels

> Project record, phase 1 of 5 (plan → design → spec → build → test).
> Each phase gets its own file in `askharry/docs/`; decisions are logged in [00-log.md](00-log.md).

## Problem

Answer questions about the seven Harry Potter novels ("Who gave Harry the Marauder's Map?")
using only the text of the books, and cite the book and page each answer came from.

## Goals

1. **Two separate programs** that share only a config file and the vector store on disk:
   - `ingest`: an offline indexing pipeline: load PDFs → chunk → embed → store in Chroma.
   - `chat`: the query phase: a LangGraph `START → retrieve → generate → END` workflow behind a CLI.
2. **Config-driven**: paths, chunk size, models, `top_k` and prompts live in `askharry/config.yaml`
   (secrets stay in `.env`). Changing the PDF loader or the embedding provider is a config edit.
3. **SOLID, and shown in the code** (the main design thread):
   | Principle | Where it appears |
   | --- | --- |
   | SRP | one class per job: `DocumentLoader`, `Chunker`, `Embedder` factory, `VectorStoreWriter`, `Retriever`, `AnswerGenerator` |
   | OCP | new loaders and providers are added through a registry (`@register("pymupdf")`); no `if/elif` chains |
   | LSP | every `DocumentLoader` returns `list[Document]` with the same metadata keys (`book`, `page`, `source`), so any loader can replace another |
   | ISP | small `Protocol`s: the ingest side sees only `VectorStoreWriter`, the chat side only `Retriever` |
   | DIP | graph nodes depend on `Retriever` and `AnswerGenerator` protocols; a composition root (`container.py`) wires the concrete classes from config |
4. **Tested without live API calls**: fake embeddings, a fake LLM, a tiny PDF fixture (AGENTS.md rule 3).

## Non-goals (v1)

- No web UI (we reuse `chat_cli/` for the terminal UI).
- No chat memory across turns, no re-ranking, no query rewriting. These are candidates for a later version.
- No agent-trace recording yet (that could be a follow-up once M4 lands).

## Stack

`langchain`, `langchain-core`, `langchain-openai`, `langchain-chroma`, `langchain-text-splitters`,
`langgraph`, `python-dotenv`, plus:
- **PDF reader: `pymupdf` (via `langchain-community`'s `PyMuPDFLoader`).** It is fast, keeps
  page numbers in the metadata (needed for citations), and extracts cleaner reading-order text than
  `pypdf`, which means fewer broken words at chunk boundaries. `pymupdf4llm` (Markdown output) is
  registered as an alternative to show OCP.
- `pyyaml` (config), `pydantic` (validated config models), `rich` (via `chat_cli`), `pytest`.

## Key risks

| Risk | Mitigation |
| --- | --- |
| The books are copyrighted | PDFs stay outside git (`askharry/data/` is git-ignored); the docs quote only short excerpts |
| Scanned PDFs have no text layer | the loader warns when a page has no text; OCR is out of scope |
| Embedding cost | ~1.1M words ≈ 1.5M tokens ≈ about US$0.03 with `text-embedding-3-small`; re-ingest is skipped when the PDF hash is unchanged |
| Sentences split across chunks or pages | overlap of 200 characters within a page (the PDF has no repeated page headers, so none are stripped) |

## Phases and outputs

| Phase | Output | Focus |
| --- | --- | --- |
| 1 Plan | this file | scoping, non-goals, risks |
| 2 Design | `02-design.md`: components, protocols, data flow diagrams | SOLID in Python with `Protocol` |
| 3 Spec | `03-spec.md`: config schema, metadata contract, node I/O, acceptance tests | specs as tests |
| 4 Build | `askharry/` package: `ingest/`, `chat/`, `core/` | the code, one principle at a time |
| 5 Test | `askharry/tests/` + `05-test.md` with commands and output | testing RAG without an API key |

## Proposed layout

```
askharry/
├── config.yaml            # all tunables
├── data/books/            # your PDFs (git-ignored)
├── docs/00-log.md …       # project record
├── core/                  # config models, protocols, registry, container (composition root)
├── ingest/                # loaders, chunker, embedder factory, store writer, __main__
├── chat/                  # state, nodes, graph, __main__ (uses chat_cli)
└── tests/
```

Run: `python -m askharry.ingest` then `python -m askharry.chat`.
