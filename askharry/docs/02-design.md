# Phase 2 — Design: askharry

> Project record, phase 2 of 5. Input: [01-plan.md](01-plan.md). Output: components, interfaces, data flow.

## What we learned from the source before designing

Opening the PDF before drawing any boxes changed the design:

| Finding | Design consequence |
| --- | --- |
| One 3,623-page PDF (`harrypotter_collection.pdf`) holds **all seven books** ("The Complete Collection") | per-book files cannot tell us which book a page belongs to, so we need a different source for that |
| The PDF has **bookmarks**: level 1 = book (7), level 2 = chapter (~200), each with a start page | a `TocPageLabeler` maps every page to `book` + `chapter`, which gives us citations for free |
| 19 pages have no text (cover, images, ornaments) | the loader drops empty pages and logs how many it dropped |
| Front matter (title page, Pottermore ad, contents) comes before page 7 | pages outside any book bookmark are skipped (a PDF with no book bookmark is loaded whole, under its file name) |
| Curly quotes and ellipses throughout | `TextCleaner` normalises them to ASCII so that quotes in questions match the text |
| No repeated running headers or footers | no header stripping step is needed |

Lesson: **look at the data before you design the pipeline.**

## Two programs, one contract

### Component flow

Solid arrows show data moving through the app. Dotted arrows show configuration and calls to OpenAI.

```mermaid
flowchart TB
    CFG["config.yaml + .env"]

    subgraph INGEST["Ingest: offline, run once"]
        direction TB
        PDF[/"harrypotter_collection.pdf"/]
        LOAD["DocumentLoader<br/>TocPdfLoader"]
        CLEAN["TextCleaner"]
        CHUNK["Chunker<br/>RecursiveChunker"]
        WRITE["VectorStoreWriter<br/>ChromaWriter"]
        PDF -->|PDF file| LOAD
        LOAD -->|"pages + book, chapter, page"| CLEAN
        CLEAN -->|cleaned pages| CHUNK
        CHUNK -->|"chunks + metadata + id"| WRITE
    end

    DB[("Chroma collection<br/>harry_potter")]

    subgraph CHAT["Chat: runtime, once per question"]
        direction TB
        USER(["Reader"])
        CLI["CLI<br/>chat_cli"]
        subgraph GRAPH["LangGraph workflow"]
            direction TB
            RET["retrieve node<br/>Retriever: ChromaRetriever"]
            GEN["generate node<br/>AnswerGenerator: LlmAnswerGenerator"]
            RET -->|"question + context"| GEN
        end
        USER -->|question| CLI
        CLI -->|question| RET
        GEN -->|answer| CLI
        CLI -->|"answer + sources"| USER
    end

    EMB["OpenAI embeddings<br/>text-embedding-3-small"]
    LLM["OpenAI chat<br/>gpt-4o-mini"]

    WRITE -->|"vectors, text, metadata"| DB
    DB -->|top_k chunks| RET

    CFG -.-> INGEST
    CFG -.-> CHAT
    WRITE -.->|embed chunks| EMB
    RET -.->|embed question| EMB
    GEN -.->|"prompt + context"| LLM
```

**Reading the diagram:**

1. **Ingest** runs ahead of time. The loader reads the PDF and labels each page with its book,
   chapter and page number. The pages are then cleaned, split into chunks, embedded and stored in Chroma.
2. **Chroma** is where the two programs meet. Ingest writes to it and chat reads from it.
3. **Chat** runs for each question. `retrieve` embeds the question and fetches the `top_k` closest
   chunks. `generate` sends the question and those chunks to the chat model, then returns a cited answer.
   If no chunks come back, it says it couldn't find the answer and doesn't call the model.
4. **Both programs use the same embedding model**, so question vectors and chunk vectors can be compared.

The two programs share only two things: the config file and the Chroma collection on disk,
including its **metadata contract** (see the spec; typed in `core/metadata.py`). Neither program imports the other's code.

## Package layout

```
askharry/
├── config.yaml
├── core/                    # shared by both programs
│   ├── certificates.py      # use the OS certificate store (antivirus or proxy HTTPS scanning)
│   ├── config.py            # pydantic models + load_config(path)
│   ├── registry.py          # Registry[T]: name -> factory  (OCP)
│   ├── protocols.py         # small Protocols                (ISP, DIP)
│   ├── metadata.py          # PageMetadata, ChunkMetadata: the keys ingest writes and chat reads
│   └── providers.py         # embeddings + chat model factories (OpenAI registered)
├── ingest/
│   ├── loaders.py           # TocPageLabeler, TocPageAssembler, TocPdfLoader ("pymupdf", "pymupdf4llm")
│   ├── cleaning.py          # TextCleaner
│   ├── chunking.py          # RecursiveChunker
│   ├── store.py             # ChromaWriter
│   ├── pipeline.py          # IngestPipeline: orchestrates the four steps; knows only protocols
│   ├── container.py         # composition root: config -> concrete objects
│   └── __main__.py          # CLI: python -m askharry.ingest [--config] [--rebuild]
├── chat/
│   ├── state.py             # RAGState TypedDict
│   ├── retrieval.py         # ChromaRetriever
│   ├── generation.py        # LlmAnswerGenerator (prompt + chat model)
│   ├── graph.py             # build_graph(retriever, generator) -> compiled StateGraph
│   ├── container.py         # composition root
│   └── __main__.py          # CLI: python -m askharry.chat [--question "..."] (uses chat_cli)
└── tests/
```

## SOLID, principle by principle

### SRP: one reason to change per class
- `TocPdfLoader` changes only if the loading steps change. How text is extracted is a function passed to it.
- `TextCleaner` changes only if the normalisation rules change.
- `RecursiveChunker` changes only if the splitting strategy changes.
- `ChromaWriter` changes only if the storage changes.
- `IngestPipeline` only sequences the steps. It has no PDF, splitter or Chroma code of its own.

### OCP: extend through the registry, not through `if/elif`
```python
loaders: Registry[DocumentLoader] = Registry("loader")

@loaders.register("pymupdf")
def pymupdf_loader(min_page_chars: int = 20) -> TocPdfLoader:
    return TocPdfLoader(_pymupdf_texts, min_page_chars)
```
`config.yaml: ingest.loader: pymupdf4llm` switches the implementation. Adding Anthropic or Ollama
embeddings later means one new registered factory in `providers.py` and no edits to existing code.

### LSP: substitutable loaders
Every `DocumentLoader.load(path) -> list[Document]` must return non-empty `page_content` and the
metadata keys `source, book, book_no, chapter, page`. One shared contract test runs
against **every** registered loader (`pytest.mark.parametrize` over `loaders.names()`), so any
alternative that breaks the promise fails CI. We use composition and Protocols rather
than an inheritance tree, so there is no base class whose behaviour a subclass can silently break.

### ISP: interfaces shaped by their clients
```python
class DocumentLoader(Protocol):   dropped_pages: int
                                  def load(self, path: Path) -> list[Document]: ...
class Cleaner(Protocol):          def clean(self, docs: list[Document]) -> list[Document]: ...
class Chunker(Protocol):          def split(self, docs: list[Document]) -> list[Document]: ...
class VectorStoreWriter(Protocol):def add(self, chunks: list[Document]) -> int: ...
                                  def reset(self) -> None: ...
                                  def count(self) -> int: ...
class Retriever(Protocol):        def retrieve(self, query: str) -> list[Document]: ...
class AnswerGenerator(Protocol):  def generate(self, question: str, context: list[Document]) -> str: ...
```
The chat side never sees `add`, `reset` or `count`, and the ingest side never sees `retrieve`. Chroma
implements both roles in separate thin classes rather than as one large `VectorStore` interface.

### DIP: high-level policy depends on abstractions
`IngestPipeline` and the graph nodes accept protocols in their constructors. Only the two
`container.py` files import concrete classes, and they build them from config. Tests pass in fakes
(`FakeRetriever`, `FakeGenerator`, LangChain's `DeterministicFakeEmbedding`) with no patching.

## Query workflow (LangGraph)

```
START → retrieve → generate → END
```
`build_graph(retriever, generator)` closes over the two dependencies, so the nodes remain plain
functions `state -> partial state`. The CLI turns the graph into a `chat_cli` handler:
`lambda q: graph.invoke({"question": q})` → rendered answer + sources.

## Idempotent ingestion

`ingest` stores a manifest (`chroma/manifest.json`: PDF sha256, chunking parameters, embedding model).
If nothing has changed, it exits without making any API calls; `--rebuild` forces a full re-index.
Chunk ids are deterministic (`sha1(source|page|chunk_index)`). When any input has changed, ingest clears the
collection before writing, so chunks from an older run (for example, with another `chunk_size`) cannot linger.
The manifest is written only after a successful write, so an interrupted run starts again from the beginning.
If any PDF yields no chunks, ingest stops before it touches the collection or the manifest.
The manifest does not track code changes: after a change to loading, cleaning or chunking code, use `--rebuild`.
