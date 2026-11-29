# Phase 3 — Spec: askharry

> Project record, phase 3 of 5. Input: [02-design.md](02-design.md). Each numbered rule below
> becomes at least one test in phase 5 (test IDs in brackets).

## S1. Configuration (`askharry/config.yaml`)

```yaml
paths:
  books_dir: askharry/data/books        # every *.pdf here is ingested
  chroma_dir: askharry/data/chroma
ingest:
  loader: pymupdf                       # registry key
  min_page_chars: 20                    # pages shorter than this are dropped
  chunk_size: 1000                      # characters
  chunk_overlap: 200
  batch_size: 200                       # chunks per embedding request
vectorstore:
  collection: harry_potter
embeddings:
  provider: openai
  model: text-embedding-3-small
llm:
  provider: openai
  model: gpt-4o-mini
  temperature: 0
retrieval:
  top_k: 20
  search: similarity                    # or mmr
prompts:
  system: |
    You answer questions about the Harry Potter novels using ONLY the context.
    If the context does not contain the answer, say you don't know.
    Each context passage starts with its source label in square brackets.
    Cite a source by copying that label exactly as it appears. Never write a label of your own.
```
- S1.1 Config loads into pydantic models; unknown keys and wrong types are errors. [T-cfg-1]
- S1.2 Relative paths resolve against the repo root, not the CWD. [T-cfg-2]
- S1.3 An unregistered `loader` or `provider` raises an error that lists the valid names. [T-reg-1]
- S1.4 `OPENAI_API_KEY` comes from `.env`/environment only, is never in config, and is never logged. [T-cfg-3]
  (The test runs askharry with fake providers, so it does not cover what the OpenAI library logs.)

## S2. Loader contract (applies to every registered loader)

- S2.1 Returns one `Document` per non-empty page within a book. [T-load-1]
- S2.2 Metadata, all required (typed as `PageMetadata` in `core/metadata.py`; S4.2 adds `ChunkMetadata`):
  | key | type | example |
  | --- | --- | --- |
  | `source` | str | `harrypotter_collection.pdf` |
  | `book` | str | `Harry Potter and the Sorcerer's Stone` |
  | `book_no` | int: the book's position within its PDF, from 1; 0 under S2.4 | `1` |
  | `chapter` | str | `Chapter 4 - The Keeper of the Keys` |
  | `page` | int, 1-based PDF page | `51` |
  [T-load-2, parametrised over all loaders]
- S2.3 A bookmark counts as a book when it is level 1 and its title starts with "Harry Potter and the".
  In a PDF with at least one such bookmark, pages outside every book are skipped: those before the first book
  (title page, contents) and those under any other level-1 bookmark. [T-load-3]
- S2.4 A PDF with no bookmarks, or none that counts as a book, still loads every page of at least
  `min_page_chars`: `book` = file stem, `book_no` = 0, `chapter` = "". [T-load-4]
  If it has bookmarks but none counts as a book, the loader logs a warning that names the file. [T-load-4]
- S2.5 A file that cannot be opened as a PDF, including an empty file, raises `UnreadableBookError`,
  which names it. [T-load-5]

## S3. Cleaning
- S3.1 `“ ” ‘ ’ …` become `" " ' ' ...`; runs of whitespace collapse. A line break after a hyphen is removed
  when a lowercase letter follows. A soft hyphen (U+00AD) is removed with it (`some<U+00AD>\nthing` →
  `something`); an ordinary hyphen is kept (`black-\nhaired` → `black-haired`). [T-clean-1]
- S3.2 Cleaning never changes metadata. [T-clean-2]

## S4. Chunking
- S4.1 Every chunk is ≤ `chunk_size` characters; consecutive chunks from one page share
  roughly `chunk_overlap` characters. [T-chunk-1]
- S4.2 Chunks inherit all page metadata and add `chunk_index` (int) and a deterministic `id`. [T-chunk-2]
- S4.3 Chunking does not cross page boundaries, so every chunk has exactly one page for its citation. [T-chunk-3]

## S5. Storage and idempotency
- S5.1 `ingest` writes every chunk to the configured collection; the count it reports equals the collection count. [T-store-1]
- S5.2 A second run with unchanged inputs makes **0 embedding calls**. [T-store-2]
- S5.3 `--rebuild` clears the collection first. [T-store-3]
- S5.4 Changed inputs (PDFs, ingest settings other than `batch_size`, collection, embedding model) re-index
  from an empty collection, leaving no stale chunks. A change to `batch_size` alone does not re-index. [T-store-4]
- S5.5 If any PDF yields no chunks, or cannot be opened (S2.5), ingest stops with an error that names it, and
  leaves the collection and manifest unchanged. [T-store-5]

## S6. Query workflow
- S6.1 State:
  ```python
  class RAGState(TypedDict):
      question: str
      context: list[Document]   # written by retrieve
      answer: str               # written by generate
  ```
- S6.2 The graph's edges are exactly `START→retrieve→generate→END`. [T-graph-1]
- S6.3 `retrieve` calls `Retriever.retrieve(question)` once and returns `{"context": docs}` (at most `top_k`). [T-graph-2]
  With `search: mmr`, the `top_k` documents are chosen from `4 × top_k` candidates. [T-ret-1]
- S6.4 `generate` passes the question and the retrieved documents to the generator and returns
  `{"answer": str}`. The generator formats each document as `[book, ch. N, p. X]\n<text>`. A chapter without a
  number (such as the Epilogue) appears by name, and an empty chapter is left out. [T-graph-3]
- S6.5 If retrieval returns nothing, `generate` answers "I couldn't find that in the books."
  without calling the LLM. [T-graph-4]

## S7. CLI
- S7.1 `python -m askharry.ingest [--config PATH] [--rebuild]` prints pages loaded, pages dropped,
  chunks written and time taken, and exits 0. Exits 1 with a clear message if `books_dir` contains no PDFs,
  or in the case in S5.5. [T-cli-1]
  A skipped run (S5.2) says that nothing changed, then prints the same four lines. They describe this run,
  so the three counts are 0. [T-cli-1]
- S7.2 `python -m askharry.chat` opens the `chat_cli` REPL; `--question "..."` answers once and exits. [T-cli-2]
- S7.3 Chat exits 1 with "run `python -m askharry.ingest` first" if the collection is missing or empty. [T-cli-3]

## S8. Acceptance (manual, live API; recorded in 05-test.md)
| Question | Must mention | Must cite |
| --- | --- | --- |
| Who introduced himself as Keeper of Keys and Grounds at Hogwarts? | Hagrid | book 1, ch. 4 |
| What is the name of the Weasleys' house? | the Burrow | book 2 |
| What does a Patronus protect against? | Dementors | book 3 |
| What is Harry's dentist's name? | says it doesn't know | none |

## Test rules
No live API calls in `pytest`. Use `DeterministicFakeEmbedding`, fake generators, a tmp Chroma dir,
and a 4-page fixture PDF with bookmarks that `conftest.py` generates using pymupdf. The fixture
contains no copyrighted text.
