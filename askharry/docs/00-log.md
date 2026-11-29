# askharry: project log

A running record of decisions and progress. Newest entries go at the bottom.

## 2026-11-27: Plan, design and spec

- Goal: a RAG chatbot over the Harry Potter novels, built as plan → design → spec → build → test.
- The project was renamed from `hp_rag` to `askharry` and is treated as a separate project.
- OpenAI provides both models: `text-embedding-3-small` (embeddings) and `gpt-4o-mini` (chat).
- Wrote [01-plan.md](01-plan.md), [02-design.md](02-design.md) and [03-spec.md](03-spec.md). They await review.

## 2026-11-28: Record keeping and file name

- The source PDF is now `data/books/harrypotter_collection.pdf`.
- The blog is no longer a concern. Every phase is recorded in this directory.
- Added a `.gitignore` exception so that git no longer ignores this directory.

- Added a component flow diagram to [02-design.md](02-design.md), written to explain the design to blog readers.
  It replaces the earlier text sketch.

- The author reviewed and **approved** the design and spec. The build starts, tests first.
- Added `askharry/AGENTS.md` and a pointer to it in the root `AGENTS.md`.
- Built `core/`, `ingest/` and `chat/`. The tests were written first. Results are in [05-test.md](05-test.md).
- Changes found necessary during the build (design and spec updated to match):
  - `DocumentLoader` gained `dropped_pages`, so the CLI can report dropped pages while `load` still returns documents.
  - Added a `Cleaner` protocol, and `VectorStoreWriter.count()` to check the stored chunks.
  - Changed inputs now clear the collection before writing. Upserting alone would leave stale chunks.
  - Context formatting moved into the generator, which keeps `generate(question, documents)` as designed.
  - No header stripping: the PDF has no repeated page headers.

- The author approved the first live run. It first failed with `CERTIFICATE_VERIFY_FAILED`: Norton's HTTPS
  scanning re-signs connections with a root that Windows trusts but Python's bundle does not. Both CLIs now use
  the Windows certificate store through `truststore` (`core/certificates.py`). Verification stays on.
- Live ingest succeeded. S8 scored 3 of 4; see [05-test.md](05-test.md).

- Citation fix: replaced the `[book, ch. N, p. X]` example in the prompt (config and spec) with an instruction to
  copy source labels exactly. The live rerun produced exact labels.
- Diagnosed the Weasleys' house failure: the naming passage ranks 14th and `top_k` is 5. `top_k: 20` answered
  correctly in one run. MMR did not help. Search settings are unchanged.

- The author raised `top_k` to 20. S8 now scores 4 of 4 (one run each; see 05-test.md).

- Drafted the evaluation set in [06-question-set.md](06-question-set.md); answers checked by local text search.

## 2026-11-28: Fixes from the code review

- Hyphens: the cleaner removed ordinary hyphens at line breaks. The real PDF has 277 such breaks and no soft
  hyphens, so words like "black-haired" were being joined. Ordinary hyphens are now kept. A word split only for
  layout would keep its hyphen too; we chose this over guessing from a dictionary.
- Empty index: a PDF whose bookmarks named no book lost every page, and ingest then cleared the index.
  Such a PDF now loads like one without bookmarks. Any PDF with no chunks stops ingest before the index changes.
  This also blocks the other PDFs until that file is removed.
- MMR: `fetch_k` stayed at its default of 20, equal to `top_k`. It is now `4 × top_k`, with no new config key.
  The earlier "MMR did not help" runs used 20 candidates.
- `book_no` is now defined as the position within its PDF (spec only). Nothing uses it outside the loader,
  and numbering across files would need a title list or reliance on file order.

## 2026-11-28: Code review fixes, second group

- Tests added for S5.4 (now T-store-4), S7.2 (the REPL) and S1.4. The S1.4 test covers askharry's own code only.
  These cover existing behaviour, so each was checked by breaking that behaviour and seeing it fail.
- Metadata keys are now `TypedDict`s in `core/metadata.py`. They check nothing at run time, and no type checker
  is set up. The loader contract test compares the real keys with them.
- The two loader classes became one `TocPdfLoader` that takes a text extraction function. Registry names are
  unchanged.
- A skipped ingest now prints the four S7.1 lines, with zero counts for that run.

## 2026-11-29: Code review fixes, optional cleanup

- `TocPageLabeler` stores `BookLabels` (or nothing, outside a book) instead of a four-part tuple.
- `chat_cli`: removed a redundant async check and a repeated rendering call. The askharry test alias
  `chat_cli_main` is now `askharry_chat_main`.
- Left as they are:
  - The chat CLI imports `source_label` from `chat.generation`. It is a plain function used only within `chat/`.
  - Tests patch the registry's private `_items`. The alternative is app code that only tests would use.
  - `TocPdfLoader` creates its own `TocPageAssembler`, an internal helper with one implementation.
  - `chat_cli/` has no README or requirements file. The repo rule describes examples, and this is a library.

## 2026-11-29: Fixes from the second code review

- An empty or invalid PDF crashed ingest with a traceback. Loaders now raise `UnreadableBookError`, and ingest
  names the file and exits 1. Password-protected PDFs were not tested.
- A PDF with bookmarks but no book bookmark now logs a warning. A PDF where only some bookmarks match still
  skips the others without one.
- The collection-change test could pass even if the collection name were ignored. It now switches back to a
  collection whose chunk count already matches.
- Two tests were renamed to carry `T-ret-1` and `T-store-5`.
- Fixed the YAML header of `.claude/agents/code-improver.md`.
- Kept: the hyphen and `book_no` rules. Left as they are: the three minor code smells.

## 2026-11-29: Test cleanup

- Test helpers moved from `conftest.py` to `tests/helpers.py`, so `conftest.py` holds only fixtures.
- Removed `test_load_3_front_matter_is_skipped`; T-load-1 already excludes the front matter page.
- Merged three overlapping T-load-4 tests into one. The no-warning check for a valid book moved to T-load-1.
- Found, not fixed: a normal ingest crashes if `manifest.json` is not valid JSON. `--rebuild` does not read it.

## Open items

- The saved index predates the hyphen fix. A normal ingest skips it, so it needs `--rebuild` (a paid API call).
- MMR has not been rerun against the live questions since the `fetch_k` change.
- Review the draft question set, then evaluate chunk size and `top_k` with it.
- Known limitation, not yet measured: decorative first letters can be extracted on their own line, which splits a word.
- The "Copyright page" bookmark sits under book 7, so that page is indexed too.
