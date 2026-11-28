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

## Open items

- Review the draft question set, then evaluate chunk size and `top_k` with it.
- Known limitation, not yet measured: decorative first letters can be extracted on their own line, which splits a word.
- The "Copyright page" bookmark sits under book 7, so that page is indexed too.
