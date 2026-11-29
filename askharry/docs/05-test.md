# Phase 5: Test record

## Automated tests (no live API calls)

Run from the repo root on 2026-11-28:

```text
$ pytest askharry/tests -v
============================= 34 passed in 9.09s ==============================
```

OpenAI is not called: fake embeddings replace it in the store tests, and fake models or generators in the
chat tests. The tests generate their own fixture PDF, which has no copyrighted text. The loader contract
tests run against both registered loaders.

## Local dry run on the real PDF (no API calls)

Load, clean and chunk with the `pymupdf` loader and the shipped settings:

| Measure | Value |
| --- | --- |
| Pages loaded | 3,601 |
| Pages dropped (inside a book, under 20 characters) | 16 |
| Chunks | 9,076 (all ids unique) |
| Characters to embed | about 7.1 million (roughly 1.8 million tokens, estimated at 4 characters per token) |

A page containing "Keeper of Keys" is labelled book 1, chapter 4, PDF page 51.
The `pymupdf4llm` loader was tested on the fixture only, not on the real PDF.

`python -m askharry.chat --question "test"` without an index exits 1 and says to run ingest first.

## S8 acceptance (live API)

Run on 2026-11-28 with the shipped settings (`top_k: 5`, similarity search, `gpt-4o-mini`), each question once.

Live ingest: 3,601 pages loaded, 16 dropped, 9,076 chunks written in 72.1s.
A second run reported that nothing had changed and skipped indexing.

| Question | Result | What happened |
| --- | --- | --- |
| Keeper of Keys and Grounds | Pass | Answered Hagrid; cited book 1, ch. 4, p. 52. The answer repeated only "Keeper of Keys". |
| The Weasleys' house | **Fail** | Answered "I don't know." No book 2 page was among the retrieved sources. |
| Patronus | Pass, with a citation defect | Answered dementors; ch. 12, p. 771 matches a book 3 source, but the citation printed the word `book` instead of the title. |
| Harry's dentist | Pass | Answered "I don't know." and cited nothing. |

**Score: 3 of 4.**

## S8 rerun after the citation fix (2026-11-28)

The system prompt now tells the model to copy source labels exactly; the placeholder example is gone.
`pytest askharry/tests -q`: 35 passed (one new test guards the prompt).

Same shipped settings, each question once. **Score: 3 of 4.** Keeper of Keys and Patronus passed, and each
citation matched a retrieved label exactly. The dentist question passed with no citation. The Weasleys' house
still failed.

## Diagnosis: the Weasleys' house

- The text is indexed: 62 chunks contain "the Burrow" in that capitalisation.
- The passage that names the house on a sign (book 2, ch. 3, p. 308, chunk 0) ranks **14th** for the question.
  The first "the Burrow" chunk in that capitalisation ranks 15th. With `top_k: 5`, neither reaches the model.
- So the failure is in retrieval ranking. It is not caused by loading or by the model.

Temporary overrides (the config was not changed), with the new prompt, one run each:

| Search | `top_k` | Result |
| --- | --- | --- |
| similarity | 5 | I don't know |
| similarity | 10 | I don't know |
| similarity | 20 | **Correct**, cites book 2, ch. 3, p. 308 |
| similarity | 30 | **Correct**, same citation |
| mmr | 5 | I don't know |
| mmr | 10 | I don't know |

MMR retrieved a passage that mentions the Burrow (p. 334), but the model still did not answer.
The other three questions were not run with a larger `top_k`.

Also seen: a chunk on p. 316 starts "ife at the Burrow", with the first letter of "Life" missing there.
This confirms the decorative first letter limitation. It did not cause this failure.

## S8 rerun with `top_k: 20` (2026-11-28)

The author chose to raise `top_k` from 5 to 20 (config and spec). Same index, similarity search and
`gpt-4o-mini`, each question once. `pytest askharry/tests -q`: 35 passed.

| Question | Result | Citation |
| --- | --- | --- |
| Keeper of Keys and Grounds | Pass (Hagrid) | book 1, ch. 4, p. 52 |
| The Weasleys' house | Pass (The Burrow) | book 2, ch. 3, p. 308 |
| Patronus | Pass (dementors) | book 3, ch. 12, p. 771 |
| Harry's dentist | Pass ("I don't know.") | none |

**Score: 4 of 4.** Every citation matched a retrieved label exactly. The context was 17,274 to 19,111 characters
per question (roughly 4,300 to 4,800 tokens, estimated at 4 characters per token). Answers took 1.2 to 3.1s.

Caveat: `top_k: 20` was chosen by looking at one of these four questions, so this score does not show how well
it works on other questions. A larger question set is needed for that.

## Code review fixes (2026-11-28, no API calls)

The new tests failed before the code changes and pass after them.

```text
$ python -m pytest askharry/tests chat_cli/tests -q
57 passed in 10.02s
```

Local dry run on the real PDF (`pymupdf` loader, shipped settings): 3,601 pages loaded, 16 dropped,
9,077 chunks (all ids unique), book numbers 1 to 7. All 277 line-break hyphens were kept.
The live index and S8 results above come from before this change.

MMR on a temporary Chroma store with 200 fake passages and fake embeddings:

| `top_k` | MMR returned | Shared with similarity search |
| --- | --- | --- |
| 20 | 20 | 12 |
| 30 | 30 | 22 |

This shows that MMR now makes its own selection. It says nothing about answer quality.

## Code review fixes, second group (2026-11-28, no API calls)

```text
$ python -m pytest askharry/tests chat_cli/tests -q
64 passed in 13.70s
```

The S7.1 skipped-run test and the metadata key checks failed before their code changes. The tests for
existing behaviour passed at once, so each behaviour was broken temporarily:

| Break | Tests that failed |
| --- | --- |
| The index is always treated as current | the four re-index tests (T-store-4) |
| `batch_size` counts as an input | the `batch_size` test (T-store-4) |
| The REPL never starts | the REPL test (T-cli-2) |
| Ingest prints the API key | the key test (T-cfg-3) |

Loader refactor, real PDF with `pymupdf`: a SHA-256 over all chunk text and metadata was identical before
and after (3,601 pages, 9,077 chunks). `pymupdf4llm` was checked on the fixture PDF only.

## Code review fixes, optional cleanup (2026-11-29, no API calls)

```text
$ python -m pytest askharry/tests chat_cli/tests -q
66 passed in 26.54s
```

These changes should not alter behaviour. The two new tests (a non-book section after a book, and a dictionary
result without a renderer) passed before and after. Each failed when its behaviour was temporarily broken,
as did the existing async test when awaitables were not awaited.

Real PDF with `pymupdf`: the SHA-256 over all chunk text and metadata was identical before and after
(3,601 pages, 9,077 chunks).

## Second code review fixes (2026-11-29, no API calls)

```text
$ python -m pytest askharry/tests chat_cli/tests -q
77 passed in 37.61s
```

Before the code changes, the unreadable-PDF CLI test failed and `test_ingest.py` could not import
`UnreadableBookError`. The new collection test covers existing behaviour: it failed when the collection name
was temporarily left out of the saved settings.

Real PDF with `pymupdf`: the SHA-256 over all chunk text and metadata is unchanged (3,601 pages, 9,077 chunks).

## Test cleanup (2026-11-29, no API calls)

```text
$ python -m pytest askharry/tests chat_cli/tests -q
69 passed
```

There were 77 tests before. No application code changed. Each break below was temporary:

| Break | Retained tests that failed |
| --- | --- |
| Front matter is kept | T-load-1, both loaders (also checked before the removal) |
| Wrong fallback `book_no` | T-load-4 |
| Warning never logged | T-load-4 |
| Warning for a PDF without bookmarks | T-load-4 |
| Warning for a valid book | T-load-1 |
