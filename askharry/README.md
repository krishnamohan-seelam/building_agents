# askharry

A RAG chatbot over the Harry Potter novels that cites the book, chapter and page.

## Setup

From the repo root:

```bash
pip install -r askharry/requirements.txt
```

Put your PDF in `askharry/data/books/` (ignored by git) and set `OPENAI_API_KEY` in `.env`.

## Run

```bash
python -m askharry.ingest     # build the index; skipped if nothing changed (--rebuild forces it)
python -m askharry.chat       # interactive chat
python -m askharry.chat --question "What does a Patronus protect against?"
```

Both commands call the OpenAI API, which costs money. Settings are in `config.yaml`.

## Test

```bash
pytest askharry/tests -q      # no API key needed
```

## Docs

[log](docs/00-log.md) · [plan](docs/01-plan.md) · [design](docs/02-design.md) ·
[spec](docs/03-spec.md) · [tests](docs/05-test.md) · [question set](docs/06-question-set.md)
