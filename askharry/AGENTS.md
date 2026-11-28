# AGENTS.md: askharry

A RAG chatbot over the Harry Potter novels. These rules add to the root `AGENTS.md`
(secrets, tests first, no live API calls in tests, show evidence).
The root file's "Agent Trace" sections (milestones, trace contract, recorder rules) do not apply here.

## Docs first

- Read `docs/01-plan.md`, `docs/02-design.md` and `docs/03-spec.md` before changing code.
- A behaviour change updates the spec in the same change.
- Log decisions in `docs/00-log.md` and test evidence in `docs/05-test.md`.

## Architecture

- `ingest/` and `chat/` never import each other. They share `core/`, `config.yaml` and the Chroma collection.
- Only the two `container.py` files choose concrete classes. Everything else depends on `core/protocols.py`.
- Add a loader or provider by registering it, without `if/elif` chains.
- Every registered loader must pass the shared contract test.

## Commands (from the repo root)

```bash
pip install -r askharry/requirements.txt
pytest askharry/tests -q
python -m askharry.ingest            # calls the embeddings API
python -m askharry.chat              # calls the embeddings and chat APIs
```

## Safety

- Never commit anything under `askharry/data/` (copyrighted PDF and search index).
- Test fixtures and docs contain no long passages from the books.
- Ask the author before a live `ingest` or `chat` run: it costs money and sends book text to OpenAI.

## Dependency

The terminal UI comes from the repo's shared `chat_cli/` package.
