# Swift Text Solver

Local-first toolkit for indexing documents and answering questions with semantic search. It chunks text, embeds with [sentence-transformers](https://www.sbert.net/), stores vectors on disk, and exposes a CLI plus a small HTTP API.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Index documents

Point at a file or directory (recursively picks up `.txt`, `.md`, `.pdf`):

```bash
python -m swift_text_solver index ./my_docs --store ./data/index.npz
```

## Query from the CLI

```bash
python -m swift_text_solver query "What is the refund policy?" --store ./data/index.npz
```

## Run the API server

```bash
python -m swift_text_solver serve --store ./data/index.npz --host 127.0.0.1 --port 8765
```

Endpoints:

- `GET /health` — readiness
- `POST /search` — JSON body: `{"query": "...", "top_k": 5}`
- `POST /answer` — JSON body: `{"query": "...", "top_k": 5, "answer_sentences": 3}` (extractive answer from retrieved passages)

## Configuration

| Env var | Effect |
| --- | --- |
| `SWIFT_TEXT_SOLVER_LOG_LEVEL` | Logging level (default: `INFO`) |
| `SWIFT_TEXT_SOLVER_EMBED_MODEL` | Sentence-transformers model id (default: `all-MiniLM-L6-v2`) |

## License

MIT — see `LICENSE`.
