# AI-Powered Document Ingestion Pipeline

An event-driven document ingestion service. Documents are uploaded through a FastAPI endpoint, queued on **Kafka**, and embedded by independent workers into a Chroma vector store. An **MCP server** gives LLM agents (Claude Desktop, Claude Code, any MCP client) tool access to the ingested documents, and a streaming RAG chat API answers questions with OpenAI or Claude.

```
                 POST /documents                 documents.uploaded
  client ──────────────────────────▶ FastAPI ───────────────────────▶ Kafka
                 202 + doc_id           │                               │
                                        │ status: queued                │ consumer group
                                        ▼                               ▼
                                  status store ◀──── processing ── worker(s) ── chunk + embed ──▶ Chroma
                                   (SQLite)          ingested/failed     │                          ▲
                                        ▲                                ▼                          │
  GET /documents/{id} ──────────────────┘                documents.ingested / documents.failed      │
                                                                                                    │
  LLM agent ── MCP (stdio) ──▶ mcp_server.py: search_documents · read_document · list/get ──────────┘
  client ── POST /chat (SSE) ──▶ MMR retrieval + Claude / OpenAI
```

## Design

- **Asynchronous ingestion.** Uploads return `202 Accepted` with a `doc_id` immediately; embedding happens in workers, so slow PDFs never block the API.
- **Horizontal scaling.** Workers share a Kafka consumer group; run more of them and Kafka splits the topic's partitions between them. Events are keyed by `doc_id`, so all events for one document stay in order on one partition.
- **At-least-once, idempotent.** Workers commit their Kafka offset only after a document is stored. A crash mid-document means redelivery, and `ingest_file` deletes the document's previous chunks before writing deterministic chunk ids (`<doc_id>:<n>`), so reprocessing never duplicates chunks.
- **Failures are data, not crashes.** Unreadable, empty or unsupported files are marked `failed` with the error and published to `documents.failed`; the worker keeps consuming.
- **Idempotent producer.** The Kafka producer uses `enable.idempotence` and `acks=all`. If the broker is down, the upload returns `503` and the document is marked failed rather than silently lost.

## MCP tools

| Tool | What it does |
|------|-------------|
| `search_documents(query, k, doc_id?)` | MMR semantic search; returns passages with source file, `doc_id` and chunk index for citation |
| `list_documents(status?)` | Uploaded documents and their ingestion status |
| `get_document(doc_id)` | Status, chunk count and error for one document |
| `read_document(doc_id)` | The document's ingested chunks in order |

Add it to an MCP client, e.g. Claude Desktop's `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "documents": {
      "command": "/path/to/venv/bin/python",
      "args": ["mcp_server.py"],
      "cwd": "/path/to/ai-document-ingestion"
    }
  }
}
```

## API

| Endpoint | Purpose |
|----------|---------|
| `POST /documents` | Upload a `.pdf`, `.docx` or `.txt` (multipart); returns `202` with `doc_id` |
| `GET /documents/{doc_id}` | `queued` → `processing` → `ingested` / `failed`, with chunk count or error |
| `GET /documents?status=` | All documents and their status |
| `POST /chat` | Streams an answer (Server-Sent Events) using MMR retrieval + Claude or OpenAI |
| `GET /sources` | Source files present in the vector store |
| `POST /ingest` | Batch path: synchronously ingest everything in `documents/` |

## Run it

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # add ANTHROPIC_API_KEY / OPENAI_API_KEY for /chat

docker compose up -d                 # single-node Kafka (KRaft) on localhost:9092
python worker.py                     # in one terminal (start more for parallelism)
uvicorn api:app --port 8000          # in another

curl -F "file=@report.pdf" http://localhost:8000/documents
curl http://localhost:8000/documents/<doc_id>
python mcp_server.py                 # or let your MCP client launch it
```

## Tests

```bash
pytest
```

The suite runs offline: Kafka is replaced by a recording publisher and embeddings by a deterministic fake. It covers the worker's success and failure paths, redelivery idempotency, upload validation, queue outage (`503`), the upload → worker flow through the real FastAPI app, and every MCP tool.

## Stack

Python · FastAPI · Kafka (confluent-kafka) · MCP (Python SDK) · Chroma · sentence-transformers · LangChain · Claude API · OpenAI API · SQLite · Docker · pytest
