# AI-Powered Document Ingestion Pipeline

This service takes in documents, turns them into searchable chunks, and makes them available to people through a chat API and to LLM agents through an MCP server.

Uploads go through a FastAPI endpoint. Instead of processing the file right away, the API saves it and puts an event on Kafka. Separate worker processes pick up those events, split each document into chunks, embed them, and store them in a Chroma vector database. You can check on any document's progress while that happens.

## How a document moves through the system

1. A client uploads a PDF, Word or text file to `POST /documents`. The API saves it, marks it as queued, publishes a `documents.uploaded` event to Kafka, and immediately returns a `doc_id`.
2. A worker reads the event, marks the document as processing, then chunks and embeds it into Chroma.
3. When it finishes, the worker marks the document as ingested (or failed, with the error) and publishes the result to `documents.ingested` or `documents.failed`.
4. The document is now searchable through `POST /chat` and through the MCP tools.

## Design decisions

**Uploads don't wait for embedding.** The API answers with 202 Accepted straight away, so a large PDF never ties up a request.

**Workers scale out.** All workers share one Kafka consumer group, so starting more of them spreads the work across the topic's partitions. Events are keyed by `doc_id`, which keeps everything about one document in order on a single partition.

**Reprocessing is safe.** A worker only commits its Kafka offset after a document is stored. If it crashes halfway, the event is delivered again. To make that harmless, each document's chunks get fixed ids (`doc_id:0`, `doc_id:1` and so on) and any old chunks are deleted first, so a second pass replaces the document instead of duplicating it.

**Bad files don't stop the worker.** An empty, unreadable or unsupported file is marked as failed with the reason and sent to the failed topic, and the worker moves on to the next event.

**Nothing gets lost quietly.** The Kafka producer runs with idempotence on and waits for all replicas to acknowledge. If Kafka is down, the upload returns 503 and the document is marked as failed rather than disappearing.

## MCP tools

The MCP server lets an LLM agent work with the ingested documents directly.

| Tool | What it does |
|------|-------------|
| `search_documents(query, k, doc_id)` | Semantic search, returning passages with the source file, doc_id and chunk number so the agent can cite them |
| `list_documents(status)` | Lists uploaded documents and their status |
| `get_document(doc_id)` | Status, chunk count and any error for one document |
| `read_document(doc_id)` | All of a document's chunks in order |

To use it from an MCP client, point the client at `mcp_server.py`. For example, in a desktop client's config file:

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

| Endpoint | What it does |
|----------|---------|
| `POST /documents` | Upload a .pdf, .docx or .txt file. Returns 202 and a doc_id |
| `GET /documents/{doc_id}` | Status of one document: queued, processing, ingested or failed |
| `GET /documents` | Every document and its status, optionally filtered by status |
| `POST /chat` | Streams an answer using retrieval over the documents, with OpenAI or Claude |
| `GET /sources` | Source files that are in the vector store |
| `POST /ingest` | Older batch mode that ingests everything in the documents folder in one go |

## Running it

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # add OpenAI or Anthropic keys if you want to use /chat
```

Start Kafka (a single local broker in Docker), then a worker and the API in separate terminals:

```bash
docker compose up -d
python worker.py
uvicorn api:app --port 8000
```

Upload a file and check on it:

```bash
curl -F "file=@report.pdf" http://localhost:8000/documents
curl http://localhost:8000/documents/<doc_id>
```

Run `python mcp_server.py` to start the MCP server yourself, or let your MCP client start it.

## Tests

```bash
pytest
```

The tests don't need Kafka or a downloaded model. Kafka is replaced with a stand-in that records what was published, and embeddings with a small deterministic fake. They cover a successful ingest, a failed one, reprocessing the same event twice, upload validation, what happens when Kafka is unreachable, the full path from upload through the worker, and each MCP tool. I also ran the whole thing end to end against a real Kafka broker in Docker.

## Built with

Python, FastAPI, Kafka (confluent-kafka), the MCP Python SDK, Chroma, sentence-transformers, LangChain, the Anthropic and OpenAI APIs, SQLite, Docker and pytest.
