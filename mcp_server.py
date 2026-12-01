"""MCP server that gives LLM agents tool access to the ingested documents.

Tools:
  search_documents  semantic search over ingested chunks (MMR), with sources
  list_documents    uploaded documents and their ingestion status
  get_document      status and chunk count for one document
  read_document     the full ingested text of one document, in chunk order

Run over stdio (for Claude Desktop, Claude Code and other MCP clients):
    python mcp_server.py
"""

from mcp.server.mcpserver import MCPServer

from ingest import get_store
from status import StatusStore

mcp = MCPServer("document-ingestion")

_store = None


def store():
    global _store
    if _store is None:
        _store = get_store()
    return _store


@mcp.tool()
def search_documents(query: str, k: int = 5, doc_id: str | None = None) -> list[dict]:
    """Search ingested documents for passages relevant to a query.

    Args:
        query: what to look for, in natural language.
        k: number of passages to return (1-20).
        doc_id: optional, restrict the search to one document.

    Returns passages with their source filename, doc_id and chunk index, so
    answers can cite where each fact came from.
    """
    k = max(1, min(k, 20))
    kwargs = {"filter": {"doc_id": doc_id}} if doc_id else {}
    docs = store().max_marginal_relevance_search(query, k=k, **kwargs)
    return [
        {
            "text": d.page_content,
            "source": d.metadata.get("source"),
            "doc_id": d.metadata.get("doc_id"),
            "chunk_index": d.metadata.get("chunk_index"),
        }
        for d in docs
    ]


@mcp.tool()
def list_documents(status: str | None = None) -> list[dict]:
    """List uploaded documents with their ingestion status.

    Args:
        status: optional filter: queued, processing, ingested or failed.
    """
    return StatusStore().list(status)


@mcp.tool()
def get_document(doc_id: str) -> dict:
    """Get the ingestion status, chunk count and any error for one document."""
    record = StatusStore().get(doc_id)
    if record is None:
        raise ValueError(f"Unknown doc_id: {doc_id}")
    return record


@mcp.tool()
def read_document(doc_id: str, max_chars: int = 20000) -> str:
    """Return the ingested chunks of one document, in order.

    Consecutive chunks overlap by up to the configured chunk overlap, so some
    text appears twice at chunk boundaries.

    Args:
        doc_id: the document to read.
        max_chars: cap on the returned text length.
    """
    got = store().get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
    if not got["ids"]:
        raise ValueError(f"No ingested chunks for doc_id: {doc_id}")
    parts = sorted(zip(got["metadatas"], got["documents"]), key=lambda p: p[0].get("chunk_index", 0))
    text = "\n\n".join(f"[chunk {m.get('chunk_index', i)}]\n{t}" for i, (m, t) in enumerate(parts))
    return text[:max_chars]


if __name__ == "__main__":
    mcp.run()
