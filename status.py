"""Per-document ingestion status, shared by the API, the worker and the MCP server."""

import sqlite3
from datetime import datetime, timezone

from config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    status      TEXT NOT NULL,          -- queued | processing | ingested | failed
    chunks      INTEGER,
    error       TEXT,
    updated_at  TEXT NOT NULL
)
"""


class StatusStore:
    def __init__(self, path: str | None = None):
        self.path = path or settings.status_db
        with self._connect() as conn:
            conn.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def set(self, doc_id: str, filename: str, status: str, chunks: int | None = None, error: str | None = None):
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO documents (doc_id, filename, status, chunks, error, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(doc_id) DO UPDATE SET
                     status = excluded.status, chunks = excluded.chunks,
                     error = excluded.error, updated_at = excluded.updated_at""",
                (doc_id, filename, status, chunks, error, now),
            )

    def get(self, doc_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def list(self, status: str | None = None) -> list[dict]:
        query, args = "SELECT * FROM documents", ()
        if status:
            query, args = query + " WHERE status = ?", (status,)
        with self._connect() as conn:
            rows = conn.execute(query + " ORDER BY updated_at DESC", args).fetchall()
        return [dict(r) for r in rows]
