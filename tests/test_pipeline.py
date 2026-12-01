"""Event flow tests: upload -> Kafka event -> worker -> vector store + status."""

import io

import pytest
from fastapi.testclient import TestClient

import api
import mcp_server
from config import settings
from events import DocumentUploaded
from ingest import ingest_file
from tests.conftest import LONG_TEXT, write_txt
from worker import handle_event


def test_worker_ingests_document_and_publishes_success(workspace):
    path = write_txt(settings.documents_dir, "notes.txt", LONG_TEXT)
    event = DocumentUploaded(doc_id="doc1", filename="notes.txt", path=path)

    result = handle_event(event, workspace["statuses"], workspace["publisher"], store=workspace["store"])

    assert result.status == "ingested" and result.chunks > 1
    assert workspace["statuses"].get("doc1")["status"] == "ingested"
    topic, key, published = workspace["publisher"].events[-1]
    assert (topic, key, published.status) == (settings.kafka_topic_ingested, "doc1", "ingested")
    assert len(workspace["store"].get(where={"doc_id": "doc1"})["ids"]) == result.chunks


def test_redelivered_event_does_not_duplicate_chunks(workspace):
    """Kafka is at-least-once: processing the same event twice must be safe."""
    path = write_txt(settings.documents_dir, "notes.txt", LONG_TEXT)
    first = ingest_file(path, "doc1", store=workspace["store"])
    second = ingest_file(path, "doc1", store=workspace["store"])

    assert first == second
    assert len(workspace["store"].get(where={"doc_id": "doc1"})["ids"]) == first


def test_bad_document_goes_to_failed_topic_without_crashing(workspace):
    path = write_txt(settings.documents_dir, "empty.txt", "   ")
    event = DocumentUploaded(doc_id="bad", filename="empty.txt", path=path)

    result = handle_event(event, workspace["statuses"], workspace["publisher"], store=workspace["store"])

    assert result.status == "failed"
    record = workspace["statuses"].get("bad")
    assert record["status"] == "failed" and "No extractable text" in record["error"]
    assert workspace["publisher"].events[-1][0] == settings.kafka_topic_failed


@pytest.fixture
def client(workspace, monkeypatch):
    monkeypatch.setattr(api, "_publisher", workspace["publisher"])
    monkeypatch.setattr(api, "_statuses", workspace["statuses"])
    return TestClient(api.app)


def test_upload_publishes_event_and_returns_202(client, workspace):
    resp = client.post("/documents", files={"file": ("report.txt", io.BytesIO(LONG_TEXT.encode()), "text/plain")})

    assert resp.status_code == 202
    doc_id = resp.json()["doc_id"]
    topic, key, event = workspace["publisher"].events[-1]
    assert topic == settings.kafka_topic_uploaded and key == doc_id and event.filename == "report.txt"
    assert client.get(f"/documents/{doc_id}").json()["status"] == "queued"


def test_upload_then_worker_end_to_end(client, workspace):
    resp = client.post("/documents", files={"file": ("report.txt", io.BytesIO(LONG_TEXT.encode()), "text/plain")})
    doc_id = resp.json()["doc_id"]
    _, _, event = workspace["publisher"].events[-1]

    handle_event(event, workspace["statuses"], workspace["publisher"], store=workspace["store"])

    status = client.get(f"/documents/{doc_id}").json()
    assert status["status"] == "ingested" and status["chunks"] > 1


def test_upload_rejects_unsupported_type(client, workspace):
    resp = client.post("/documents", files={"file": ("image.png", io.BytesIO(b"\x89PNG"), "image/png")})
    assert resp.status_code == 415
    assert workspace["publisher"].events == []


def test_upload_reports_queue_outage(client, monkeypatch):
    class Down:
        def publish(self, *a, **k):
            raise RuntimeError("broker unreachable")

    monkeypatch.setattr(api, "_publisher", Down())
    resp = client.post("/documents", files={"file": ("a.txt", io.BytesIO(b"hello world"), "text/plain")})
    assert resp.status_code == 503


def test_unknown_doc_id_is_404(client):
    assert client.get("/documents/nope").status_code == 404


# MCP tools


@pytest.fixture
def mcp_ready(workspace, monkeypatch):
    path = write_txt(settings.documents_dir, "kafka.txt", LONG_TEXT)
    handle_event(DocumentUploaded(doc_id="k1", filename="kafka.txt", path=path),
                 workspace["statuses"], workspace["publisher"], store=workspace["store"])
    monkeypatch.setattr(mcp_server, "_store", workspace["store"])
    return workspace


def test_mcp_tools_are_registered():
    import asyncio

    names = {t.name for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert names == {"search_documents", "list_documents", "get_document", "read_document"}


def test_mcp_search_returns_cited_passages(mcp_ready):
    hits = mcp_server.search_documents("consumer groups", k=3)
    assert len(hits) == 3
    assert all(h["source"] == "kafka.txt" and h["doc_id"] == "k1" for h in hits)


def test_mcp_list_get_and_read(mcp_ready):
    assert [d["doc_id"] for d in mcp_server.list_documents("ingested")] == ["k1"]
    assert mcp_server.get_document("k1")["status"] == "ingested"
    text = mcp_server.read_document("k1")
    assert text.startswith("[chunk 0]") and "Section 0" in text and "Section 11" in text
    with pytest.raises(ValueError):
        mcp_server.get_document("missing")
