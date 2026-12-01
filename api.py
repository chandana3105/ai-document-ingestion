# FastAPI REST interface for the RAG pipeline.

import asyncio
import json
import os
import uuid
from typing import AsyncGenerator, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import settings
from events import DocumentUploaded, KafkaPublisher, Publisher
from ingest import READERS, ingest
from search import SearchEngine
from status import StatusStore

load_dotenv()

app = FastAPI(
    title="AI Document Ingestion API",
    description="Event-driven document ingestion (Kafka) with a RAG chat API over OpenAI and Claude.",
    version="2.0.0",
)

_publisher: Publisher | None = None
_statuses: StatusStore | None = None


def get_publisher() -> Publisher:
    global _publisher
    if _publisher is None:
        _publisher = KafkaPublisher()
    return _publisher


def get_statuses() -> StatusStore:
    global _statuses
    if _statuses is None:
        _statuses = StatusStore()
    return _statuses

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine: SearchEngine | None = None


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        if not os.path.exists(settings.vector_db_dir):
            raise HTTPException(
                status_code=400,
                detail="Vector DB not found. POST /ingest first.",
            )
        _engine = SearchEngine()
    return _engine


# Models

class IngestResponse(BaseModel):
    chunks_created: int
    documents_dir: str


class ChatRequest(BaseModel):
    question: str
    provider: Literal["openai", "claude"] | None = None
    k: int | None = Field(default=None, ge=1, description="Number of chunks to retrieve (min 1)")


# Routes

@app.get("/health")
def health():
    return {
        "status": "ok",
        "vector_db_ready": os.path.exists(settings.vector_db_dir),
        "default_provider": settings.llm_provider,
    }


class UploadAccepted(BaseModel):
    doc_id: str
    filename: str
    status: str


@app.post("/documents", response_model=UploadAccepted, status_code=202)
async def upload_document(file: UploadFile = File(...)):
    """Accept a document and queue it for ingestion.

    The file is saved and a `documents.uploaded` event is published to Kafka;
    a worker embeds it asynchronously. Poll `GET /documents/{doc_id}` for status.
    """
    filename = os.path.basename(file.filename or "")
    ext = os.path.splitext(filename)[1].lower()
    if ext not in READERS:
        raise HTTPException(status_code=415, detail=f"Unsupported file type '{ext}'. Supported: {', '.join(READERS)}")

    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File larger than {settings.max_upload_mb} MB")

    doc_id = uuid.uuid4().hex
    os.makedirs(settings.documents_dir, exist_ok=True)
    path = os.path.join(settings.documents_dir, f"{doc_id}{ext}")
    with open(path, "wb") as f:
        f.write(data)

    statuses = get_statuses()
    statuses.set(doc_id, filename, "queued")
    try:
        get_publisher().publish(settings.kafka_topic_uploaded, doc_id,
                                DocumentUploaded(doc_id=doc_id, filename=filename, path=path))
    except Exception as exc:  # noqa: BLE001
        statuses.set(doc_id, filename, "failed", error=f"could not queue: {exc}")
        raise HTTPException(status_code=503, detail="Ingestion queue unavailable") from exc

    global _engine
    _engine = None  # pick up new chunks on the next query
    return UploadAccepted(doc_id=doc_id, filename=filename, status="queued")


@app.get("/documents/{doc_id}")
def document_status(doc_id: str):
    "Ingestion status of one uploaded document: queued, processing, ingested or failed."
    record = get_statuses().get(doc_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Unknown doc_id")
    return record


@app.get("/documents")
def list_documents(status: str | None = None):
    "All uploaded documents and their ingestion status."
    return {"documents": get_statuses().list(status)}


@app.post("/ingest", response_model=IngestResponse)
def run_ingest():
    "Batch path: embed every document in the configured documents directory synchronously."
    global _engine
    _engine = None  
    chunks = ingest()
    return IngestResponse(chunks_created=chunks, documents_dir=settings.documents_dir)


class ChatResponse(BaseModel):
    text: str


@app.post(
    "/chat",
    responses={
        200: {
            "description": "Server-Sent Events stream. Each event is `data: {\"text\": \"...\"}`. Ends with `data: [DONE]`.",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
async def chat(req: ChatRequest):
    "Stream an answer using MMR retrieval + the selected LLM provider."
    engine = get_engine()
    provider = req.provider or settings.llm_provider

    async def event_stream() -> AsyncGenerator[str, None]:
        loop = asyncio.get_event_loop()

        def generate():
            return list(engine.ask(req.question, provider=provider, k=req.k))

        chunks = await loop.run_in_executor(None, generate)
        for chunk in chunks:
            yield f"data: {json.dumps({'text': chunk})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/sources")
def list_sources():
    " List all ingested document sources in the vector store."
    engine = get_engine()
    collection = engine._store.get()
    sources = sorted({
        m.get("source", "unknown")
        for m in collection.get("metadatas", [])
    })
    return {"sources": sources, "count": len(sources)}
