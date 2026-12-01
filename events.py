"""Kafka event schema and producer.

The API publishes a ``DocumentUploaded`` event for every upload; ingestion
workers consume it, and publish ``documents.ingested`` or ``documents.failed``
when done. Messages are keyed by ``doc_id`` so every event for one document
lands on the same partition, in order.
"""

import json
from datetime import datetime, timezone
from typing import Protocol

from pydantic import BaseModel, Field

from config import settings


class DocumentUploaded(BaseModel):
    doc_id: str
    filename: str
    path: str
    uploaded_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DocumentProcessed(BaseModel):
    doc_id: str
    filename: str
    status: str  # "ingested" or "failed"
    chunks: int | None = None
    error: str | None = None
    processed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class Publisher(Protocol):
    def publish(self, topic: str, key: str, event: BaseModel) -> None: ...


class KafkaPublisher:
    def __init__(self, bootstrap_servers: str | None = None):
        from confluent_kafka import Producer

        self._producer = Producer({
            "bootstrap.servers": bootstrap_servers or settings.kafka_bootstrap_servers,
            "enable.idempotence": True,   # no duplicates from producer retries
            "acks": "all",
        })

    def publish(self, topic: str, key: str, event: BaseModel) -> None:
        errors = []

        def on_delivery(err, msg):
            if err is not None:
                errors.append(err)

        self._producer.produce(topic, key=key.encode(), value=event.model_dump_json().encode(), on_delivery=on_delivery)
        self._producer.flush(10)
        if errors:
            raise RuntimeError(f"Kafka delivery failed: {errors[0]}")


def decode(raw: bytes) -> DocumentUploaded:
    return DocumentUploaded.model_validate(json.loads(raw))
