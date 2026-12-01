"""Kafka consumer that ingests uploaded documents.

Run one or more of these (same consumer group) to scale ingestion
horizontally; Kafka spreads partitions across them.

    python worker.py
"""

import logging
import signal

from config import settings
from events import DocumentProcessed, DocumentUploaded, KafkaPublisher, Publisher, decode
from ingest import ingest_file
from status import StatusStore

log = logging.getLogger("worker")


def handle_event(event: DocumentUploaded, statuses: StatusStore, publisher: Publisher, store=None) -> DocumentProcessed:
    """Ingest one uploaded document, record its status and publish the outcome.

    Bad documents (unreadable, unsupported, empty) are recorded as failed and
    sent to the failed topic instead of crashing the worker.
    """
    statuses.set(event.doc_id, event.filename, "processing")
    try:
        chunks = ingest_file(event.path, event.doc_id, store=store)
    except Exception as exc:  # noqa: BLE001 - any per-document error is a failed document
        log.warning("failed %s (%s): %s", event.doc_id, event.filename, exc)
        statuses.set(event.doc_id, event.filename, "failed", error=str(exc))
        result = DocumentProcessed(doc_id=event.doc_id, filename=event.filename, status="failed", error=str(exc))
        publisher.publish(settings.kafka_topic_failed, event.doc_id, result)
        return result

    statuses.set(event.doc_id, event.filename, "ingested", chunks=chunks)
    result = DocumentProcessed(doc_id=event.doc_id, filename=event.filename, status="ingested", chunks=chunks)
    publisher.publish(settings.kafka_topic_ingested, event.doc_id, result)
    log.info("ingested %s (%s): %d chunks", event.doc_id, event.filename, chunks)
    return result


def run() -> None:
    from confluent_kafka import Consumer

    consumer = Consumer({
        "bootstrap.servers": settings.kafka_bootstrap_servers,
        "group.id": settings.kafka_consumer_group,
        "auto.offset.reset": "earliest",
        # Commit only after a document is processed: a crash mid-document means
        # it is redelivered, and ingest_file is idempotent per doc_id.
        "enable.auto.commit": False,
    })
    consumer.subscribe([settings.kafka_topic_uploaded])
    publisher = KafkaPublisher()
    statuses = StatusStore()

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    log.info("consuming %s on %s", settings.kafka_topic_uploaded, settings.kafka_bootstrap_servers)
    try:
        while not stopping:
            msg = consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                log.error("kafka error: %s", msg.error())
                continue
            try:
                event = decode(msg.value())
            except Exception as exc:  # noqa: BLE001
                log.error("skipping malformed event at offset %s: %s", msg.offset(), exc)
            else:
                handle_event(event, statuses, publisher)
            consumer.commit(message=msg, asynchronous=False)
    finally:
        consumer.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run()
