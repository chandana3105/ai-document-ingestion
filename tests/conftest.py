import os
import sys

import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ingest  # noqa: E402
from config import settings  # noqa: E402
from status import StatusStore  # noqa: E402


class RecordingPublisher:
    """Stands in for Kafka: records every published event."""

    def __init__(self):
        self.events = []

    def publish(self, topic, key, event):
        self.events.append((topic, key, event))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Isolated dirs, fake embeddings (no model download) and a fresh status DB."""
    monkeypatch.setattr(settings, "documents_dir", str(tmp_path / "documents"))
    monkeypatch.setattr(settings, "vector_db_dir", str(tmp_path / "vector_db"))
    monkeypatch.setattr(settings, "status_db", str(tmp_path / "status.sqlite"))
    monkeypatch.setattr(settings, "chunk_size", 200)
    monkeypatch.setattr(settings, "chunk_overlap", 20)
    monkeypatch.setattr(ingest, "_embeddings", DeterministicFakeEmbedding(size=64))
    os.makedirs(settings.documents_dir)
    store = Chroma(collection_name=f"t{abs(hash(str(tmp_path)))}", persist_directory=settings.vector_db_dir,
                   embedding_function=ingest._embeddings)
    return {"dir": tmp_path, "store": store, "statuses": StatusStore(), "publisher": RecordingPublisher()}


def write_txt(directory, name, text):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


LONG_TEXT = " ".join(
    f"Section {i}: Kafka partitions keep events for one key in order, and consumer groups share partitions."
    for i in range(12)
)
