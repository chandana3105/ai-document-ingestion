import os

import docx
import fitz
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

from config import settings

load_dotenv()


def read_pdf(file_path: str) -> tuple[str, dict]:
    pages = []
    with fitz.open(file_path) as pdf:
        page_count = len(pdf)
        for page in pdf:
            pages.append(page.get_text())
    return "\n\n".join(pages), {"page_count": page_count}


def read_docx(file_path: str) -> tuple[str, dict]:
    doc = docx.Document(file_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs), {}


def read_txt(file_path: str) -> tuple[str, dict]:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read(), {}


READERS = {
    ".pdf": read_pdf,
    ".docx": read_docx,
    ".txt": read_txt,
}

_embeddings = None


def get_embeddings():
    """Load the embedding model once per process (it is slow to load)."""
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        _embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return _embeddings


def get_store() -> Chroma:
    return Chroma(persist_directory=settings.vector_db_dir, embedding_function=get_embeddings())


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


def load_file(file_path: str, extra_metadata: dict | None = None) -> Document:
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in READERS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(READERS)}")
    text, meta = READERS[ext](file_path)
    if not text.strip():
        raise ValueError(f"No extractable text in {os.path.basename(file_path)}")
    return Document(
        page_content=text,
        metadata={"source": os.path.basename(file_path), "path": file_path, **meta, **(extra_metadata or {})},
    )


def ingest_file(file_path: str, doc_id: str, store: Chroma | None = None) -> int:
    """Chunk, embed and store one file. Returns the number of chunks.

    Chunk ids are derived from ``doc_id``, and any earlier chunks for the same
    document are deleted first, so re-processing an event (Kafka delivers at
    least once) replaces the document instead of duplicating it.
    """
    store = store or get_store()
    document = load_file(file_path, {"doc_id": doc_id})
    chunks = _splitter().split_documents([document])
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    existing = store.get(where={"doc_id": doc_id})
    if existing["ids"]:
        store.delete(ids=existing["ids"])
    store.add_documents(chunks, ids=[f"{doc_id}:{i}" for i in range(len(chunks))])
    return len(chunks)


def load_documents() -> list[Document]:
    files = [
        f for f in os.listdir(settings.documents_dir)
        if os.path.splitext(f)[1].lower() in READERS
    ]
    return [load_file(os.path.join(settings.documents_dir, f)) for f in tqdm(files, desc="Loading documents")]


def ingest(documents_dir: str | None = None) -> int:
    """Bulk-ingest every supported file in a directory (the batch path)."""
    if documents_dir:
        settings.documents_dir = documents_dir

    print(f"Loading documents from '{settings.documents_dir}'...")
    documents = load_documents()

    if not documents:
        print("No supported documents found (.pdf, .docx, .txt).")
        return 0

    print(f"Splitting {len(documents)} document(s) into chunks...")
    chunks = _splitter().split_documents(documents)
    print(f"  Created {len(chunks)} chunks.")

    print("Embedding and storing chunks...")
    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=settings.vector_db_dir,
    )

    print(f"Done. Vector DB saved to '{settings.vector_db_dir}'.")
    return len(chunks)


if __name__ == "__main__":
    ingest()
