from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    documents_dir: str = "documents"
    vector_db_dir: str = "vector_db"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    embedding_model: str = "all-MiniLM-L6-v2"
    openai_chat_model: str = "gpt-4o-mini"
    claude_model: str = "claude-haiku-4-5"
    retrieval_k: int = 5
    llm_provider: str = "claude"

    # Event-driven ingestion
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_uploaded: str = "documents.uploaded"
    kafka_topic_ingested: str = "documents.ingested"
    kafka_topic_failed: str = "documents.failed"
    kafka_consumer_group: str = "ingestion-workers"
    status_db: str = "ingestion_status.sqlite"
    max_upload_mb: int = 25

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
