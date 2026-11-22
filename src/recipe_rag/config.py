"""Shared configuration: constants and PostgreSQL connection-URL helpers."""

import os

# Embedding model used by the ingestion pipeline; must match retrieval.
EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBEDDING_DIMS = 1536

# Query-understanding LLM (small, used to split the user's sentence into filters).
DEFAULT_QUERY_MODEL = "deepseek/deepseek-v4.1-flash-1017"

# HNSW index search parameter (higher = more accurate, slower).
HNSW_EF_SEARCH = 400

# Embedding API retry/backoff.
MAX_RETRIES = 5
INITIAL_BACKOFF = 2.0  # seconds

# Rejection guardrails for the query API.
# Returned when a request is classified as irrelevant (off-topic / injection).
REFUSAL_MESSAGE = (
    "I can only help with recipe questions — searching, filtering, or answering "
    "questions about recipes."
)
# Hard cap on the length of a query string, to bound prompt/embedding cost.
MAX_QUERY_LENGTH = 500


def default_db_url() -> str:
    """Build the default PostgreSQL connection URL from env / defaults."""
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    user = os.environ.get("POSTGRES_USER", "raguser")
    password = os.environ.get("POSTGRES_PASSWORD", "local_dev_password")
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    dbname = os.environ.get("POSTGRES_DB", "ragdb")
    return f"postgresql://{user}:{password}@{host}:{port}/{dbname}"
