"""OpenRouter client and embedding helpers shared by ingest/search/api."""

import logging
import os
import time

import numpy as np
from openai import OpenAI

from .config import EMBEDDING_MODEL, INITIAL_BACKOFF, MAX_RETRIES

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def create_client() -> OpenAI:
    """Create an OpenRouter-backed OpenAI client.

    Raises RuntimeError if OPENROUTER_API_KEY is not set.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY environment variable is not set. "
            "export OPENROUTER_API_KEY='sk-or-v1-...'"
        )
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)


def embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Call the OpenRouter embeddings endpoint with retry + backoff on 429."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
            # Sort by index to preserve input order.
            sorted_data = sorted(resp.data, key=lambda d: d.index)
            return [d.embedding for d in sorted_data]
        except Exception as exc:
            status = getattr(exc, "status_code", None) or getattr(
                getattr(exc, "response", None), "status_code", None
            )
            if status == 429 and attempt < MAX_RETRIES:
                wait = INITIAL_BACKOFF * (2 ** (attempt - 1))
                logger.warning(
                    "Rate limited (429), retrying in %.0fs (attempt %d/%d)...",
                    wait,
                    attempt,
                    MAX_RETRIES,
                )
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Max retries exceeded on embeddings API call.")


def embed_query(client: OpenAI, text: str) -> np.ndarray:
    """Embed a single query string, returning a float32 numpy vector."""
    return np.array(embed_batch(client, [text])[0], dtype=np.float32)
