"""Builds clients from settings; shared by the API and the MCP server.

Kept out of app.main because importing that module creates the web app and sends
logs to stdout, which the MCP server needs for its protocol.
"""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from app.config import Settings, get_settings
from app.embeddings import (
    EmbeddingsClient,
    EmbeddingsNotConfiguredError,
    VoyageEmbeddingsClient,
)
from app.repository import PostgresPostingRepository, PostingRepository


@lru_cache
def _voyage_client(api_key: str, model: str) -> VoyageEmbeddingsClient:
    return VoyageEmbeddingsClient(api_key=api_key, model=model)


def get_embeddings_client(
    settings: Annotated[Settings, Depends(get_settings)],
) -> EmbeddingsClient:
    if settings.embedding_api_key is None or not settings.embedding_api_key.get_secret_value():
        raise EmbeddingsNotConfiguredError("embeddings API key is not configured")
    return _voyage_client(settings.embedding_api_key.get_secret_value(), settings.embedding_model)


def get_repository(settings: Annotated[Settings, Depends(get_settings)]) -> PostingRepository:
    return PostgresPostingRepository(settings.database_url.get_secret_value())


def get_read_only_repository(settings: Settings) -> PostingRepository:
    return PostgresPostingRepository(settings.database_url.get_secret_value(), read_only=True)
