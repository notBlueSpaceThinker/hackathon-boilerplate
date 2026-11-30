import logging
from functools import lru_cache

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.embeddings import MockEmbedding
from llama_index.embeddings.openai_like import OpenAILikeEmbedding

from src.config.settings import settings

logger = logging.getLogger(__name__)


@lru_cache
def get_emb() -> BaseEmbedding:
    if settings.is_embedding_mock:
        logger.warning("Using mock Embedding model")
        return MockEmbedding(embed_dim=settings.embedding.embed_dim)

    emb_params = settings.embedding.model_dump(exclude={"url", "embed_dim"})
    return OpenAILikeEmbedding(
        api_base=settings.embedding.url,
        **emb_params,
    )


async def embed_query(query: str) -> list[float]:
    model = get_emb()
    return await model.aget_query_embedding(query)


async def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = get_emb()
    return await model.aget_text_embedding_batch(texts)
