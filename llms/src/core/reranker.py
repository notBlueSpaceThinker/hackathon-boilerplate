import logging
from functools import lru_cache
from typing import Any

import httpx
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle
from pydantic import PrivateAttr

from src.config.settings import settings

logger = logging.getLogger(__name__)


class MockReranker(BaseNodePostprocessor):
    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> list[NodeWithScore]:
        return nodes


class Reranker(BaseNodePostprocessor):
    url: str
    model: str | None = None
    api_key: str
    top_n: int
    timeout: float
    max_retries: int

    _client: httpx.Client = PrivateAttr()
    _aclient: httpx.AsyncClient = PrivateAttr()

    def model_post_init(self, context: Any, /):
        base_url = self.url.rstrip("/")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._client = httpx.Client(
            base_url=base_url,
            headers=headers,
            timeout=self.timeout,
            transport=httpx.HTTPTransport(retries=self.max_retries),
        )
        self._aclient = httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=self.timeout,
            transport=httpx.AsyncHTTPTransport(retries=self.max_retries),
        )

    def _build_payload(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle
    ) -> dict[str, object]:
        return {
            "model": self.model,
            "query": query_bundle.query_str,
            "documents": [n.get_content(metadata_mode=MetadataMode.NONE) for n in nodes],
            "top_n": min(self.top_n, len(nodes)),
        }

    def _parse_response(
        self, nodes: list[NodeWithScore], data: dict[str, list[dict]]
    ) -> list[NodeWithScore]:
        return [
            NodeWithScore(
                node=nodes[item["index"]].node,
                score=float(item["relevance_score"]),
            )
            for item in data["results"]
        ]

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> list[NodeWithScore]:
        if not query_bundle:
            logger.warning("No query bundle provided, returning original nodes")
            return nodes
        if not nodes:
            logger.warning("No nodes provided, returning original nodes")
            return nodes

        response = self._client.post(
            "/rerank",
            json=self._build_payload(nodes, query_bundle),
        )
        response.raise_for_status()
        return self._parse_response(nodes, response.json())

    async def _apostprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> list[NodeWithScore]:
        if not query_bundle:
            logger.warning("No query bundle provided, returning original nodes")
            return nodes
        if not nodes:
            logger.warning("No nodes provided, returning original nodes")
            return nodes

        response = await self._aclient.post(
            "/rerank",
            json=self._build_payload(nodes, query_bundle),
        )
        response.raise_for_status()
        return self._parse_response(nodes, response.json())


@lru_cache
def get_rrk() -> BaseNodePostprocessor:
    if settings.is_reranker_mock:
        logger.warning("Using mock Reranker model")
        return MockReranker()

    return Reranker(**settings.reranker.model_dump())


async def rerank_nodes(
    nodes: list[NodeWithScore],
    query: str,
) -> list[NodeWithScore]:
    rrk = get_rrk()
    return await rrk.apostprocess_nodes(nodes, QueryBundle(query_str=query))
