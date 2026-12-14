import logging
import os
import time
from dataclasses import dataclass

import cohere
from cohere.core.api_error import ApiError
import httpx

logger = logging.getLogger(__name__)


@dataclass
class RerankedResult:
    chunk_id: str
    rerank_score: float | None
    metadata: dict
    original_rank: int


class Reranker:
    def __init__(self, model_name="rerank-v3.5"):
        self.model_name = model_name
        key = os.getenv("COHERE_API_KEY")
        self.client = cohere.ClientV2(api_key=key, timeout=15) if key else None
        self.disabled_until = 0.0

    def rerank(self, query, results, top_n=6):
        if not results:
            return []
        selected = [(i, None) for i in range(min(top_n, len(results)))]
        if self.client and time.monotonic() >= self.disabled_until:
            try:
                response = self.client.rerank(model=self.model_name, query=query,
                    documents=[r.metadata["text"] for r in results],
                    top_n=min(top_n, len(results)),
                    request_options={"max_retries": 0})
                selected = [(hit.index, hit.relevance_score) for hit in response.results]
            except (ApiError, httpx.HTTPError) as exc:
                status = getattr(exc, "status_code", None)
                if status in (401, 403):
                    self.client = None
                else:
                    self.disabled_until = time.monotonic() + 60
                logger.warning("Reranking unavailable (status=%s); using hybrid order", status)
        return [RerankedResult(results[i].chunk_id, score, results[i].metadata, i + 1)
                for i, score in selected]
