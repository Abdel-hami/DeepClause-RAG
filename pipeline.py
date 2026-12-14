"""Retrieval orchestration shared by API, CLI and evaluation."""
from time import perf_counter

from retrieval.hybridSearch import HybridSearch
from retrieval.filters import get_filter_from_query, get_search_query
from retrieval.reranker import Reranker
from generation.llm_client import LLMClient


class RAGPipeline:
    def __init__(self):
        self.search = HybridSearch()
        self.reranker = Reranker()
        self.llm = LLMClient()

    def run(self, query: str, top_k: int = 6, metadata_filters: dict | None = None) -> dict:
        started = perf_counter()
        filters = get_filter_from_query(query, metadata_filters)
        search_query = get_search_query(query)
        if not search_query.strip(" ,.:;?!"):
            raise ValueError("Include a contract question alongside the filename")
        results = self.search.hybrid_search_with_rrf(search_query, filters, limit=max(20, top_k))
        searched = perf_counter()
        reranked = self.reranker.rerank(search_query, results, top_n=top_k)
        chunks = self.llm.prepare_chunks(reranked)
        finished = perf_counter()
        return {"chunks": chunks, "timings": {
            "search_seconds": searched - started,
            "rerank_seconds": finished - searched,
            "retrieval_seconds": finished - started,
        }}

    def answer(self, query: str, top_k: int = 6, metadata_filters: dict | None = None) -> dict:
        started = perf_counter()
        retrieved = self.run(query, top_k, metadata_filters)
        generated = perf_counter()
        result = self.llm.generate_response(query, retrieved["chunks"])
        result["timings"] = {**retrieved["timings"],
            "generation_seconds": perf_counter() - generated,
            "end_to_end_seconds": perf_counter() - started}
        return result
