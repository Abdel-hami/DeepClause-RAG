import json
import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch, create_autospec, AsyncMock

import httpx
import groq
from cohere.core.api_error import ApiError
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pydantic import ValidationError

from api.routers.query import QueryRequest
from evals.ragas import compare, summarize, score_run
from evals.build_golden_dataset import build_golden_dataset
from fastapiMain import create_app
from frontend.gradio_interface import read_events, render_sources, process_query, link_citations
from generation.llm_client import LLMClient, GenerationError
from generation.question_answering import build_user_prompt
from ingestion.chunking import chunk_contract_documents, split_by_sections
from ingestion.loaders import clean_text, load_all_document
from ingestion.metadata import enrich_metadata
from ingestion.vectorStore import QdrantStore
from retrieval.filters import get_filter_from_query, get_search_query
from retrieval.reranker import Reranker, RerankedResult


class RegressionTests(unittest.TestCase):
    def client(self, llm=None):
        client = LLMClient.__new__(LLMClient)
        client.model_name = "test-model"
        client.llm = llm or Mock()
        return client

    def chunks(self):
        return LLMClient.prepare_chunks([
            RerankedResult("a", .9, {"text": "Term is one year.", "source_file": "A.PDF", "page": 0}, 1),
            RerankedResult("b", .8, {"text": "Notice is thirty days.", "source_file": "A.PDF", "page": 2}, 2)])

    def test_newlines_and_unicode_survive_cleaning(self):
        self.assertEqual(clean_text("Café\u00a0  Inc.\n1. Term\n  One year."), "Café Inc.\n1. Term\nOne year.")

    def test_preamble_and_short_legal_exception_survive(self):
        text = "Effective on January 1.\n1. Term\nOne year.\n2. Exception\nNo renewal."
        sections = split_by_sections(text)
        self.assertIn("Effective on January 1.", sections[0])
        chunks = chunk_contract_documents([Document(page_content=text, metadata={"page_number": 1})])
        self.assertTrue(any("No renewal." in c.page_content for c in chunks))
        self.assertTrue(all(c.metadata["page_number"] == 1 for c in chunks))

    def test_large_clause_bounded_and_complete(self):
        text = "The obligation remains enforceable. " * 140 + "Except during force majeure."
        chunks = chunk_contract_documents([Document(page_content=text)])
        self.assertTrue(all(len(c.page_content) <= 1000 for c in chunks))
        self.assertIn("Except during force majeure.", chunks[-1].page_content)

    def test_pdf_uppercase_extension_and_page_numbers(self):
        import pymupdf
        with tempfile.TemporaryDirectory() as directory:
            pdf = pymupdf.open()
            pdf.new_page().insert_text((72, 72), "1. Term\nOne year from signing.")
            pdf.save(str(Path(directory) / "TEST.PDF"))
            pdf.close()
            docs = load_all_document(directory)
            self.assertEqual(docs[0].metadata["page"], 0)
            self.assertEqual(docs[0].metadata["page_number"], 1)

    def test_metadata_parties_and_unknown_dates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.csv"
            path.write_text('Filename,Parties-Answer,Agreement Date-Answer\nA.PDF,Alpha; Beta,not a date\n')
            doc = Document(page_content="term", metadata={"source_file": "A.PDF"})
            enrich_metadata([doc], path)
            self.assertEqual(doc.metadata["party_1"], "Alpha")
            self.assertEqual(doc.metadata["party_2"], "Beta")
            self.assertEqual(doc.metadata["agreement_date"], "Unknown")

    def test_same_text_on_different_pages_has_distinct_id(self):
        self.assertNotEqual(QdrantStore.generate_doc_id("A", "term", 0), QdrantStore.generate_doc_id("A", "term", 1))

    def test_explicit_document_filter_and_no_inferred_party(self):
        self.assertIsNone(get_filter_from_query("When does Acme's contract expire?"))
        condition = get_filter_from_query("According to 'A.PDF', what is the term?").must[0]
        self.assertEqual((condition.key, condition.match.value), ("source_file", "A.PDF"))
        self.assertEqual(get_filter_from_query("'A.PDF'", {"source_file": "B.PDF"}).must[0].match.value, "B.PDF")
        self.assertEqual(get_search_query("Under 'A.PDF', what is the 'Effective Date' in 2020?"),
                         "Under , what is the 'Effective Date' in 2020?")
        self.assertEqual(get_filter_from_query("Compare 'A.PDF' and 'B.PDF'").must[0].match.any, ["A.PDF", "B.PDF"])

    def test_context_identity_pages_and_deduplication(self):
        chunks = self.chunks()
        prompt = build_user_prompt("term?", chunks)
        self.assertIn("[S1] File: A.PDF; page 1", prompt)
        self.assertIn("[S2] File: A.PDF; page 3", prompt)
        self.assertEqual(len(LLMClient.sources(chunks)), 2)
        repeated = [RerankedResult(str(i), None, {"text": "Same exception."}, i) for i in range(2)]
        self.assertEqual(len(LLMClient.prepare_chunks(repeated)), 1)
        self.assertEqual(LLMClient.prepare_chunks(repeated, max_chars=2), [])
        different_files = [RerankedResult(name, None, {"text": "Same exception.", "source_file": name}, 1)
                           for name in ["A.PDF", "B.PDF"]]
        self.assertEqual(len(LLMClient.prepare_chunks(different_files)), 2)

    def test_empty_context_never_calls_generation(self):
        client = self.client()
        response = client.generate_response("term?", [])
        client.llm.invoke.assert_not_called()
        self.assertEqual(response["usage"]["total_tokens"], 0)

    def test_provider_unicode_citation_brackets(self):
        answer = "One year. \u3010S1\u3011"
        self.assertEqual(self.client().result(answer, self.chunks(), {})["citation_warnings"], [])
        self.assertIn("[S1](#source-S1)", link_citations(answer))

    def test_long_rate_limit_is_exposed_without_retry(self):
        error = groq.RateLimitError("limit", response=httpx.Response(429,
            headers={"retry-after": "30"}, request=httpx.Request("POST", "https://api.groq.com")), body=None)
        client = self.client(Mock(invoke=Mock(side_effect=error)))
        with self.assertRaises(GenerationError) as raised:
            client.invoke([])
        self.assertEqual(raised.exception.retry_after, 30)
        self.assertEqual(client.llm.invoke.call_count, 1)

    def test_truncated_generation_is_never_reported_complete(self):
        message = SimpleNamespace(content="Partial answer [S1]", usage_metadata={},
                                  response_metadata={"finish_reason": "length"})
        client = self.client(Mock(invoke=Mock(return_value=message)))
        with self.assertRaises(GenerationError):
            client.generate_response("term?", self.chunks())
        self.assertEqual(client.llm.invoke.call_count, 1)
        client.llm.stream.return_value = iter([message])
        events = client.stream_response("term?", self.chunks())
        self.assertEqual(next(events)[0], "sources")
        self.assertEqual(next(events)[0], "token")
        with self.assertRaises(GenerationError):
            next(events)

    def test_transient_generation_failure_has_one_retry(self):
        error = groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"))
        client = self.client(Mock(invoke=Mock(side_effect=[error, "ok"])))
        with patch("generation.llm_client.time.sleep"):
            self.assertEqual(client.invoke([]), "ok")
        self.assertEqual(client.llm.invoke.call_count, 2)

    def test_rerank_auth_failure_preserves_hybrid_order_and_disables_calls(self):
        reranker = Reranker.__new__(Reranker)
        reranker.model_name, reranker.disabled_until = "test", 0
        import cohere
        remote = Mock()
        remote.rerank = create_autospec(cohere.ClientV2(api_key="test").rerank,
                                       side_effect=ApiError(status_code=401, body={}))
        reranker.client = remote
        results = [SimpleNamespace(chunk_id="a", metadata={"text": "One year."})]
        self.assertEqual(reranker.rerank("term", results)[0].chunk_id, "a")
        self.assertEqual(reranker.rerank("term", results)[0].chunk_id, "a")
        self.assertEqual(remote.rerank.call_count, 1)

    def test_request_bounds(self):
        for data in [{"query": " "}, {"query": "term", "top_k": 0}, {"query": "term", "top_k": 50},
                     {"query": "term", "filters": {"unsupported": "x"}}]:
            with self.assertRaises(ValidationError):
                QueryRequest(**data)
        self.assertEqual(QueryRequest(query=" term ").query, "term")

    def test_api_json_stream_auth_and_errors(self):
        app = create_app()
        result = self.client().result("One year. [S1]", self.chunks(), {"total_tokens": 30})
        pipeline = Mock()
        pipeline.answer.return_value = result
        pipeline.run.return_value = {"chunks": self.chunks(), "timings": {"retrieval_seconds": .1}}
        pipeline.llm.stream_response.return_value = iter([("token", {"text": "One year."}), ("done", result)])
        app.state.ragPipeline = pipeline
        with patch.dict(os.environ, {"API_KEY": "test-key"}):
            client = TestClient(app)
            self.assertEqual(client.post("/query", json={"query": "term"}).status_code, 401)
            headers = {"X-API-Key": "test-key"}
            self.assertEqual(client.post("/query", json={"query": "term"}, headers=headers).status_code, 200)
            streamed = client.post("/query/stream", json={"query": "term"}, headers=headers)
            self.assertIn("event: done", streamed.text)
            self.assertEqual(pipeline.llm.stream_response.call_count, 1)
            pipeline.answer.side_effect = GenerationError("rate limited", 429, 45)
            failed = client.post("/query", json={"query": "term"}, headers=headers)
            self.assertEqual(failed.status_code, 429)
            self.assertEqual(failed.headers["Retry-After"], "45")

    def test_stream_parser_and_html_escaping(self):
        response = Mock()
        response.iter_lines.return_value = iter(['event: token', 'data: {"text":"Term"}', '',
                                                 'event: done', 'data: {"answer":"Term"}', ''])
        self.assertEqual([e for e, d in read_events(response)], ["token", "done"])
        source = {"citation_id": "S1", "filename": "<script>alert(1)</script>", "preview": "<img src=x>"}
        rendered = render_sources([source])
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img", rendered)

    def test_ui_reports_interrupted_stream(self):
        response = Mock(ok=True)
        response.iter_lines.return_value = iter(['event: token', 'data: {"text":"partial"}', ''])
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        with patch("frontend.gradio_interface.requests.post", return_value=response):
            outputs = list(process_query("term?", None))
        self.assertIn("before the answer completed", outputs[-1][2])
        self.assertEqual(list(process_query(None, None))[-1][2], "Enter a contract question to begin.")
        response.iter_lines.return_value = iter(['event: error', 'data: {"message":"Rate limited.","retry_after":45}', ''])
        with patch("frontend.gradio_interface.requests.post", return_value=response):
            self.assertIn("Retry in 45 seconds", list(process_query("term?", None))[-1][2])

    def test_evaluation_comparison_rejects_changed_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory)/"a.json", Path(directory)/"b.json"
            a.write_text(json.dumps([{"question": "term?", "ground_truth": "year"}]))
            b.write_text(json.dumps([{"question": "term?", "ground_truth": "month"}]))
            with self.assertRaises(ValueError):
                compare(a, b)
        stats = summarize([{"scores": {"faithfulness": .9}, "error": {"type": "failure"}}, {"scores": {"faithfulness": None}}])
        self.assertEqual(stats["pipeline_failures"], 1)
        self.assertEqual(stats["scores"]["faithfulness"]["count"], 1)

    def test_evaluation_collection_retains_failed_rows_without_stale_context(self):
        pipeline = Mock()
        pipeline.run.side_effect = [{"chunks": [{"text": "One year."}], "timings": {"retrieval_seconds": .1}},
                                    RuntimeError("database unavailable")]
        pipeline.llm.generate_response.return_value = {"answer": "One year."}
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/"input.json", Path(directory)/"output.json"
            source.write_text(json.dumps([{"question": "term?"}, {"question": "notice?"}]))
            with patch("pipeline.RAGPipeline", return_value=pipeline):
                rows = build_golden_dataset(source, output)
            self.assertEqual(len(rows), 2)
            self.assertIn("error", rows[1])
            self.assertNotIn("retrieved_contexts", rows[1])
            self.assertEqual(pipeline.llm.generate_response.call_count, 1)

    def test_retry_evaluation_reuses_valid_scores_without_api_calls(self):
        row = {"question": "term?", "ground_truth": "year", "answer": "year",
               "retrieved_contexts": ["year"], "scores": {name: .9 for name in [
                   "faithfulness", "answer_relevancy", "context_precision", "context_recall", "factual_correctness"]}}
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/"input.json", Path(directory)/"output.json"
            source.write_text(json.dumps([row]))
            output.write_text(json.dumps({"rows": [row], "evaluation_model": "gpt-4o-mini",
                "judge_usage": {"total_tokens": 123}, "evaluation_seconds": 7}))
            send = AsyncMock(side_effect=AssertionError("No paid API requests expected"))
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test", "RAGAS_DO_NOT_TRACK": "true"}), \
                 patch("httpx.AsyncClient.send", send):
                result = asyncio.run(score_run(source, output, retry_failed=True))
            send.assert_not_awaited()
            self.assertEqual(result["judge_usage"]["total_tokens"], 123)
            self.assertEqual(result["summary"]["metric_failures"], 0)


if __name__ == "__main__":
    unittest.main()
