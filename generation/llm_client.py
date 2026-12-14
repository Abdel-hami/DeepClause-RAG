import os
import re
import time

import groq
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from generation.question_answering import SYSTEM_PROMPT, build_user_prompt


class GenerationError(RuntimeError):
    def __init__(self, message, status_code=503, retry_after=None):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class LLMClient:
    def __init__(self, model_name=None):
        self.model_name = model_name or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        options = {"reasoning_effort": "low", "model_kwargs": {"include_reasoning": False}} \
            if self.model_name.startswith("openai/gpt-oss-") else {}
        self.llm = ChatGroq(model=self.model_name, temperature=0, timeout=30,
                            max_retries=0, max_tokens=1536, **options)

    @staticmethod
    def prepare_chunks(results, max_chars=12000):
        chunks, seen, size = [], set(), 0
        for result in results:
            text = result.metadata.get("text", "").strip()
            identity = (result.metadata.get("source_file"), text)
            if not text or identity in seen:
                continue
            # Keep complete excerpts; truncation can remove legal qualifications.
            if size + len(text) > max_chars:
                continue
            seen.add(identity)
            page = result.metadata.get("page_number")
            if page is None and isinstance(result.metadata.get("page"), int):
                page = result.metadata["page"] + 1  # legacy PyMuPDF zero-based pages
            chunks.append({**result.metadata, "text": text, "chunk_id": result.chunk_id,
                           "citation_id": f"S{len(chunks) + 1}", "page_number": page,
                           "rerank_score": result.rerank_score})
            size += len(text)
        return chunks

    @staticmethod
    def sources(chunks):
        return [{"citation_id": c["citation_id"], "chunk_id": c["chunk_id"],
                 "filename": c.get("source_file", "unknown"),
                 "page": c.get("page_number"), "section_title": c.get("section_title"),
                 "contract_type": c.get("contract_type", "Unknown"),
                 "party_1": c.get("party_1", "Unknown"), "party_2": c.get("party_2", "Unknown"),
                 "preview": c["text"]} for c in chunks]

    def messages(self, query, chunks):
        return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=build_user_prompt(query, chunks))]

    @staticmethod
    def translate_error(exc):
        status = getattr(exc, "status_code", None)
        if status == 429:
            value = exc.response.headers.get("retry-after", "60")
            try:
                retry = max(1, int(float(value)))
            except ValueError:
                retry = 60
            return GenerationError("Generation rate limit reached. Please retry later.", 429, retry)
        if status in (401, 403):
            return GenerationError("Generation credentials were rejected. Contact the administrator.", 503)
        return GenerationError("Generation service is unavailable. Please retry later.", 503)

    def invoke(self, messages):
        # Retry only one transient failure, and never wait through a long rate limit.
        for attempt in range(2):
            try:
                return self.llm.invoke(messages)
            except (groq.APIConnectionError, groq.APIStatusError) as exc:
                error = self.translate_error(exc)
                transient = getattr(exc, "status_code", None) in (408, 500, 502, 503, 504) \
                    or isinstance(exc, groq.APIConnectionError)
                short_limit = error.status_code == 429 and error.retry_after <= 2
                if attempt == 0 and (transient or short_limit):
                    time.sleep(error.retry_after if short_limit else 0.5)
                    continue
                raise error from None

    def result(self, answer, chunks, usage):
        ids = set(re.findall(r"[\[\u3010\uff3b](S\d+)[\]\u3011\uff3d]", answer))
        valid = {c["citation_id"] for c in chunks}
        warnings = []
        if chunks and not ids:
            warnings.append("The response contains no excerpt citations.")
        if ids - valid:
            warnings.append("The response contains unknown excerpt citations.")
        return {"answer": answer, "sources": self.sources(chunks), "usage": usage,
                "model": self.model_name, "citation_warnings": warnings}

    def generate_response(self, query, chunks):
        if not chunks:
            return self.result("The provided excerpts do not contain evidence for this question.", [],
                               {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        response = self.invoke(self.messages(query, chunks))
        if response.response_metadata.get("finish_reason") == "length":
            raise GenerationError("The answer reached its output limit. Please narrow the question.")
        if not response.content:
            raise GenerationError("The model returned an empty answer. Please retry with a narrower question.")
        return self.result(response.content, chunks, response.usage_metadata or {})

    def stream_response(self, query, chunks):
        if not chunks:
            yield "done", self.generate_response(query, chunks)
            return
        yield "sources", {"sources": self.sources(chunks)}
        answer, usage, finish_reason = "", {}, None
        # Never restart a partially emitted response or duplicate model calls.
        try:
            for part in self.llm.stream(self.messages(query, chunks)):
                finish_reason = part.response_metadata.get("finish_reason") or finish_reason
                if part.content:
                    answer += part.content
                    yield "token", {"text": part.content}
                if part.usage_metadata:
                    usage = part.usage_metadata
        except (groq.APIConnectionError, groq.APIStatusError) as exc:
            raise self.translate_error(exc) from None
        if finish_reason == "length":
            raise GenerationError("The answer reached its output limit. Please narrow the question.")
        if not answer:
            raise GenerationError("The model returned an empty answer. Please narrow the question.")
        yield "done", self.result(answer, chunks, usage)
