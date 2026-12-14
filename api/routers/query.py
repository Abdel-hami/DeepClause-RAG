import json
import logging
import os
import secrets
from time import perf_counter

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from qdrant_client.http.exceptions import UnexpectedResponse, ResponseHandlingException

from generation.llm_client import GenerationError
from retrieval.filters import FILTER_FIELDS
from retrieval.filters import get_search_query

logger = logging.getLogger(__name__)


def authorize(request: Request):
    key = os.getenv("API_KEY")
    if key and not secrets.compare_digest(request.headers.get("X-API-Key", ""), key):
        raise HTTPException(401, "Invalid API key")


router = APIRouter(tags=["Query"], dependencies=[Depends(authorize)])


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=12)
    filters: dict[str, str] = Field(default_factory=dict)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value):
        if not value.strip():
            raise ValueError("Enter a question")
        if not get_search_query(value).strip(" ,.:;?!"):
            raise ValueError("Include a contract question alongside the filename")
        return value.strip()

    @field_validator("filters")
    @classmethod
    def validate_filters(cls, value):
        if value.keys() - FILTER_FIELDS or any(not v.strip() or len(v) > 500 for v in value.values()):
            raise ValueError("Unsupported or empty metadata filter")
        return value


def api_error(exc):
    if isinstance(exc, GenerationError):
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        return HTTPException(exc.status_code, str(exc), headers=headers)
    logger.error("Retrieval failed (%s)", type(exc).__name__)
    return HTTPException(503, "Contract search is unavailable. Check ingestion and database health.")


@router.post("/query")
def query_endpoint(body: QueryRequest, request: Request):
    try:
        return request.app.state.ragPipeline.answer(body.query, body.top_k, body.filters)
    except (GenerationError, UnexpectedResponse, ResponseHandlingException) as exc:
        raise api_error(exc) from None


@router.post("/query/stream")
def stream_endpoint(body: QueryRequest, request: Request):
    pipeline = request.app.state.ragPipeline
    # Retrieval happens before headers, so database failures retain HTTP status.
    started = perf_counter()
    try:
        retrieved = pipeline.run(body.query, body.top_k, body.filters)
    except (UnexpectedResponse, ResponseHandlingException) as exc:
        raise api_error(exc) from None

    def events():
        generated = perf_counter()
        yield 'event: status\ndata: {"message":"Generating answer"}\n\n'
        try:
            for event, data in pipeline.llm.stream_response(body.query, retrieved["chunks"]):
                if event == "done":
                    data["timings"] = {**retrieved["timings"],
                        "generation_seconds": perf_counter() - generated,
                        "end_to_end_seconds": perf_counter() - started}
                yield f"event: {event}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n"
        except GenerationError as exc:
            yield f"event: error\ndata: {json.dumps({'message':str(exc), 'status':exc.status_code, 'retry_after':exc.retry_after})}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
