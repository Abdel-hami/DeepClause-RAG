"""Explicit metadata filters; never infer legal facts with an LLM."""
import re

from qdrant_client import models

FILTER_FIELDS = {"source_file", "party_1", "party_2", "contract_type", "governing_law"}
PDF_NAME_PATTERN = re.compile(r"['\"]([^'\"\n]+\.pdf)['\"]", re.IGNORECASE)


def get_search_query(query: str) -> str:
    """Document selectors belong in filters, not semantic/lexical clause matching."""
    return " ".join(PDF_NAME_PATTERN.sub(" ", query).split())


def get_filter_from_query(query: str, metadata_filters: dict | None = None):
    values = dict(metadata_filters or {})
    unknown = values.keys() - FILTER_FIELDS
    if unknown:
        raise ValueError(f"Unsupported metadata filters: {', '.join(sorted(unknown))}")
    filenames = list(dict.fromkeys(PDF_NAME_PATTERN.findall(query)))
    if filenames and "source_file" not in values:
        values["source_file"] = filenames
    if not values:
        return None
    return models.Filter(must=[
        models.FieldCondition(key=key, match=models.MatchAny(any=value) if isinstance(value, list)
                              and len(value) > 1 else models.MatchValue(value=value[0] if isinstance(value, list) else value))
        for key, value in values.items()
    ])
