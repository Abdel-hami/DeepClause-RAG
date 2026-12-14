import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SECTION_PATTERN = re.compile(r"(?m)^\s*(?:(?:SECTION|ARTICLE)\s+[\dIVXLC]+(?:\.\d+)*\.?[^\n]*|\d+(?:\.\d+)*[.)]?\s+[A-Z][^\n]{0,120})$")


def split_by_sections(text):
    # Retain the preamble before the first heading, including effective dates.
    starts = sorted({0, *(m.start() for m in SECTION_PATTERN.finditer(text))})
    return [text[start:end].strip() for start, end in zip(starts, starts[1:] + [len(text)])
            if text[start:end].strip()]


def chunk_contract_documents(documents):
    # At most 1,000 characters per chunk avoids the old 2,000-char discontinuity.
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150,
                                              add_start_index=True)
    chunks = []
    for doc in documents:
        for section in split_by_sections(doc.page_content):
            header = SECTION_PATTERN.match(section)
            metadata = {**doc.metadata, "section_title": header.group(0).strip() if header else None}
            # Keep short clauses: a one-line legal exception can matter.
            chunks.extend(splitter.split_documents([Document(page_content=section, metadata=metadata)]))
    return chunks
