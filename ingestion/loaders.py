import logging
import re
import unicodedata
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def clean_text(text):
    text = unicodedata.normalize("NFC", text).replace("\u00a0", " ")
    return "\n".join(re.sub(r"[^\S\n]+", " ", line).strip() for line in text.splitlines()).strip()


def load_all_document(data_dir):
    root = Path(data_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Document directory does not exist: {root}")
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() == ".pdf")
    if not files:
        raise ValueError("No PDF files found in the document directory")
    documents = []
    for path in files:
        with pymupdf.open(path) as pdf:
            for index, page in enumerate(pdf):
                text = clean_text(page.get_text("text", sort=True))
                if not text:
                    logger.warning("No extractable text: %s page %s (OCR required)", path.name, index + 1)
                    continue
                documents.append(Document(page_content=text, metadata={
                    "file_type": "pdf", "source_file": path.name,
                    "page": index, "page_number": index + 1,
                    "contract_type": path.parent.name,
                }))
    if not documents:
        raise ValueError("PDFs contain no extractable text; OCR is required")
    return documents
