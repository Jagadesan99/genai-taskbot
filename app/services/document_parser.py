from __future__ import annotations

import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from fastapi import UploadFile
from langchain_core.documents import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".docx", ".json", ".md", ".pdf", ".txt"}


@dataclass(slots=True)
class ParsedFile:
    filename: str
    extension: str
    documents: list[Document]
    char_count: int


def supported_extensions() -> list[str]:
    return sorted(SUPPORTED_EXTENSIONS)


async def parse_upload_file(upload_file: UploadFile) -> ParsedFile:
    filename = upload_file.filename or "uploaded-file"
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(supported_extensions())
        raise ValueError(f"Unsupported file type for '{filename}'. Supported types: {supported}.")

    raw_bytes = await upload_file.read()
    if not raw_bytes:
        raise ValueError(f"'{filename}' is empty.")

    documents = _build_documents_from_bytes(filename, extension, raw_bytes)
    if not documents:
        raise ValueError(f"No readable content found in '{filename}'.")

    char_count = sum(len(document.page_content) for document in documents)
    return ParsedFile(
        filename=filename,
        extension=extension,
        documents=documents,
        char_count=char_count,
    )


def _build_documents_from_bytes(filename: str, extension: str, raw_bytes: bytes) -> list[Document]:
    if extension == ".pdf":
        return _parse_pdf(filename, raw_bytes)
    if extension == ".docx":
        return _parse_docx(filename, raw_bytes)
    if extension == ".json":
        return _parse_json(filename, raw_bytes)
    return _parse_text_document(filename, extension, raw_bytes)


def _parse_pdf(filename: str, raw_bytes: bytes) -> list[Document]:
    reader = PdfReader(BytesIO(raw_bytes))
    documents: list[Document] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page": page_number,
                    "file_type": "pdf",
                },
            )
        )

    return documents


def _parse_docx(filename: str, raw_bytes: bytes) -> list[Document]:
    document = DocxDocument(BytesIO(raw_bytes))
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    text = "\n".join(paragraphs).strip()
    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={"source": filename, "file_type": "docx"},
        )
    ]


def _parse_json(filename: str, raw_bytes: bytes) -> list[Document]:
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"'{filename}' is not valid JSON.") from exc

    flattened = _flatten_json_payload(payload)
    text = "\n".join(flattened).strip()
    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={"source": filename, "file_type": "json"},
        )
    ]


def _parse_text_document(filename: str, extension: str, raw_bytes: bytes) -> list[Document]:
    text = _decode_text(raw_bytes).strip()
    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={"source": filename, "file_type": extension.removeprefix(".")},
        )
    ]


def _decode_text(raw_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode the uploaded text file.")


def _flatten_json_payload(payload: Any, prefix: str = "root") -> list[str]:
    if isinstance(payload, dict):
        lines: list[str] = []
        for key, value in payload.items():
            lines.extend(_flatten_json_payload(value, f"{prefix}.{key}"))
        return lines
    if isinstance(payload, list):
        lines: list[str] = []
        for index, value in enumerate(payload):
            lines.extend(_flatten_json_payload(value, f"{prefix}[{index}]"))
        return lines
    return [f"{prefix}: {payload}"]

