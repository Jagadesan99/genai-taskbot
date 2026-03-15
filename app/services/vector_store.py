from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings


@dataclass(slots=True)
class IngestionResult:
    processed_files: int
    indexed_chunks: int
    indexed_documents: list[str]
    total_characters: int


class VectorIndexService:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._embeddings = None
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self._index_dir = Path(settings.vector_store_path)
        self._catalog_path = self._index_dir / "catalog.json"
        self._index_dir.mkdir(parents=True, exist_ok=True)
        self._vector_store: FAISS | None = None
        self._catalog: dict[str, dict[str, Any]] = self._load_catalog()

    def load_existing_index(self) -> None:
        if self._settings.provider == "unconfigured":
            return

        index_file = self._index_dir / "index.faiss"
        metadata_file = self._index_dir / "index.pkl"
        if not index_file.exists() or not metadata_file.exists():
            return

        self._vector_store = FAISS.load_local(
            str(self._index_dir),
            self._get_embeddings(),
            allow_dangerous_deserialization=True,
        )

    def add_documents(self, documents: list[Document]) -> IngestionResult:
        if not documents:
            raise ValueError("No documents were provided for indexing.")

        normalized_documents = self._assign_unique_sources(documents)
        chunks = self._text_splitter.split_documents(normalized_documents)
        for chunk_index, chunk in enumerate(chunks, start=1):
            chunk.metadata["chunk_index"] = chunk_index

        if not chunks:
            raise ValueError("No chunks could be created from the uploaded documents.")

        if self._vector_store is None:
            self._vector_store = FAISS.from_documents(chunks, self._get_embeddings())
        else:
            self._vector_store.add_documents(chunks)

        self._vector_store.save_local(str(self._index_dir))
        self._update_catalog(normalized_documents, chunks)

        return IngestionResult(
            processed_files=len({doc.metadata["source"] for doc in normalized_documents}),
            indexed_chunks=len(chunks),
            indexed_documents=sorted({doc.metadata["source"] for doc in normalized_documents}),
            total_characters=sum(len(doc.page_content) for doc in normalized_documents),
        )

    def search(self, query: str, *, k: int | None = None) -> list[Document]:
        if self._vector_store is None and self._settings.openai_api_key:
            self.load_existing_index()
        if self._vector_store is None:
            return []
        return self._vector_store.similarity_search(query, k=k or self._settings.retrieval_k)

    def has_index(self) -> bool:
        return self._vector_store is not None and bool(self._catalog)

    def list_documents(self) -> list[str]:
        return sorted(self._catalog)

    def document_count(self) -> int:
        return len(self._catalog)

    def _get_embeddings(self):
        if self._embeddings is None:
            if self._settings.provider == "openai":
                from langchain_openai import OpenAIEmbeddings

                self._embeddings = OpenAIEmbeddings(
                    api_key=self._settings.openai_api_key,
                    model=self._settings.embedding_model,
                )
            elif self._settings.provider == "gemini":
                try:
                    from langchain_google_genai import GoogleGenerativeAIEmbeddings
                except ImportError as exc:
                    raise ValueError(
                        "Gemini support requires the 'langchain-google-genai' package. "
                        "Run 'pip install -r requirements.txt' and restart the app."
                    ) from exc

                self._embeddings = GoogleGenerativeAIEmbeddings(
                    google_api_key=self._settings.gemini_api_key,
                    model=self._settings.gemini_embedding_model,
                )
            else:
                raise ValueError(
                    "No model provider is configured. Add OPENAI_API_KEY or GEMINI_API_KEY to your .env file."
                )
        return self._embeddings

    def _assign_unique_sources(self, documents: list[Document]) -> list[Document]:
        unique_by_original: dict[str, str] = {}

        for document in documents:
            original_source = str(document.metadata.get("source", "uploaded-document"))
            if original_source not in unique_by_original:
                unique_by_original[original_source] = self._build_unique_source_name(original_source)
            document.metadata["source"] = unique_by_original[original_source]

        return documents

    def _build_unique_source_name(self, source: str) -> str:
        if source not in self._catalog:
            return source

        path = Path(source)
        counter = 2
        candidate = f"{path.stem} ({counter}){path.suffix}"
        while candidate in self._catalog:
            counter += 1
            candidate = f"{path.stem} ({counter}){path.suffix}"
        return candidate

    def _load_catalog(self) -> dict[str, dict[str, Any]]:
        if not self._catalog_path.exists():
            return {}

        with self._catalog_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        return {item["source"]: item for item in payload}

    def _update_catalog(self, documents: list[Document], chunks: list[Document]) -> None:
        char_counts: defaultdict[str, int] = defaultdict(int)
        chunk_counts = Counter(chunk.metadata["source"] for chunk in chunks)
        file_types: dict[str, str] = {}

        for document in documents:
            source = str(document.metadata["source"])
            char_counts[source] += len(document.page_content)
            file_types[source] = str(document.metadata.get("file_type", "unknown"))

        for source, characters in char_counts.items():
            self._catalog[source] = {
                "source": source,
                "file_type": file_types[source],
                "characters": characters,
                "chunks": chunk_counts[source],
            }

        with self._catalog_path.open("w", encoding="utf-8") as handle:
            json.dump(sorted(self._catalog.values(), key=lambda item: item["source"]), handle, indent=2)
