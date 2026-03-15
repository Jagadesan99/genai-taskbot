from uuid import uuid4

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    provider: str
    model: str
    embedding_model: str
    indexed_documents: int


class DocumentsResponse(BaseModel):
    index_ready: bool
    documents: list[str]


class UploadResponse(BaseModel):
    processed_files: int
    indexed_chunks: int
    indexed_documents: list[str]
    total_characters: int


class ChatRequest(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    session_id: str
    response: str
    knowledge_base_ready: bool
    indexed_documents: list[str]


class SessionResetResponse(BaseModel):
    session_id: str
    cleared: bool
