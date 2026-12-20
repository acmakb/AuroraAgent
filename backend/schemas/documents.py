"""Document management and asynchronous ingestion job schemas."""

from typing import List, Optional

from pydantic import BaseModel


class DocumentInfo(BaseModel):
    filename: str
    file_type: str
    chunk_count: int
    uploaded_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]


class DocumentUploadResponse(BaseModel):
    filename: str
    chunks_processed: int
    message: str
    kb_id: Optional[str] = "default"
    job_id: Optional[str] = None
    status: str = "completed"
    file_hash: Optional[str] = None
    contextual_enabled: Optional[bool] = None


class IngestionJobInfo(BaseModel):
    job_id: str
    kb_id: str = "default"
    filename: str
    file_hash: str
    file_size: int
    status: str
    progress: int
    stage_message: str
    leaf_chunks: int
    parent_chunks: int
    contextual_enabled: bool
    error_message: Optional[str] = None
    created_by: str
    created_at: str
    updated_at: str
    completed_at: Optional[str] = None


class IngestionJobListResponse(BaseModel):
    jobs: List[IngestionJobInfo]


class DocumentDeleteResponse(BaseModel):
    filename: str
    chunks_deleted: int
    message: str
