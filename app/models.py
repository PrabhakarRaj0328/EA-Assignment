from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, description="The user's natural language question about the technical documentation")
    session_id: Optional[str] = Field(None, description="Optional session ID for conversation memory (future)")

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict] = Field(default_factory=list, description="List of source documents with relevance info")
    query_type: str
    retries: int
    confidence: Optional[str] = None  # e.g., high/medium/low based on grading

class IngestRequest(BaseModel):
    urls: Optional[List[str]] = Field(None, description="List of URLs to fetch and ingest (HTML or MD)")
    # For file uploads, handled separately in endpoint

class IngestResponse(BaseModel):
    message: str
    documents_added: int
    chunks_created: int

class DocumentInfo(BaseModel):
    source: str
    chunk_count: int
    last_updated: Optional[str] = None

class DocumentsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    documents: List[DocumentInfo]

class FeedbackRequest(BaseModel):
    rating: Literal["up", "down"]
    comment: Optional[str] = Field(None, max_length=500)
    question: Optional[str] = None
    answer: Optional[str] = None

class FeedbackResponse(BaseModel):
    message: str
    feedback_id: str
