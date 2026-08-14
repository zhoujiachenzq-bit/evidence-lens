from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class TextDocumentRequest(BaseModel):
    title: str = Field(min_length=1, max_length=160)
    text: str = Field(min_length=80, max_length=1_000_000)


class DocumentResponse(BaseModel):
    id: str
    title: str
    filename: str | None
    media_type: str
    character_count: int
    chunk_count: int
    created_at: datetime
    created: bool = True


class DeleteResponse(BaseModel):
    deleted: bool
    document_id: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1_000)
    top_k: int = Field(default=3, ge=1, le=8)
    retrieval_mode: Literal["lexical", "vector", "hybrid"] = "hybrid"
    answer_mode: Literal["extractive", "llm"] = "extractive"
    document_ids: list[str] | None = Field(default=None, max_length=100)


class CitationResponse(BaseModel):
    number: int
    chunk_id: str
    document_id: str
    title: str
    text: str
    score: float
    lexical_score: float = 0.0
    vector_score: float = 0.0


class VerificationCheck(BaseModel):
    label: str
    passed: bool


class VerificationResponse(BaseModel):
    status: Literal["pass", "warning"]
    label: str
    checks: list[VerificationCheck]


class QueryMetrics(BaseModel):
    indexed_chunks: int
    retrieved_chunks: int
    top_score: float
    confidence: Literal["高", "中", "低", "—"]
    elapsed_ms: float
    retrieval_mode: str = "lexical"
    embedding_provider: str | None = None
    answer_mode: str = "extractive"
    citation_coverage: float = 0.0
    request_id: str | None = None
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    fallback_reasons: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    verification: VerificationResponse
    metrics: QueryMetrics


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
    documents: int
    chunks: int
    embedding_provider: str
    embedding_model: str | None = None
    embedding_loaded: bool = True
    answer_provider: str | None
    retrieval_modes: list[str]


class LatencySummary(BaseModel):
    p50: float
    p95: float
    maximum: float


class MetricsSummary(BaseModel):
    started_at: datetime
    requests_total: int
    queries_total: int
    errors_total: int
    fallbacks_total: int
    latency_ms: LatencySummary
    embedding_provider: str
