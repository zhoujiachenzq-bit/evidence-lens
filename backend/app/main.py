from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    DeleteResponse,
    DocumentResponse,
    HealthResponse,
    MetricsSummary,
    QueryRequest,
    QueryResponse,
    TextDocumentRequest,
)
from .observability import MetricsRegistry, log_event
from .parsers import MAX_UPLOAD_BYTES, DocumentParseError, parse_document
from .providers import (
    CitedAnswerProvider,
    EmbeddingProvider,
    answer_provider_from_environment,
    embedding_provider_from_environment,
)
from .repository import DocumentRepository
from .retrieval import answer_question


DEFAULT_DATABASE_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "evidence_lens.db"
)


def get_repository(request: Request) -> DocumentRepository:
    return request.app.state.repository


def create_app(
    database_path: str | Path | None = None,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    answer_provider: CitedAnswerProvider | None = None,
) -> FastAPI:
    resolved_database_path = Path(
        database_path
        or os.getenv("EVIDENCE_LENS_DB", str(DEFAULT_DATABASE_PATH))
    )
    repository = DocumentRepository(resolved_database_path)
    repository.initialize()
    configured_embedding_provider = (
        embedding_provider or embedding_provider_from_environment()
    )
    configured_answer_provider = answer_provider or answer_provider_from_environment()

    application = FastAPI(
        title="EvidenceLens API",
        description=(
            "An evidence-first hybrid retrieval API with traceable citations, "
            "safe refusal, answer verification, and SQLite persistence."
        ),
        version="0.4.0",
    )
    application.state.repository = repository
    application.state.embedding_provider = configured_embedding_provider
    application.state.answer_provider = configured_answer_provider
    application.state.metrics = MetricsRegistry()
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8787",
            "http://127.0.0.1:8787",
        ],
        allow_origin_regex=r"^http://(localhost|127\.0\.0\.1):\d+$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )

    @application.middleware("http")
    async def observe_request(request: Request, call_next):
        supplied_request_id = request.headers.get("X-Request-ID", "").strip()
        request_id = (
            supplied_request_id[:128]
            if supplied_request_id
            else str(uuid.uuid4())
        )
        request.state.request_id = request_id
        request.state.fallback_count = 0
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1_000
            is_query = request.url.path == "/v1/query"
            fallback_count = int(getattr(request.state, "fallback_count", 0))
            application.state.metrics.record_request(
                status_code=status_code,
                elapsed_ms=elapsed_ms,
                is_query=is_query,
                fallback_count=fallback_count,
            )
            log_event(
                "http_request",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status_code=status_code,
                elapsed_ms=round(elapsed_ms, 3),
                fallback_count=fallback_count,
            )

    @application.get("/health", response_model=HealthResponse)
    def health(
        repo: DocumentRepository = Depends(get_repository),
    ) -> HealthResponse:
        documents, chunks = repo.counts()
        return HealthResponse(
            status="ok",
            service="evidence-lens-api",
            version="0.4.0",
            documents=documents,
            chunks=chunks,
            embedding_provider=configured_embedding_provider.name,
            embedding_model=getattr(configured_embedding_provider, "model", None),
            embedding_loaded=bool(
                getattr(configured_embedding_provider, "loaded", True)
            ),
            answer_provider=(
                configured_answer_provider.name
                if configured_answer_provider is not None
                else None
            ),
            retrieval_modes=["lexical", "vector", "hybrid"],
        )

    @application.get("/v1/metrics", response_model=MetricsSummary)
    def metrics() -> MetricsSummary:
        return application.state.metrics.snapshot(
            configured_embedding_provider.name
        )

    @application.get("/v1/documents", response_model=list[DocumentResponse])
    def list_documents(
        repo: DocumentRepository = Depends(get_repository),
    ) -> list[DocumentResponse]:
        return repo.list_documents()

    @application.post(
        "/v1/documents/text",
        response_model=DocumentResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_text_document(
        payload: TextDocumentRequest,
        repo: DocumentRepository = Depends(get_repository),
    ) -> DocumentResponse:
        result = repo.store_document(
            title=payload.title,
            text=payload.text,
            media_type="text/plain",
        )
        return result.document

    @application.post(
        "/v1/documents/upload",
        response_model=DocumentResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_document(
        file: UploadFile = File(...),
        repo: DocumentRepository = Depends(get_repository),
    ) -> DocumentResponse:
        filename = file.filename or "untitled"
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        try:
            text, media_type = parse_document(filename, content)
        except DocumentParseError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(error),
            ) from error

        result = repo.store_document(
            title=Path(filename).stem,
            filename=filename,
            text=text,
            media_type=media_type,
        )
        return result.document

    @application.delete(
        "/v1/documents/{document_id}",
        response_model=DeleteResponse,
    )
    def delete_document(
        document_id: str,
        repo: DocumentRepository = Depends(get_repository),
    ) -> DeleteResponse:
        deleted = repo.delete_document(document_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="文档不存在。",
            )
        return DeleteResponse(deleted=True, document_id=document_id)

    @application.post("/v1/query", response_model=QueryResponse)
    def query_documents(
        payload: QueryRequest,
        request: Request,
        repo: DocumentRepository = Depends(get_repository),
    ) -> QueryResponse:
        result = answer_question(
            repo.list_chunks(payload.document_ids),
            payload.question,
            payload.top_k,
            retrieval_mode=payload.retrieval_mode,
            embedding_provider=configured_embedding_provider,
            answer_mode=payload.answer_mode,
            answer_provider=configured_answer_provider,
            request_id=request.state.request_id,
        )
        request.state.fallback_count = len(result.metrics.fallback_reasons)
        log_event(
            "query_completed",
            request_id=request.state.request_id,
            retrieval_mode=result.metrics.retrieval_mode,
            embedding_provider=result.metrics.embedding_provider,
            answer_mode=result.metrics.answer_mode,
            retrieved_chunks=result.metrics.retrieved_chunks,
            retrieval_ms=round(result.metrics.retrieval_ms, 3),
            generation_ms=round(result.metrics.generation_ms, 3),
            verification_ms=round(result.metrics.verification_ms, 3),
            fallback_reasons=result.metrics.fallback_reasons,
        )
        return result

    return application


app = create_app()
