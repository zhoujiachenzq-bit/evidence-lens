from __future__ import annotations

import os
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    DeleteResponse,
    DocumentResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    TextDocumentRequest,
)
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
        version="0.3.0",
    )
    application.state.repository = repository
    application.state.embedding_provider = configured_embedding_provider
    application.state.answer_provider = configured_answer_provider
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
        allow_headers=["Content-Type"],
    )

    @application.get("/health", response_model=HealthResponse)
    def health(
        repo: DocumentRepository = Depends(get_repository),
    ) -> HealthResponse:
        documents, chunks = repo.counts()
        return HealthResponse(
            status="ok",
            service="evidence-lens-api",
            version="0.3.0",
            documents=documents,
            chunks=chunks,
            embedding_provider=configured_embedding_provider.name,
            answer_provider=(
                configured_answer_provider.name
                if configured_answer_provider is not None
                else None
            ),
            retrieval_modes=["lexical", "vector", "hybrid"],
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
        repo: DocumentRepository = Depends(get_repository),
    ) -> QueryResponse:
        return answer_question(
            repo.list_chunks(payload.document_ids),
            payload.question,
            payload.top_k,
            retrieval_mode=payload.retrieval_mode,
            embedding_provider=configured_embedding_provider,
            answer_mode=payload.answer_mode,
            answer_provider=configured_answer_provider,
        )

    return application


app = create_app()
