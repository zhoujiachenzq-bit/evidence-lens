from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .models import DocumentResponse
from .retrieval import StoredChunk, chunk_text, tokenize


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    filename TEXT,
    media_type TEXT NOT NULL,
    content_sha256 TEXT NOT NULL UNIQUE,
    character_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    UNIQUE(document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_document_id_idx
ON chunks(document_id);
"""


@dataclass(frozen=True)
class StoredDocumentResult:
    document: DocumentResponse
    created: bool


class DocumentRepository:
    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)

    def connect(self) -> sqlite3.Connection:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)

    def store_document(
        self,
        *,
        title: str,
        text: str,
        media_type: str,
        filename: str | None = None,
    ) -> StoredDocumentResult:
        normalized_text = text.strip()
        digest = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
        document_id = f"doc_{digest[:20]}"

        with self.connect() as connection:
            existing = connection.execute(
                """
                SELECT d.*, COUNT(c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                WHERE d.content_sha256 = ?
                GROUP BY d.id
                """,
                (digest,),
            ).fetchone()
            if existing:
                return StoredDocumentResult(
                    document=self._row_to_document(existing, created=False),
                    created=False,
                )

            created_at = datetime.now(UTC).isoformat()
            chunks = chunk_text(normalized_text)
            connection.execute(
                """
                INSERT INTO documents (
                    id, title, filename, media_type, content_sha256,
                    character_count, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    title.strip(),
                    filename,
                    media_type,
                    digest,
                    len(normalized_text),
                    created_at,
                ),
            )
            connection.executemany(
                """
                INSERT INTO chunks (
                    id, document_id, chunk_index, text, token_count
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        f"{document_id}:{index}",
                        document_id,
                        index,
                        chunk,
                        len(tokenize(chunk)),
                    )
                    for index, chunk in enumerate(chunks)
                ],
            )

        return StoredDocumentResult(
            document=DocumentResponse(
                id=document_id,
                title=title.strip(),
                filename=filename,
                media_type=media_type,
                character_count=len(normalized_text),
                chunk_count=len(chunks),
                created_at=datetime.fromisoformat(created_at),
                created=True,
            ),
            created=True,
        )

    def list_documents(self) -> list[DocumentResponse]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT d.*, COUNT(c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.created_at DESC
                """
            ).fetchall()
        return [self._row_to_document(row, created=False) for row in rows]

    def list_chunks(
        self,
        document_ids: list[str] | None = None,
    ) -> list[StoredChunk]:
        with self.connect() as connection:
            query = """
                SELECT c.id, c.document_id, d.title, c.text
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
            """
            parameters: tuple[str, ...] = ()
            if document_ids is not None:
                if not document_ids:
                    return []
                placeholders = ", ".join("?" for _ in document_ids)
                query += f" WHERE c.document_id IN ({placeholders})"
                parameters = tuple(document_ids)
            query += " ORDER BY d.created_at DESC, c.chunk_index ASC"
            rows = connection.execute(query, parameters).fetchall()
        return [
            StoredChunk(
                id=row["id"],
                document_id=row["document_id"],
                title=row["title"],
                text=row["text"],
            )
            for row in rows
        ]

    def delete_document(self, document_id: str) -> bool:
        with self.connect() as connection:
            result = connection.execute(
                "DELETE FROM documents WHERE id = ?",
                (document_id,),
            )
        return result.rowcount > 0

    def counts(self) -> tuple[int, int]:
        with self.connect() as connection:
            documents = connection.execute(
                "SELECT COUNT(*) FROM documents"
            ).fetchone()[0]
            chunks = connection.execute(
                "SELECT COUNT(*) FROM chunks"
            ).fetchone()[0]
        return documents, chunks

    @staticmethod
    def _row_to_document(
        row: sqlite3.Row,
        *,
        created: bool,
    ) -> DocumentResponse:
        return DocumentResponse(
            id=row["id"],
            title=row["title"],
            filename=row["filename"],
            media_type=row["media_type"],
            character_count=row["character_count"],
            chunk_count=row["chunk_count"],
            created_at=datetime.fromisoformat(row["created_at"]),
            created=created,
        )
