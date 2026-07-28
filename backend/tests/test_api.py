from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


SAMPLE_TEXT = (
    "EvidenceLens 使用 FastAPI 暴露文档写入和检索接口。"
    "SQLite 保存文档元数据和可追溯片段。"
    "查询返回答案、引用、检索分数和验证结果。"
    "服务重启后，已经写入的文档仍然可以被重新加载和查询。"
)


def client_for(database_path: Path) -> TestClient:
    return TestClient(create_app(database_path))


def test_health_and_empty_query(tmp_path: Path) -> None:
    with client_for(tmp_path / "test.db") as client:
        health = client.get("/health")
        query = client.post(
            "/v1/query",
            json={"question": "系统如何检索文档？"},
        )

    assert health.status_code == 200
    assert health.json()["documents"] == 0
    assert query.status_code == 200
    assert "选择拒答" in query.json()["answer"]


def test_text_document_persists_and_can_be_queried(tmp_path: Path) -> None:
    database_path = tmp_path / "test.db"
    with client_for(database_path) as client:
        created = client.post(
            "/v1/documents/text",
            json={"title": "后端说明", "text": SAMPLE_TEXT},
        )
        query = client.post(
            "/v1/query",
            json={"question": "SQLite 保存了什么？", "top_k": 3},
        )

    with client_for(database_path) as restarted_client:
        documents = restarted_client.get("/v1/documents")

    assert created.status_code == 201
    assert created.json()["chunk_count"] == 1
    assert "【1】" in query.json()["answer"]
    assert query.json()["citations"][0]["title"] == "后端说明"
    assert len(documents.json()) == 1


def test_duplicate_content_is_idempotent(tmp_path: Path) -> None:
    with client_for(tmp_path / "test.db") as client:
        first = client.post(
            "/v1/documents/text",
            json={"title": "第一次", "text": SAMPLE_TEXT},
        )
        second = client.post(
            "/v1/documents/text",
            json={"title": "第二次", "text": SAMPLE_TEXT},
        )
        documents = client.get("/v1/documents")

    assert first.json()["id"] == second.json()["id"]
    assert second.json()["created"] is False
    assert len(documents.json()) == 1


def test_markdown_upload_and_delete(tmp_path: Path) -> None:
    markdown = (
        "# Retrieval\n\n"
        "Markdown 文档可以上传到 EvidenceLens。"
        "解析后的正文写入 SQLite，并按段落切分为可追溯片段。"
        "删除文档时，关联片段通过外键级联删除。"
    )
    with client_for(tmp_path / "test.db") as client:
        uploaded = client.post(
            "/v1/documents/upload",
            files={"file": ("retrieval.md", markdown.encode("utf-8"), "text/markdown")},
        )
        document_id = uploaded.json()["id"]
        deleted = client.delete(f"/v1/documents/{document_id}")
        health = client.get("/health")

    assert uploaded.status_code == 201
    assert uploaded.json()["media_type"] == "text/markdown"
    assert deleted.status_code == 200
    assert health.json()["documents"] == 0
    assert health.json()["chunks"] == 0


def test_upload_rejects_unsupported_or_short_files(tmp_path: Path) -> None:
    with client_for(tmp_path / "test.db") as client:
        unsupported = client.post(
            "/v1/documents/upload",
            files={"file": ("notes.docx", b"not-a-docx", "application/octet-stream")},
        )
        too_short = client.post(
            "/v1/documents/upload",
            files={"file": ("notes.txt", b"too short", "text/plain")},
        )

    assert unsupported.status_code == 422
    assert too_short.status_code == 422
