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
    assert health.json()["version"] == "0.4.0"
    assert health.json()["retrieval_modes"] == ["lexical", "vector", "hybrid"]
    assert health.json()["documents"] == 0
    assert query.status_code == 200
    assert "选择拒答" in query.json()["answer"]


def test_request_ids_metrics_and_log_redaction(tmp_path: Path, caplog) -> None:
    secret_question = "这个问题正文不应该出现在结构化日志中"
    with client_for(tmp_path / "test.db") as client:
        query = client.post(
            "/v1/query",
            headers={"X-Request-ID": "portfolio-test-request"},
            json={"question": secret_question},
        )
        metrics = client.get("/v1/metrics")

    assert query.headers["X-Request-ID"] == "portfolio-test-request"
    assert query.json()["metrics"]["request_id"] == "portfolio-test-request"
    assert metrics.json()["queries_total"] == 1
    assert metrics.json()["requests_total"] >= 1
    assert secret_question not in caplog.text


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
    assert query.json()["metrics"]["retrieval_mode"] == "hybrid"
    assert query.json()["metrics"]["embedding_provider"] == "hashing-vector-v1"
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


def test_query_can_be_limited_to_selected_documents(tmp_path: Path) -> None:
    unrelated_text = (
        "这份材料介绍校园摄影展的展陈规划、海报排版和灯光方案。"
        "团队需要完成场地测量、作品编号、讲解词和观众动线设计。"
        "展览结束后还要汇总反馈，整理后续宣传所需的图文素材。"
    )
    with client_for(tmp_path / "test.db") as client:
        relevant = client.post(
            "/v1/documents/text",
            json={"title": "后端说明", "text": SAMPLE_TEXT},
        ).json()
        unrelated = client.post(
            "/v1/documents/text",
            json={"title": "摄影展规划", "text": unrelated_text},
        ).json()

        selected_query = client.post(
            "/v1/query",
            json={
                "question": "SQLite 保存了什么？",
                "retrieval_mode": "lexical",
                "document_ids": [relevant["id"]],
            },
        )
        excluded_query = client.post(
            "/v1/query",
            json={
                "question": "SQLite 保存了什么？",
                "retrieval_mode": "lexical",
                "document_ids": [unrelated["id"]],
            },
        )

    assert selected_query.json()["citations"][0]["title"] == "后端说明"
    assert excluded_query.json()["citations"] == []
    assert "选择拒答" in excluded_query.json()["answer"]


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
