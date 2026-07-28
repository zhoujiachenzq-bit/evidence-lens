from app.retrieval import StoredChunk, answer_question, chunk_text, retrieve, tokenize


def test_tokenize_supports_english_and_chinese_bigrams() -> None:
    tokens = tokenize("FastAPI 支持中文检索")

    assert "fastapi" in tokens
    assert "中文" in tokens
    assert "检索" in tokens


def test_chunk_text_preserves_long_document_content() -> None:
    text = "第一段内容。" * 80
    chunks = chunk_text(text, max_length=120)

    assert len(chunks) > 1
    assert "".join(chunks) == text
    assert all(len(chunk) <= 120 for chunk in chunks)


def test_retrieve_ranks_relevant_chunk_first() -> None:
    chunks = [
        StoredChunk("a:0", "a", "API", "FastAPI 使用 Pydantic 定义接口契约。"),
        StoredChunk("b:0", "b", "Music", "爵士乐通常包含即兴演奏。"),
    ]

    results = retrieve(chunks, "FastAPI 接口契约", 2)

    assert results[0].chunk.document_id == "a"


def test_answer_emits_citations_and_refuses_weak_evidence() -> None:
    chunks = [
        StoredChunk(
            "rag:0",
            "rag",
            "RAG",
            "可靠的 RAG 系统必须保存证据片段，并检查每个引用是否有效。",
        )
    ]

    supported = answer_question(chunks, "RAG 为什么需要引用？")
    unsupported = answer_question(chunks, "如何制作意大利面？")

    assert "【1】" in supported.answer
    assert supported.verification.status == "pass"
    assert "选择拒答" in unsupported.answer
    assert unsupported.citations == []
