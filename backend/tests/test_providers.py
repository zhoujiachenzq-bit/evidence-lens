from __future__ import annotations

import sys
from types import SimpleNamespace

from app.providers import FastEmbedEmbeddingProvider, embedding_provider_from_environment


def test_fastembed_is_lazy_and_uses_query_and_passage_methods(monkeypatch) -> None:
    calls: list[tuple[str, object]] = []

    class FakeTextEmbedding:
        def __init__(self, *, model_name: str, cache_dir: str | None) -> None:
            calls.append(("init", (model_name, cache_dir)))

        def passage_embed(self, texts: list[str]):
            calls.append(("passage", texts))
            yield from ([1.0, 0.0] for _ in texts)

        def query_embed(self, text: str):
            calls.append(("query", text))
            yield [0.0, 1.0]

    monkeypatch.setitem(
        sys.modules,
        "fastembed",
        SimpleNamespace(TextEmbedding=FakeTextEmbedding),
    )
    provider = FastEmbedEmbeddingProvider("local-test-model", "cache-path")

    assert provider.loaded is False
    assert provider.embed_query("问题") == [0.0, 1.0]
    assert provider.embed_documents(["材料一", "材料二"]) == [
        [1.0, 0.0],
        [1.0, 0.0],
    ]
    assert provider.loaded is True
    assert [call[0] for call in calls] == ["init", "query", "passage"]


def test_environment_selects_fastembed_without_loading(monkeypatch) -> None:
    monkeypatch.setenv("EVIDENCE_LENS_EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setenv("EVIDENCE_LENS_FASTEMBED_MODEL", "BAAI/test-model")
    provider = embedding_provider_from_environment()

    assert provider.name == "fastembed:BAAI/test-model"
    assert provider.loaded is False
