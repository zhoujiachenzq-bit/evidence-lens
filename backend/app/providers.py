from __future__ import annotations

import hashlib
import math
import os
import re
import threading
from dataclasses import dataclass
from typing import Protocol, Sequence

import httpx


class ProviderError(RuntimeError):
    """Raised when a configured model provider cannot return a valid result."""


class EmbeddingProvider(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode passages using the provider's document representation."""

    def embed_query(self, text: str) -> list[float]:
        """Encode one search query using the provider's query representation."""


class CitedAnswerProvider(Protocol):
    name: str

    def generate(
        self,
        *,
        question: str,
        evidence: Sequence[tuple[int, str, str]],
    ) -> str:
        """Generate an answer using numbered evidence snippets."""


def _unit_vector(values: list[float]) -> list[float]:
    magnitude = math.sqrt(sum(value * value for value in values))
    if magnitude == 0:
        return values
    return [value / magnitude for value in values]


@dataclass(frozen=True)
class HashingEmbeddingProvider:
    """Offline vector baseline used when no semantic provider is configured.

    This provider hashes lexical features into a fixed-size vector. It makes the
    vector and hybrid pipelines reproducible, but it is deliberately not
    presented as a semantic model.
    """

    dimensions: int = 384
    name: str = "hashing-vector-v1"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            values = [0.0] * self.dimensions
            normalized = re.sub(
                r"[^\u4e00-\u9fffa-z0-9]+", " ", text.lower()
            ).strip()
            weighted_features: list[tuple[str, float]] = [
                (word, 1.0) for word in re.findall(r"[a-z0-9]+", normalized)
            ]
            for run in re.findall(r"[\u4e00-\u9fff]+", normalized):
                characters = list(run)
                weighted_features.extend((character, 0.12) for character in characters)
                weighted_features.extend(
                    (characters[index] + characters[index + 1], 1.0)
                    for index in range(len(characters) - 1)
                )
            for feature, weight in weighted_features:
                digest = hashlib.blake2b(
                    feature.encode("utf-8"), digest_size=8
                ).digest()
                bucket = int.from_bytes(digest[:4], "big") % self.dimensions
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                values[bucket] += sign * weight
            vectors.append(_unit_vector(values))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Backward-compatible alias for the v0.3 provider contract."""
        return self.embed_documents(texts)


class FastEmbedEmbeddingProvider:
    """Lazy CPU semantic embeddings backed by quantized ONNX weights."""

    def __init__(
        self,
        model: str = "BAAI/bge-small-zh-v1.5",
        cache_dir: str | None = None,
    ) -> None:
        self.model = model
        self.cache_dir = cache_dir
        self.name = f"fastembed:{model}"
        self._model: object | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(
                    model_name=self.model,
                    cache_dir=self.cache_dir,
                )
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                raise ProviderError(f"FastEmbed model could not load: {error}") from error
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = self._load().passage_embed(list(texts))
            return [[float(value) for value in vector] for vector in vectors]
        except ProviderError:
            raise
        except Exception as error:  # provider boundary: normalize runtime failures
            raise ProviderError(f"FastEmbed passage encoding failed: {error}") from error

    def embed_query(self, text: str) -> list[float]:
        try:
            vector = next(iter(self._load().query_embed(text)))
            return [float(value) for value in vector]
        except ProviderError:
            raise
        except Exception as error:  # provider boundary: normalize runtime failures
            raise ProviderError(f"FastEmbed query encoding failed: {error}") from error


class CachedEmbeddingProvider:
    """Thread-safe in-memory cache around an embedding provider."""

    def __init__(self, provider: EmbeddingProvider):
        self.provider = provider
        self.name = provider.name
        self._document_cache: dict[str, list[float]] = {}
        self._query_cache: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return bool(getattr(self.provider, "loaded", True))

    @property
    def model(self) -> str | None:
        return getattr(self.provider, "model", None)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        missing_texts: list[str] = []
        missing_keys: list[str] = []
        with self._lock:
            for key, text in zip(keys, texts, strict=True):
                if key not in self._document_cache:
                    missing_keys.append(key)
                    missing_texts.append(text)

        if missing_texts:
            generated = self.provider.embed_documents(missing_texts)
            if len(generated) != len(missing_texts):
                raise ProviderError("Embedding provider returned the wrong vector count.")
            with self._lock:
                for key, vector in zip(missing_keys, generated, strict=True):
                    self._document_cache[key] = vector

        with self._lock:
            return [list(self._document_cache[key]) for key in keys]

    def embed_query(self, text: str) -> list[float]:
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self._lock:
            cached = self._query_cache.get(key)
        if cached is not None:
            return list(cached)
        vector = self.provider.embed_query(text)
        with self._lock:
            self._query_cache[key] = vector
        return list(vector)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embed_documents(texts)


@dataclass(frozen=True)
class OpenAICompatibleEmbeddingProvider:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 30.0

    @property
    def name(self) -> str:
        return f"openai-compatible:{self.model}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = httpx.post(
                f"{self.base_url.rstrip('/')}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": list(texts)},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            ordered = sorted(payload["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in ordered]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            raise ProviderError(f"Embedding request failed: {error}") from error

        if len(vectors) != len(texts) or not all(
            isinstance(vector, list) and vector for vector in vectors
        ):
            raise ProviderError("Embedding provider returned an invalid response.")
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@dataclass(frozen=True)
class OpenAICompatibleCitedAnswerProvider:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 45.0

    @property
    def name(self) -> str:
        return f"openai-compatible:{self.model}"

    def generate(
        self,
        *,
        question: str,
        evidence: Sequence[tuple[int, str, str]],
    ) -> str:
        evidence_text = "\n\n".join(
            f"【{number}】{title}\n{text}" for number, title, text in evidence
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "你是 EvidenceLens 的证据回答器。只能使用给定证据回答；"
                    "每个事实句末尾必须附带对应的【编号】。证据不足时只回答："
                    "当前证据不足，无法回答。不要使用自身知识补充事实。"
                ),
            },
            {
                "role": "user",
                "content": f"问题：{question}\n\n证据：\n{evidence_text}",
            },
        ]
        try:
            response = httpx.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0,
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            raise ProviderError(f"Answer generation failed: {error}") from error

        if not isinstance(content, str) or not content.strip():
            raise ProviderError("Answer provider returned empty content.")
        return content.strip()


def embedding_provider_from_environment() -> EmbeddingProvider:
    base_url = os.getenv("EVIDENCE_LENS_EMBEDDING_BASE_URL") or os.getenv(
        "EVIDENCE_LENS_MODEL_BASE_URL"
    )
    api_key = os.getenv("EVIDENCE_LENS_EMBEDDING_API_KEY") or os.getenv(
        "EVIDENCE_LENS_MODEL_API_KEY"
    )
    model = os.getenv("EVIDENCE_LENS_EMBEDDING_MODEL")
    provider = os.getenv("EVIDENCE_LENS_EMBEDDING_PROVIDER", "").strip().lower()

    if provider in {"fastembed", "bge"}:
        fastembed_model = os.getenv(
            "EVIDENCE_LENS_FASTEMBED_MODEL", "BAAI/bge-small-zh-v1.5"
        )
        cache_dir = os.getenv("EVIDENCE_LENS_MODEL_CACHE")
        return CachedEmbeddingProvider(
            FastEmbedEmbeddingProvider(fastembed_model, cache_dir)
        )

    if provider in {"openai", "openai-compatible"} and not (
        base_url and api_key and model
    ):
        return CachedEmbeddingProvider(HashingEmbeddingProvider())

    if (provider in {"openai", "openai-compatible"} or not provider) and (
        base_url and api_key and model
    ):
        return CachedEmbeddingProvider(
            OpenAICompatibleEmbeddingProvider(base_url, api_key, model)
        )
    return CachedEmbeddingProvider(HashingEmbeddingProvider())


def answer_provider_from_environment() -> CitedAnswerProvider | None:
    base_url = os.getenv("EVIDENCE_LENS_CHAT_BASE_URL") or os.getenv(
        "EVIDENCE_LENS_MODEL_BASE_URL"
    )
    api_key = os.getenv("EVIDENCE_LENS_CHAT_API_KEY") or os.getenv(
        "EVIDENCE_LENS_MODEL_API_KEY"
    )
    model = os.getenv("EVIDENCE_LENS_CHAT_MODEL")
    if base_url and api_key and model:
        return OpenAICompatibleCitedAnswerProvider(base_url, api_key, model)
    return None
