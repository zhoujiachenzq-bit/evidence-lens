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

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one numeric vector for every input text."""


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

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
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


class CachedEmbeddingProvider:
    """Thread-safe in-memory cache around an embedding provider."""

    def __init__(self, provider: EmbeddingProvider):
        self.provider = provider
        self.name = provider.name
        self._cache: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        missing_texts: list[str] = []
        missing_keys: list[str] = []
        with self._lock:
            for key, text in zip(keys, texts, strict=True):
                if key not in self._cache:
                    missing_keys.append(key)
                    missing_texts.append(text)

        if missing_texts:
            generated = self.provider.embed(missing_texts)
            if len(generated) != len(missing_texts):
                raise ProviderError("Embedding provider returned the wrong vector count.")
            with self._lock:
                for key, vector in zip(missing_keys, generated, strict=True):
                    self._cache[key] = vector

        with self._lock:
            return [list(self._cache[key]) for key in keys]


@dataclass(frozen=True)
class OpenAICompatibleEmbeddingProvider:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 30.0

    @property
    def name(self) -> str:
        return f"openai-compatible:{self.model}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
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
    if base_url and api_key and model:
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
