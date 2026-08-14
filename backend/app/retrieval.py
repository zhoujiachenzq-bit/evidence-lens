from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from .models import (
    CitationResponse,
    QueryMetrics,
    QueryResponse,
    VerificationCheck,
    VerificationResponse,
)
from .providers import (
    CitedAnswerProvider,
    EmbeddingProvider,
    HashingEmbeddingProvider,
    ProviderError,
)


RetrievalMode = Literal["lexical", "vector", "hybrid"]

STOP_WORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "in",
    "is",
    "are",
    "what",
    "why",
    "how",
    "一个",
    "哪些",
    "什么",
    "为什么",
    "应该",
    "如何",
    "可以",
    "需要",
    "的",
    "了",
    "和",
    "与",
    "在",
    "是",
}

MIN_EVIDENCE_SCORE = {
    "lexical": 0.5,
    "vector": 0.12,
    "hybrid": 0.22,
}


@dataclass(frozen=True)
class StoredChunk:
    id: str
    document_id: str
    title: str
    text: str


@dataclass(frozen=True)
class IndexedChunk:
    id: str
    document_id: str
    title: str
    text: str
    tokens: tuple[str, ...]
    term_frequency: Counter[str]


@dataclass(frozen=True)
class ScoredChunk:
    chunk: IndexedChunk
    score: float
    lexical_score: float = 0.0
    vector_score: float = 0.0


def token_weight(token: str) -> float:
    if re.fullmatch(r"[a-z0-9]+", token, re.IGNORECASE):
        return 1.0
    return 1.0 if len(token) > 1 else 0.12


def tokenize(value: str) -> list[str]:
    normalized = re.sub(r"[^\u4e00-\u9fffa-z0-9]+", " ", value.lower()).strip()
    words = re.findall(r"[a-z0-9]+", normalized)
    han_runs = re.findall(r"[\u4e00-\u9fff]+", normalized)
    han_tokens: list[str] = []

    for run in han_runs:
        characters = list(run)
        han_tokens.extend(characters)
        han_tokens.extend(
            characters[index] + characters[index + 1]
            for index in range(len(characters) - 1)
        )

    return [
        token
        for token in [*words, *han_tokens]
        if token and token not in STOP_WORDS
    ]


def split_sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in re.findall(r"[^。！？!?]+[。！？!?]?", text)
        if sentence.strip()
    ]


def chunk_text(text: str, max_length: int = 360) -> list[str]:
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]
    chunks: list[str] = []

    for paragraph in paragraphs:
        if len(paragraph) <= max_length:
            chunks.append(paragraph)
            continue

        buffer = ""
        for sentence in split_sentences(paragraph):
            if buffer and len(buffer) + len(sentence) > max_length:
                chunks.append(buffer)
                buffer = sentence
            else:
                buffer += sentence
        if buffer:
            chunks.append(buffer)

    return chunks


def build_index(chunks: list[StoredChunk]) -> list[IndexedChunk]:
    return [
        IndexedChunk(
            id=chunk.id,
            document_id=chunk.document_id,
            title=chunk.title,
            text=chunk.text,
            tokens=tuple(tokens := tokenize(chunk.text)),
            term_frequency=Counter(tokens),
        )
        for chunk in chunks
    ]


def _lexical_scores(index: list[IndexedChunk], query: str) -> dict[str, float]:
    query_tokens = set(tokenize(query))
    if not index or not query_tokens:
        return {}

    document_frequency: Counter[str] = Counter()
    for chunk in index:
        document_frequency.update(set(chunk.tokens))

    average_length = sum(len(chunk.tokens) for chunk in index) / len(index)
    k1 = 1.5
    b = 0.75
    scores: dict[str, float] = {}

    for chunk in index:
        score = 0.0
        for token in query_tokens:
            frequency = chunk.term_frequency.get(token, 0)
            if frequency == 0:
                continue
            docs_with_term = document_frequency[token]
            inverse_document_frequency = math.log(
                1
                + (len(index) - docs_with_term + 0.5)
                / (docs_with_term + 0.5)
            )
            length_ratio = len(chunk.tokens) / average_length if average_length else 1
            score += (
                token_weight(token)
                * inverse_document_frequency
                * (
                    frequency
                    * (k1 + 1)
                    / (frequency + k1 * (1 - b + b * length_ratio))
                )
            )
        if score > 0:
            scores[chunk.id] = score

    return scores


def retrieve(
    chunks: list[StoredChunk],
    query: str,
    limit: int = 3,
) -> list[ScoredChunk]:
    """Return the v0.2 BM25-compatible lexical ranking."""

    index = build_index(chunks)
    lexical_scores = _lexical_scores(index, query)
    scored = [
        ScoredChunk(
            chunk=chunk,
            score=lexical_scores[chunk.id],
            lexical_score=lexical_scores[chunk.id],
        )
        for chunk in index
        if chunk.id in lexical_scores
    ]
    return sorted(scored, key=lambda item: item.score, reverse=True)[:limit]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        raise ProviderError("Embedding vectors have incompatible dimensions.")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (
        left_norm * right_norm
    )


def retrieve_with_strategy(
    chunks: list[StoredChunk],
    query: str,
    limit: int = 3,
    *,
    mode: RetrievalMode = "hybrid",
    embedding_provider: EmbeddingProvider | None = None,
) -> list[ScoredChunk]:
    if mode == "lexical":
        return retrieve(chunks, query, limit)

    index = build_index(chunks)
    if not index or not query.strip():
        return []

    provider = embedding_provider or HashingEmbeddingProvider()
    query_vector = provider.embed_query(query)
    vectors = provider.embed_documents([chunk.text for chunk in index])
    if len(vectors) != len(index):
        raise ProviderError("Embedding provider returned the wrong vector count.")

    vector_scores = {
        chunk.id: max(cosine_similarity(query_vector, vector), 0.0)
        for chunk, vector in zip(index, vectors, strict=True)
    }
    lexical_scores = _lexical_scores(index, query)
    maximum_lexical = max(lexical_scores.values(), default=0.0)

    scored: list[ScoredChunk] = []
    for chunk in index:
        lexical_score = lexical_scores.get(chunk.id, 0.0)
        vector_score = vector_scores.get(chunk.id, 0.0)
        if mode == "vector":
            score = vector_score
            relevant_signal = vector_score >= 0.03
        else:
            normalized_lexical = (
                lexical_score / maximum_lexical if maximum_lexical else 0.0
            )
            score = 0.6 * normalized_lexical + 0.4 * vector_score
            relevant_signal = lexical_score > 0 or vector_score >= 0.08

        if relevant_signal and score > 0:
            scored.append(
                ScoredChunk(
                    chunk=chunk,
                    score=score,
                    lexical_score=lexical_score,
                    vector_score=vector_score,
                )
            )

    return sorted(scored, key=lambda item: item.score, reverse=True)[:limit]


def sentence_score(sentence: str, query_tokens: set[str]) -> float:
    sentence_tokens = tokenize(sentence)
    unique_tokens = set(sentence_tokens)
    overlap = sum(
        token_weight(token) * 2
        for token in query_tokens
        if token in unique_tokens
    )
    return overlap / max(math.sqrt(len(sentence_tokens)), 1)


def pick_evidence_sentences(
    retrieved: list[ScoredChunk],
    query: str,
) -> list[tuple[str, int, float]]:
    query_tokens = set(tokenize(query))
    candidates: list[tuple[str, int, float]] = []

    for citation_number, item in enumerate(retrieved, start=1):
        for sentence in split_sentences(item.chunk.text):
            if len(sentence) < 12:
                continue
            relevance = sentence_score(sentence, query_tokens)
            if relevance > 0:
                candidates.append((sentence, citation_number, relevance))

    if not candidates:
        for citation_number, item in enumerate(retrieved[:2], start=1):
            sentences = [sentence for sentence in split_sentences(item.chunk.text) if len(sentence) >= 12]
            if sentences:
                candidates.append((sentences[0], citation_number, item.score))

    candidates.sort(key=lambda item: item[2], reverse=True)
    unique: list[tuple[str, int, float]] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate[0] in seen:
            continue
        seen.add(candidate[0])
        unique.append(candidate)
        if len(unique) == 3:
            break
    return unique


def confidence_for(
    score: float,
    retrieved_count: int,
    mode: RetrievalMode,
    provider_name: str | None = None,
) -> str:
    threshold = evidence_threshold(mode, provider_name)
    if retrieved_count >= 2 and score >= threshold * 2:
        return "高"
    if retrieved_count >= 1 and score >= threshold:
        return "中"
    return "低"


def evidence_threshold(mode: RetrievalMode, provider_name: str | None) -> float:
    if provider_name and provider_name.startswith("fastembed:"):
        if mode == "vector":
            return 0.50
        if mode == "hybrid":
            return 0.40
    return MIN_EVIDENCE_SCORE[mode]


def evidence_is_sufficient(
    retrieved: list[ScoredChunk],
    query: str,
    mode: RetrievalMode,
    provider_name: str | None = None,
) -> bool:
    if not retrieved:
        return False
    top = retrieved[0]
    query_tokens = set(tokenize(query))
    query_weight = sum(token_weight(token) for token in query_tokens) or 1.0
    chunk_tokens = set(top.chunk.tokens)
    lexical_coverage = sum(
        token_weight(token) for token in query_tokens.intersection(chunk_tokens)
    ) / query_weight
    lexical_signal = lexical_coverage >= 0.20 or (
        lexical_coverage >= 0.10 and top.lexical_score >= 4.0
    )
    vector_signal = top.vector_score >= evidence_threshold("vector", provider_name)

    if mode == "lexical":
        return lexical_signal
    if mode == "vector":
        return top.score >= evidence_threshold("vector", provider_name)
    return lexical_signal or vector_signal


def _answer_claims(answer: str) -> list[str]:
    segments = re.findall(
        r".+?(?:[。！？!?](?:【\d+】)*|$)",
        answer.replace("\n", " "),
    )
    return [
        segment.strip()
        for segment in segments
        if len(re.sub(r"【\d+】", "", segment).strip()) >= 6
    ]


def verify_answer(
    answer: str,
    citations: list[CitationResponse],
    *,
    evidence_available: bool,
) -> tuple[VerificationResponse, float]:
    cited_numbers = [int(number) for number in re.findall(r"【(\d+)】", answer)]
    valid_numbers = bool(cited_numbers) and all(
        1 <= number <= len(citations) for number in cited_numbers
    )

    if not evidence_available:
        refused = (
            "证据不足" in answer
            or "选择拒答" in answer
            or "没有找到足够相关" in answer
        )
        passed = refused and not cited_numbers
        return (
            VerificationResponse(
                status="pass" if passed else "warning",
                label="验证通过" if passed else "需要复核",
                checks=[
                    VerificationCheck(label="低相关度时明确拒答", passed=refused),
                    VerificationCheck(label="未伪造引用", passed=not cited_numbers),
                    VerificationCheck(label="原文片段可回查", passed=True),
                ],
            ),
            1.0 if passed else 0.0,
        )

    claims = _answer_claims(answer)
    cited_claims = [claim for claim in claims if re.search(r"【\d+】", claim)]
    citation_coverage = len(cited_claims) / len(claims) if claims else 0.0

    claims_supported = True
    for claim in cited_claims:
        claim_tokens = set(tokenize(re.sub(r"【\d+】", "", claim)))
        claim_numbers = [int(number) for number in re.findall(r"【(\d+)】", claim)]
        evidence_tokens = {
            token
            for number in claim_numbers
            if 1 <= number <= len(citations)
            for token in tokenize(citations[number - 1].text)
        }
        if not claim_tokens or not claim_tokens.intersection(evidence_tokens):
            claims_supported = False
            break

    checks = [
        VerificationCheck(label="已找到相关证据", passed=True),
        VerificationCheck(label="引用编号有效", passed=valid_numbers),
        VerificationCheck(
            label="事实句引用覆盖完整",
            passed=bool(claims) and citation_coverage == 1.0,
        ),
        VerificationCheck(label="引用片段可提供词项支撑", passed=claims_supported),
    ]
    passed = all(check.passed for check in checks)
    return (
        VerificationResponse(
            status="pass" if passed else "warning",
            label="验证通过" if passed else "需要复核",
            checks=checks,
        ),
        citation_coverage,
    )


def answer_question(
    chunks: list[StoredChunk],
    query: str,
    limit: int = 3,
    *,
    retrieval_mode: RetrievalMode = "lexical",
    embedding_provider: EmbeddingProvider | None = None,
    answer_mode: Literal["extractive", "llm"] = "extractive",
    answer_provider: CitedAnswerProvider | None = None,
    request_id: str | None = None,
) -> QueryResponse:
    started = time.perf_counter()
    fallback_reasons: list[str] = []
    used_mode: str = retrieval_mode
    retrieval_started = time.perf_counter()
    try:
        retrieved = retrieve_with_strategy(
            chunks,
            query,
            limit,
            mode=retrieval_mode,
            embedding_provider=embedding_provider,
        )
    except ProviderError:
        retrieved = retrieve(chunks, query, limit)
        used_mode = "lexical-fallback"
        fallback_reasons.append("embedding_provider_error")
    retrieval_ms = (time.perf_counter() - retrieval_started) * 1_000

    top_score = retrieved[0].score if retrieved else 0.0
    threshold_mode: RetrievalMode = (
        retrieval_mode if used_mode == retrieval_mode else "lexical"
    )
    evidence_available = evidence_is_sufficient(
        retrieved,
        query,
        threshold_mode,
        embedding_provider.name if embedding_provider else None,
    )

    citations = [
        CitationResponse(
            number=index,
            chunk_id=item.chunk.id,
            document_id=item.chunk.document_id,
            title=item.chunk.title,
            text=item.chunk.text,
            score=item.score,
            lexical_score=item.lexical_score,
            vector_score=item.vector_score,
        )
        for index, item in enumerate(retrieved, start=1)
    ]

    generation_mode = "extractive"
    generation_started = time.perf_counter()
    if not evidence_available:
        answer = (
            "当前证据库没有找到足够相关的内容。系统选择拒答，"
            "请补充材料或换一个更具体的问题。"
        )
    elif answer_mode == "llm" and answer_provider is not None:
        try:
            answer = answer_provider.generate(
                question=query,
                evidence=[
                    (index, item.chunk.title, item.chunk.text)
                    for index, item in enumerate(retrieved, start=1)
                ],
            )
            generation_mode = answer_provider.name
        except ProviderError:
            evidence = pick_evidence_sentences(retrieved, query)
            answer = "".join(
                f"{sentence}【{citation_number}】"
                for sentence, citation_number, _ in evidence
            )
            generation_mode = "extractive-fallback"
            fallback_reasons.append("answer_provider_error")
    else:
        evidence = pick_evidence_sentences(retrieved, query)
        answer = "".join(
            f"{sentence}【{citation_number}】"
            for sentence, citation_number, _ in evidence
        )
    generation_ms = (time.perf_counter() - generation_started) * 1_000

    verification_started = time.perf_counter()
    verification, citation_coverage = verify_answer(
        answer,
        citations,
        evidence_available=evidence_available,
    )
    verification_ms = (time.perf_counter() - verification_started) * 1_000
    provider_name = embedding_provider.name if embedding_provider else None

    return QueryResponse(
        answer=answer,
        citations=citations,
        verification=verification,
        metrics=QueryMetrics(
            indexed_chunks=len(chunks),
            retrieved_chunks=len(retrieved),
            top_score=top_score,
            confidence=(
                confidence_for(
                    top_score,
                    len(retrieved),
                    threshold_mode,
                    embedding_provider.name if embedding_provider else None,
                )
                if retrieved
                else "—"
            ),
            elapsed_ms=(time.perf_counter() - started) * 1_000,
            retrieval_mode=used_mode,
            embedding_provider=provider_name,
            answer_mode=generation_mode,
            citation_coverage=citation_coverage,
            request_id=request_id,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            verification_ms=verification_ms,
            fallback_reasons=fallback_reasons,
        ),
    )
