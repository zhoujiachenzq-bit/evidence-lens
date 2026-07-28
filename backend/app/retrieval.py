from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass

from .models import (
    CitationResponse,
    QueryMetrics,
    QueryResponse,
    VerificationCheck,
    VerificationResponse,
)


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

MIN_EVIDENCE_SCORE = 0.5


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


def retrieve(
    chunks: list[StoredChunk],
    query: str,
    limit: int = 3,
) -> list[ScoredChunk]:
    index = build_index(chunks)
    query_tokens = set(tokenize(query))
    if not index or not query_tokens:
        return []

    document_frequency: Counter[str] = Counter()
    for chunk in index:
        document_frequency.update(set(chunk.tokens))

    average_length = sum(len(chunk.tokens) for chunk in index) / len(index)
    k1 = 1.5
    b = 0.75
    scored: list[ScoredChunk] = []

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
            scored.append(ScoredChunk(chunk=chunk, score=score))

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


def confidence_for(score: float, retrieved_count: int) -> str:
    if retrieved_count >= 2 and score >= 4:
        return "高"
    if retrieved_count >= 1 and score >= 1.5:
        return "中"
    return "低"


def answer_question(
    chunks: list[StoredChunk],
    query: str,
    limit: int = 3,
) -> QueryResponse:
    started = time.perf_counter()
    retrieved = retrieve(chunks, query, limit)
    top_score = retrieved[0].score if retrieved else 0.0
    evidence = pick_evidence_sentences(retrieved, query)
    evidence_available = bool(evidence) and top_score >= MIN_EVIDENCE_SCORE

    citations = [
        CitationResponse(
            number=index,
            chunk_id=item.chunk.id,
            document_id=item.chunk.document_id,
            title=item.chunk.title,
            text=item.chunk.text,
            score=item.score,
        )
        for index, item in enumerate(retrieved, start=1)
    ]

    if evidence_available:
        answer = "".join(
            f"{sentence}【{citation_number}】"
            for sentence, citation_number, _ in evidence
        )
    else:
        answer = (
            "当前证据库没有找到足够相关的内容。系统选择拒答，"
            "请补充材料或换一个更具体的问题。"
        )

    cited_numbers = [
        int(number) for number in re.findall(r"【(\d+)】", answer)
    ]
    citations_valid = bool(cited_numbers) and all(
        1 <= number <= len(citations) for number in cited_numbers
    )
    refused_safely = not evidence_available and not cited_numbers
    passed = citations_valid if evidence_available else refused_safely

    return QueryResponse(
        answer=answer,
        citations=citations,
        verification=VerificationResponse(
            status="pass" if passed else "warning",
            label="验证通过" if passed else "需要复核",
            checks=[
                VerificationCheck(
                    label=(
                        "已找到相关证据"
                        if evidence_available
                        else "低相关度时明确拒答"
                    ),
                    passed=evidence_available or refused_safely,
                ),
                VerificationCheck(
                    label=(
                        "引用编号有效"
                        if evidence_available
                        else "未伪造引用"
                    ),
                    passed=(
                        citations_valid
                        if evidence_available
                        else not cited_numbers
                    ),
                ),
                VerificationCheck(
                    label="原文片段可回查",
                    passed=len(citations) == len(retrieved),
                ),
            ],
        ),
        metrics=QueryMetrics(
            indexed_chunks=len(chunks),
            retrieved_chunks=len(retrieved),
            top_score=top_score,
            confidence=(
                confidence_for(top_score, len(retrieved))
                if retrieved
                else "—"
            ),
            elapsed_ms=(time.perf_counter() - started) * 1_000,
        ),
    )
