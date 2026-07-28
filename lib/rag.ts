export type SourceDocument = {
  id: string;
  title: string;
  label?: string;
  text: string;
};

export type Chunk = {
  id: string;
  documentId: string;
  title: string;
  text: string;
  tokens: string[];
  termFrequency: Map<string, number>;
};

export type RagIndex = {
  chunks: Chunk[];
  documentFrequency: Map<string, number>;
  averageChunkLength: number;
};

export type Citation = {
  number: number;
  chunkId: string;
  title: string;
  text: string;
  score: number;
};

export type VerificationCheck = {
  label: string;
  passed: boolean;
};

export type AnswerResult = {
  answer: string;
  citations: Citation[];
  verification: {
    status: "idle" | "pass" | "warning";
    label: string;
    checks: VerificationCheck[];
  };
  metrics: {
    indexedChunks: number;
    retrievedChunks: number;
    topScore: number;
    confidence: "高" | "中" | "低" | "—";
    elapsedMs: number;
  };
};

type ScoredChunk = Chunk & { score: number };

function tokenWeight(token: string): number {
  if (/^[a-z0-9]+$/i.test(token)) return 1;
  return [...token].length > 1 ? 1 : 0.12;
}

const STOP_WORDS = new Set([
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
]);

export function tokenize(input: string): string[] {
  const normalized = input
    .normalize("NFKC")
    .toLowerCase()
    .replace(/[^\p{Script=Han}a-z0-9]+/gu, " ")
    .trim();

  const words = normalized.match(/[a-z0-9]+/g) ?? [];
  const hanRuns = normalized.match(/\p{Script=Han}+/gu) ?? [];
  const hanTokens: string[] = [];

  for (const run of hanRuns) {
    const characters = [...run];
    hanTokens.push(...characters);
    for (let index = 0; index < characters.length - 1; index += 1) {
      hanTokens.push(characters[index] + characters[index + 1]);
    }
  }

  return [...words, ...hanTokens].filter(
    (token) => token.length > 0 && !STOP_WORDS.has(token),
  );
}

export function chunkDocument(
  document: SourceDocument,
  maxLength = 360,
): Chunk[] {
  const paragraphs = document.text
    .split(/\n\s*\n/)
    .map((paragraph) => paragraph.trim())
    .filter(Boolean);
  const pieces: string[] = [];

  for (const paragraph of paragraphs) {
    if (paragraph.length <= maxLength) {
      pieces.push(paragraph);
      continue;
    }

    const sentences =
      paragraph.match(/[^。！？.!?]+[。！？.!?]?/g)?.map((item) => item.trim()) ??
      [paragraph];
    let buffer = "";

    for (const sentence of sentences) {
      if (buffer && buffer.length + sentence.length > maxLength) {
        pieces.push(buffer);
        buffer = sentence;
      } else {
        buffer += sentence;
      }
    }
    if (buffer) pieces.push(buffer);
  }

  return pieces.map((text, index) => {
    const tokens = tokenize(text);
    const termFrequency = new Map<string, number>();
    for (const token of tokens) {
      termFrequency.set(token, (termFrequency.get(token) ?? 0) + 1);
    }
    return {
      id: `${document.id}:${index}`,
      documentId: document.id,
      title: document.title,
      text,
      tokens,
      termFrequency,
    };
  });
}

export function buildIndex(documents: SourceDocument[]): RagIndex {
  const chunks = documents.flatMap((document) => chunkDocument(document));
  const documentFrequency = new Map<string, number>();

  for (const chunk of chunks) {
    for (const token of new Set(chunk.tokens)) {
      documentFrequency.set(token, (documentFrequency.get(token) ?? 0) + 1);
    }
  }

  const averageChunkLength =
    chunks.length === 0
      ? 0
      : chunks.reduce((sum, chunk) => sum + chunk.tokens.length, 0) /
        chunks.length;

  return { chunks, documentFrequency, averageChunkLength };
}

export function retrieve(
  index: RagIndex,
  query: string,
  limit = 3,
): ScoredChunk[] {
  const queryTokens = [...new Set(tokenize(query))];
  if (queryTokens.length === 0 || index.chunks.length === 0) return [];

  const k1 = 1.5;
  const b = 0.75;
  const scored = index.chunks.map((chunk) => {
    let score = 0;
    for (const token of queryTokens) {
      const frequency = chunk.termFrequency.get(token) ?? 0;
      if (frequency === 0) continue;
      const docsWithTerm = index.documentFrequency.get(token) ?? 0;
      const idf = Math.log(
        1 + (index.chunks.length - docsWithTerm + 0.5) / (docsWithTerm + 0.5),
      );
      const lengthRatio =
        index.averageChunkLength === 0
          ? 1
          : chunk.tokens.length / index.averageChunkLength;
      score +=
        tokenWeight(token) *
        idf *
        ((frequency * (k1 + 1)) /
          (frequency + k1 * (1 - b + b * lengthRatio)));
    }
    return { ...chunk, score };
  });

  return scored
    .filter((chunk) => chunk.score > 0)
    .sort((left, right) => right.score - left.score)
    .slice(0, limit);
}

function sentenceScore(sentence: string, queryTokens: Set<string>): number {
  const sentenceTokens = tokenize(sentence);
  const uniqueTokens = new Set(sentenceTokens);
  let overlap = 0;
  for (const token of queryTokens) {
    if (uniqueTokens.has(token)) overlap += tokenWeight(token) * 2;
  }
  return overlap / Math.max(Math.sqrt(sentenceTokens.length), 1);
}

function pickEvidenceSentences(
  chunks: ScoredChunk[],
  query: string,
): Array<{ sentence: string; citation: number; relevance: number }> {
  const queryTokens = new Set(tokenize(query));
  const candidates = chunks.flatMap((chunk, chunkIndex) => {
    const sentences =
      chunk.text.match(/[^。！？.!?]+[。！？.!?]?/g)?.map((item) => item.trim()) ??
      [chunk.text];
    return sentences
      .filter((sentence) => sentence.length >= 12)
      .map((sentence) => ({
        sentence,
        citation: chunkIndex + 1,
        relevance: sentenceScore(sentence, queryTokens),
      }));
  });

  return candidates
    .sort((left, right) => right.relevance - left.relevance)
    .filter(
      (candidate, index, all) =>
        candidate.relevance > 0 &&
        all.findIndex((item) => item.sentence === candidate.sentence) === index,
    )
    .slice(0, 3);
}

function confidenceFor(score: number, retrieved: number): "高" | "中" | "低" {
  if (retrieved >= 2 && score >= 4) return "高";
  if (retrieved >= 1 && score >= 1.5) return "中";
  return "低";
}

export function answerQuestion(
  index: RagIndex,
  query: string,
  limit = 3,
): AnswerResult {
  const started = globalThis.performance?.now?.() ?? Date.now();
  const retrieved = retrieve(index, query, limit);
  const citations: Citation[] = retrieved.map((chunk, indexValue) => ({
    number: indexValue + 1,
    chunkId: chunk.id,
    title: chunk.title,
    text: chunk.text,
    score: chunk.score,
  }));
  const evidence = pickEvidenceSentences(retrieved, query);
  const topScore = retrieved[0]?.score ?? 0;
  const confidence = confidenceFor(topScore, retrieved.length);

  let answer: string;
  if (evidence.length === 0 || topScore < 0.65) {
    answer =
      "当前证据库没有找到足够相关的内容。系统选择拒答，请补充材料或换一个更具体的问题。";
  } else {
    answer = evidence
      .map((item) => `${item.sentence}【${item.citation}】`)
      .join("");
  }

  const citedNumbers = [...answer.matchAll(/【(\d+)】/g)].map((match) =>
    Number(match[1]),
  );
  const citationsValid =
    citedNumbers.length > 0 &&
    citedNumbers.every(
      (number) => number >= 1 && number <= citations.length,
    );
  const evidenceAvailable = retrieved.length > 0 && topScore >= 0.65;
  const refusedSafely = !evidenceAvailable && !citationsValid;
  const passed = evidenceAvailable ? citationsValid : refusedSafely;
  const elapsed = (globalThis.performance?.now?.() ?? Date.now()) - started;

  return {
    answer,
    citations,
    verification: {
      status: passed ? "pass" : "warning",
      label: passed ? "验证通过" : "需要复核",
      checks: [
        {
          label: evidenceAvailable ? "已找到相关证据" : "低相关度时明确拒答",
          passed: evidenceAvailable || refusedSafely,
        },
        {
          label: evidenceAvailable ? "引用编号有效" : "未伪造引用",
          passed: evidenceAvailable ? citationsValid : citedNumbers.length === 0,
        },
        {
          label: "原文片段可回查",
          passed: citations.length === retrieved.length,
        },
      ],
    },
    metrics: {
      indexedChunks: index.chunks.length,
      retrievedChunks: retrieved.length,
      topScore,
      confidence,
      elapsedMs: elapsed,
    },
  };
}
