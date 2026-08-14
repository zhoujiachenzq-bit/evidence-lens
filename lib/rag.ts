export type SourceDocument = {
  id: string;
  title: string;
  label?: string;
  text: string;
};

export type RetrievalMode = "lexical" | "vector" | "hybrid";

export type Chunk = {
  id: string;
  documentId: string;
  title: string;
  text: string;
  tokens: string[];
  termFrequency: Map<string, number>;
  vector: number[];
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
  lexicalScore: number;
  vectorScore: number;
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
    retrievalMode: RetrievalMode;
    citationCoverage: number;
  };
};

type ScoredChunk = Chunk & {
  score: number;
  lexicalScore: number;
  vectorScore: number;
};

const VECTOR_DIMENSIONS = 256;
const MIN_EVIDENCE_SCORE: Record<RetrievalMode, number> = {
  lexical: 0.65,
  vector: 0.12,
  hybrid: 0.22,
};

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

function stableHash(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

export function hashingVector(
  text: string,
  dimensions = VECTOR_DIMENSIONS,
): number[] {
  const vector = Array.from({ length: dimensions }, () => 0);
  for (const token of tokenize(text)) {
    const hash = stableHash(token);
    const bucket = hash % dimensions;
    const sign = (hash & 0x80000000) === 0 ? 1 : -1;
    vector[bucket] += sign * tokenWeight(token);
  }
  const magnitude = Math.sqrt(
    vector.reduce((sum, value) => sum + value * value, 0),
  );
  return magnitude === 0 ? vector : vector.map((value) => value / magnitude);
}

function cosineSimilarity(left: number[], right: number[]): number {
  if (left.length !== right.length || left.length === 0) return 0;
  return left.reduce((sum, value, index) => sum + value * right[index], 0);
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
      vector: hashingVector(text),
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

function lexicalScore(
  index: RagIndex,
  chunk: Chunk,
  queryTokens: string[],
): number {
  const k1 = 1.5;
  const b = 0.75;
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
  return score;
}

export function retrieve(
  index: RagIndex,
  query: string,
  limit = 3,
  mode: RetrievalMode = "lexical",
): ScoredChunk[] {
  const queryTokens = [...new Set(tokenize(query))];
  if (queryTokens.length === 0 || index.chunks.length === 0) return [];

  const queryVector = hashingVector(query);
  const raw = index.chunks.map((chunk) => ({
    chunk,
    lexicalScore: lexicalScore(index, chunk, queryTokens),
    vectorScore: Math.max(cosineSimilarity(queryVector, chunk.vector), 0),
  }));
  const maximumLexical = Math.max(
    0,
    ...raw.map((item) => item.lexicalScore),
  );

  return raw
    .map(({ chunk, lexicalScore: lexical, vectorScore }) => {
      const normalizedLexical =
        maximumLexical === 0 ? 0 : lexical / maximumLexical;
      const score =
        mode === "lexical"
          ? lexical
          : mode === "vector"
            ? vectorScore
            : 0.6 * normalizedLexical + 0.4 * vectorScore;
      return {
        ...chunk,
        score,
        lexicalScore: lexical,
        vectorScore,
      };
    })
    .filter((chunk) => {
      if (mode === "lexical") return chunk.lexicalScore > 0;
      if (mode === "vector") return chunk.vectorScore >= 0.03;
      return chunk.lexicalScore > 0 || chunk.vectorScore >= 0.08;
    })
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
  let candidates = chunks.flatMap((chunk, chunkIndex) => {
    const sentences =
      chunk.text.match(/[^。！？.!?]+[。！？.!?]?/g)?.map((item) => item.trim()) ??
      [chunk.text];
    return sentences
      .filter((sentence) => sentence.length >= 12)
      .map((sentence) => ({
        sentence,
        citation: chunkIndex + 1,
        relevance: sentenceScore(sentence, queryTokens),
      }))
      .filter((candidate) => candidate.relevance > 0);
  });

  if (candidates.length === 0) {
    candidates = chunks.slice(0, 2).flatMap((chunk, chunkIndex) => {
      const sentence = chunk.text
        .match(/[^。！？.!?]+[。！？.!?]?/g)
        ?.map((item) => item.trim())
        .find((item) => item.length >= 12);
      return sentence
        ? [{ sentence, citation: chunkIndex + 1, relevance: chunk.score }]
        : [];
    });
  }

  return candidates
    .sort((left, right) => right.relevance - left.relevance)
    .filter(
      (candidate, index, all) =>
        all.findIndex((item) => item.sentence === candidate.sentence) === index,
    )
    .slice(0, 3);
}

function confidenceFor(
  score: number,
  retrieved: number,
  mode: RetrievalMode,
): "高" | "中" | "低" {
  const threshold = MIN_EVIDENCE_SCORE[mode];
  if (retrieved >= 2 && score >= threshold * 2) return "高";
  if (retrieved >= 1 && score >= threshold) return "中";
  return "低";
}

function answerClaims(answer: string): string[] {
  return (
    answer.replace(/\n/g, " ").match(/.+?(?:[。！？!?](?:【\d+】)*|$)/g) ?? []
  )
    .map((segment) => segment.trim())
    .filter(
      (segment) => segment.replace(/【\d+】/g, "").trim().length >= 6,
    );
}

export function verifyAnswer(
  answer: string,
  citations: Citation[],
  evidenceAvailable: boolean,
): {
  verification: AnswerResult["verification"];
  citationCoverage: number;
} {
  const citedNumbers = [...answer.matchAll(/【(\d+)】/g)].map((match) =>
    Number(match[1]),
  );
  const validNumbers =
    citedNumbers.length > 0 &&
    citedNumbers.every(
      (number) => number >= 1 && number <= citations.length,
    );

  if (!evidenceAvailable) {
    const refused =
      /证据不足|选择拒答|没有找到足够相关/.test(answer) &&
      citedNumbers.length === 0;
    return {
      verification: {
        status: refused ? "pass" : "warning",
        label: refused ? "验证通过" : "需要复核",
        checks: [
          { label: "低相关度时明确拒答", passed: refused },
          { label: "未伪造引用", passed: citedNumbers.length === 0 },
          { label: "原文片段可回查", passed: true },
        ],
      },
      citationCoverage: refused ? 1 : 0,
    };
  }

  const claims = answerClaims(answer);
  const citedClaims = claims.filter((claim) => /【\d+】/.test(claim));
  const citationCoverage =
    claims.length === 0 ? 0 : citedClaims.length / claims.length;
  const claimsSupported = citedClaims.every((claim) => {
    const claimTokens = new Set(tokenize(claim.replace(/【\d+】/g, "")));
    const numbers = [...claim.matchAll(/【(\d+)】/g)].map((match) =>
      Number(match[1]),
    );
    const evidenceTokens = new Set(
      numbers.flatMap((number) =>
        number >= 1 && number <= citations.length
          ? tokenize(citations[number - 1].text)
          : [],
      ),
    );
    return [...claimTokens].some((token) => evidenceTokens.has(token));
  });
  const checks: VerificationCheck[] = [
    { label: "已找到相关证据", passed: true },
    { label: "引用编号有效", passed: validNumbers },
    {
      label: "事实句引用覆盖完整",
      passed: claims.length > 0 && citationCoverage === 1,
    },
    { label: "引用片段可提供词项支撑", passed: claimsSupported },
  ];
  const passed = checks.every((check) => check.passed);

  return {
    verification: {
      status: passed ? "pass" : "warning",
      label: passed ? "验证通过" : "需要复核",
      checks,
    },
    citationCoverage,
  };
}

export function answerQuestion(
  index: RagIndex,
  query: string,
  limit = 3,
  mode: RetrievalMode = "lexical",
): AnswerResult {
  const started = globalThis.performance?.now?.() ?? Date.now();
  const retrieved = retrieve(index, query, limit, mode);
  const citations: Citation[] = retrieved.map((chunk, indexValue) => ({
    number: indexValue + 1,
    chunkId: chunk.id,
    title: chunk.title,
    text: chunk.text,
    score: chunk.score,
    lexicalScore: chunk.lexicalScore,
    vectorScore: chunk.vectorScore,
  }));
  const topScore = retrieved[0]?.score ?? 0;
  const evidenceAvailable =
    retrieved.length > 0 && topScore >= MIN_EVIDENCE_SCORE[mode];

  let answer: string;
  if (!evidenceAvailable) {
    answer =
      "当前证据库没有找到足够相关的内容。系统选择拒答，请补充材料或换一个更具体的问题。";
  } else {
    answer = pickEvidenceSentences(retrieved, query)
      .map((item) => `${item.sentence}【${item.citation}】`)
      .join("");
  }

  const { verification, citationCoverage } = verifyAnswer(
    answer,
    citations,
    evidenceAvailable,
  );
  const elapsed = (globalThis.performance?.now?.() ?? Date.now()) - started;

  return {
    answer,
    citations,
    verification,
    metrics: {
      indexedChunks: index.chunks.length,
      retrievedChunks: retrieved.length,
      topScore,
      confidence: retrieved.length
        ? confidenceFor(topScore, retrieved.length, mode)
        : "—",
      elapsedMs: elapsed,
      retrievalMode: mode,
      citationCoverage,
    },
  };
}
