import assert from "node:assert/strict";
import test from "node:test";
import {
  answerQuestion,
  buildIndex,
  chunkDocument,
  retrieve,
  tokenize,
  type SourceDocument,
} from "../lib/rag.ts";

const documents: SourceDocument[] = [
  {
    id: "rag",
    title: "RAG notes",
    text: "RAG 系统需要文档切分、向量检索和效果评测。答案必须展示引用，方便用户回查原文。",
  },
  {
    id: "backend",
    title: "Backend notes",
    text: "Python 后端项目可以使用 FastAPI 提供 HTTP API，并通过自动化测试验证接口行为。",
  },
];

test("tokenize supports English words and Chinese bigrams", () => {
  const tokens = tokenize("FastAPI 与向量检索");
  assert.ok(tokens.includes("fastapi"));
  assert.ok(tokens.includes("向量"));
  assert.ok(tokens.includes("检索"));
});

test("chunkDocument keeps traceable document metadata", () => {
  const chunks = chunkDocument(documents[0], 40);
  assert.ok(chunks.length >= 1);
  assert.equal(chunks[0].documentId, "rag");
  assert.equal(chunks[0].title, "RAG notes");
});

test("retrieve ranks the relevant document first", () => {
  const index = buildIndex(documents);
  const results = retrieve(index, "为什么 RAG 答案需要引用？", 2);
  assert.equal(results[0].documentId, "rag");
  assert.ok(results[0].score > 0);
});

test("hybrid retrieval exposes lexical and vector score components", () => {
  const index = buildIndex(documents);
  const results = retrieve(index, "RAG 引用", 2, "hybrid");

  assert.equal(results[0].documentId, "rag");
  assert.ok(results[0].lexicalScore > 0);
  assert.ok(results[0].vectorScore > 0);
  assert.ok(results[0].score > 0);
});

test("answerQuestion emits valid citations and passes verification", () => {
  const result = answerQuestion(
    buildIndex(documents),
    "RAG 系统为什么要展示引用？",
    2,
  );
  assert.match(result.answer, /【1】/);
  assert.equal(result.verification.status, "pass");
  assert.ok(result.citations.length > 0);
});

test("answerQuestion refuses when no evidence is relevant", () => {
  const result = answerQuestion(
    buildIndex(documents),
    "量子引力的可重整化证明是什么？",
    2,
  );
  assert.match(result.answer, /拒答/);
  assert.equal(result.verification.status, "pass");
  assert.doesNotMatch(result.answer, /【\d+】/);
});

test("hybrid answer reports complete citation coverage", () => {
  const result = answerQuestion(
    buildIndex(documents),
    "RAG 系统为什么要展示引用？",
    2,
    "hybrid",
  );

  assert.equal(result.metrics.retrievalMode, "hybrid");
  assert.equal(result.metrics.citationCoverage, 1);
  assert.equal(result.verification.status, "pass");
});
