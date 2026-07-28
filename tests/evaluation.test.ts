import assert from "node:assert/strict";
import test from "node:test";
import { evaluateRetrieval } from "../lib/evaluation.ts";
import { buildIndex, type SourceDocument } from "../lib/rag.ts";

const documents: SourceDocument[] = [
  {
    id: "retrieval",
    title: "Retrieval",
    text: "向量检索和关键词检索可以组成混合检索，评测时应记录 Recall@K。",
  },
  {
    id: "delivery",
    title: "Delivery",
    text: "Docker 与持续集成用于构建和交付可重复运行的软件。",
  },
];

test("evaluateRetrieval calculates Recall@K and MRR", () => {
  const report = evaluateRetrieval(
    buildIndex(documents),
    [
      {
        id: "q1",
        question: "混合检索应该记录什么评测指标？",
        expectedDocumentIds: ["retrieval"],
      },
      {
        id: "q2",
        question: "什么工具用于可重复的软件交付？",
        expectedDocumentIds: ["delivery"],
      },
    ],
    2,
  );

  assert.equal(report.cases, 2);
  assert.equal(report.recallAtK, 1);
  assert.equal(report.meanReciprocalRank, 1);
});
