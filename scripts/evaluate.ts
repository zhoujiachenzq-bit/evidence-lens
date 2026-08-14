import { readFileSync } from "node:fs";
import { buildIndex, type SourceDocument } from "../lib/rag.ts";
import {
  evaluateRetrieval,
  type EvaluationCase,
} from "../lib/evaluation.ts";

type Dataset = {
  documents: SourceDocument[];
  cases: EvaluationCase[];
};

const datasetUrl = new URL(
  "../examples/evaluation-dataset.json",
  import.meta.url,
);
const dataset = JSON.parse(
  readFileSync(datasetUrl, "utf8"),
) as Dataset;
console.log(`EvidenceLens retrieval evaluation`);
const index = buildIndex(dataset.documents);
for (const retrievalMode of ["lexical", "vector", "hybrid"] as const) {
  const report = evaluateRetrieval(
    index,
    dataset.cases,
    3,
    retrievalMode,
  );
  console.log(`\n[${retrievalMode}]`);
  console.log(`Cases: ${report.cases}`);
  console.log(`Recall@3: ${report.recallAtK.toFixed(3)}`);
  console.log(`MRR: ${report.meanReciprocalRank.toFixed(3)}`);
  for (const detail of report.details) {
    console.log(
      `- ${detail.id}: recall=${detail.recall.toFixed(2)}, rr=${detail.reciprocalRank.toFixed(2)}, retrieved=${detail.retrievedDocumentIds.join(",")}`,
    );
  }
}
