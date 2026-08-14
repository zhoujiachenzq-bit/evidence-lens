import {
  retrieve,
  type RagIndex,
  type RetrievalMode,
} from "./rag.ts";

export type EvaluationCase = {
  id: string;
  question: string;
  expectedDocumentIds: string[];
};

export type EvaluationReport = {
  retrievalMode: RetrievalMode;
  cases: number;
  recallAtK: number;
  meanReciprocalRank: number;
  details: Array<{
    id: string;
    retrievedDocumentIds: string[];
    recall: number;
    reciprocalRank: number;
  }>;
};

export function evaluateRetrieval(
  index: RagIndex,
  cases: EvaluationCase[],
  k = 3,
  retrievalMode: RetrievalMode = "lexical",
): EvaluationReport {
  const details = cases.map((evaluationCase) => {
    const retrievedDocumentIds = retrieve(
      index,
      evaluationCase.question,
      k,
      retrievalMode,
    ).map((chunk) => chunk.documentId);
    const uniqueRetrieved = [...new Set(retrievedDocumentIds)];
    const relevantRetrieved = evaluationCase.expectedDocumentIds.filter((id) =>
      uniqueRetrieved.includes(id),
    );
    const recall =
      evaluationCase.expectedDocumentIds.length === 0
        ? 1
        : relevantRetrieved.length / evaluationCase.expectedDocumentIds.length;
    const firstRelevantRank = retrievedDocumentIds.findIndex((id) =>
      evaluationCase.expectedDocumentIds.includes(id),
    );
    const reciprocalRank =
      firstRelevantRank === -1 ? 0 : 1 / (firstRelevantRank + 1);

    return {
      id: evaluationCase.id,
      retrievedDocumentIds,
      recall,
      reciprocalRank,
    };
  });

  const divisor = Math.max(cases.length, 1);
  return {
    retrievalMode,
    cases: cases.length,
    recallAtK:
      details.reduce((sum, detail) => sum + detail.recall, 0) / divisor,
    meanReciprocalRank:
      details.reduce((sum, detail) => sum + detail.reciprocalRank, 0) /
      divisor,
    details,
  };
}
