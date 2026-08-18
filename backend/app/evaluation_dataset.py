from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .evaluation import EvaluationCase
from .retrieval import StoredChunk, chunk_text


ALLOWED_CATEGORIES = {
    "direct",
    "paraphrase",
    "cross",
    "adversarial",
    "unanswerable",
}
POLICY_KINDS = {"development", "external-holdout"}
AUTHORSHIP_KINDS = {"project", "independent"}
LABEL_MODES = {"inline", "separate"}


class DatasetValidationError(ValueError):
    """Raised when an evaluation dataset violates its declared policy."""


def _read_json_object(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DatasetValidationError(f"Cannot read {label}: {path}") from exc

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(f"{label.capitalize()} must be UTF-8 JSON.") from exc

    if not isinstance(payload, dict):
        raise DatasetValidationError(f"{label.capitalize()} must be a JSON object.")
    return payload, raw


def _required_text(payload: dict[str, Any], key: str, context: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetValidationError(f"{context} requires a non-empty '{key}'.")
    return value.strip()


def _dataset_policy(dataset: dict[str, Any]) -> dict[str, str]:
    declared = dataset.get("evaluationPolicy")
    if declared is None:
        provenance = dataset.get("provenance")
        source = (
            provenance.get("source", "Project-authored development dataset")
            if isinstance(provenance, dict)
            else "Project-authored development dataset"
        )
        return {
            "kind": "development",
            "authorship": "project",
            "labelMode": "inline",
            "source": str(source),
            "license": "project-authored",
        }

    if not isinstance(declared, dict):
        raise DatasetValidationError("evaluationPolicy must be a JSON object.")

    policy = {
        key: _required_text(declared, key, "evaluationPolicy")
        for key in ("kind", "authorship", "labelMode", "source", "license")
    }
    if policy["kind"] not in POLICY_KINDS:
        raise DatasetValidationError("evaluationPolicy.kind is not supported.")
    if policy["authorship"] not in AUTHORSHIP_KINDS:
        raise DatasetValidationError("evaluationPolicy.authorship is not supported.")
    if policy["labelMode"] not in LABEL_MODES:
        raise DatasetValidationError("evaluationPolicy.labelMode is not supported.")

    if policy["kind"] == "development" and policy["labelMode"] != "inline":
        raise DatasetValidationError("Development datasets must use inline labels.")
    if policy["kind"] == "external-holdout":
        if policy["authorship"] != "independent":
            raise DatasetValidationError(
                "External holdout datasets must declare independent authorship."
            )
        if policy["labelMode"] != "separate":
            raise DatasetValidationError(
                "External holdout datasets must keep labels in a separate file."
            )
    return policy


def _unique_ids(items: list[dict[str, Any]], label: str) -> list[str]:
    identifiers = [_required_text(item, "id", label) for item in items]
    if len(set(identifiers)) != len(identifiers):
        raise DatasetValidationError(f"{label.capitalize()} IDs must be unique.")
    return identifiers


def _label_payload(
    dataset: dict[str, Any],
    policy: dict[str, str],
    case_payloads: list[dict[str, Any]],
    labels_path: Path | None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    if policy["labelMode"] == "inline":
        if labels_path is not None:
            raise DatasetValidationError(
                "Inline-label datasets do not accept a separate labels file."
            )
        return {
            _required_text(case, "id", "case"): case for case in case_payloads
        }, None

    leaked = [
        _required_text(case, "id", "case")
        for case in case_payloads
        if "expectedDocumentIds" in case or "shouldAnswer" in case
    ]
    if leaked:
        raise DatasetValidationError(
            "External holdout questions contain inline labels: " + ", ".join(leaked)
        )
    if labels_path is None:
        raise DatasetValidationError(
            "External holdout evaluation requires --labels with a separate label file."
        )

    labels, raw_labels = _read_json_object(labels_path, "labels file")
    if labels.get("datasetVersion") != dataset.get("version"):
        raise DatasetValidationError(
            "Labels datasetVersion must match the evaluation dataset version."
        )
    label_cases = labels.get("cases")
    if not isinstance(label_cases, list) or not label_cases:
        raise DatasetValidationError("Labels file must contain a non-empty cases list.")
    if not all(isinstance(case, dict) for case in label_cases):
        raise DatasetValidationError("Every labels case must be a JSON object.")

    label_ids = _unique_ids(label_cases, "labels case")
    public_ids = {_required_text(case, "id", "case") for case in case_payloads}
    if set(label_ids) != public_ids:
        missing = sorted(public_ids.difference(label_ids))
        extra = sorted(set(label_ids).difference(public_ids))
        raise DatasetValidationError(
            f"Labels must match public case IDs exactly; missing={missing}, extra={extra}."
        )
    return (
        {case_id: case for case_id, case in zip(label_ids, label_cases, strict=True)},
        hashlib.sha256(raw_labels).hexdigest(),
    )


def load_dataset(
    path: Path,
    labels_path: Path | None = None,
) -> tuple[dict[str, Any], list[StoredChunk], list[EvaluationCase]]:
    dataset, raw_dataset = _read_json_object(path, "dataset")
    version = _required_text(dataset, "version", "dataset")
    title = _required_text(dataset, "title", "dataset")
    policy = _dataset_policy(dataset)

    documents = dataset.get("documents")
    case_payloads = dataset.get("cases")
    if not isinstance(documents, list) or not documents:
        raise DatasetValidationError("Dataset must contain a non-empty documents list.")
    if not isinstance(case_payloads, list) or not case_payloads:
        raise DatasetValidationError("Dataset must contain a non-empty cases list.")
    if not all(isinstance(document, dict) for document in documents):
        raise DatasetValidationError("Every document must be a JSON object.")
    if not all(isinstance(case, dict) for case in case_payloads):
        raise DatasetValidationError("Every case must be a JSON object.")

    document_ids = _unique_ids(documents, "document")
    case_ids = _unique_ids(case_payloads, "case")
    labels, labels_sha256 = _label_payload(
        dataset,
        policy,
        case_payloads,
        labels_path,
    )

    for document in documents:
        _required_text(document, "title", "document")
        _required_text(document, "text", "document")

    known_documents = set(document_ids)
    cases: list[EvaluationCase] = []
    for case_id, public_case in zip(case_ids, case_payloads, strict=True):
        category = _required_text(public_case, "category", f"case {case_id}")
        question = _required_text(public_case, "question", f"case {case_id}")
        if category not in ALLOWED_CATEGORIES:
            raise DatasetValidationError(
                f"Case {case_id} uses unsupported category '{category}'."
            )

        label = labels[case_id]
        expected = label.get("expectedDocumentIds")
        should_answer = label.get("shouldAnswer")
        if not isinstance(expected, list) or not all(
            isinstance(document_id, str) and document_id for document_id in expected
        ):
            raise DatasetValidationError(
                f"Case {case_id} expectedDocumentIds must be a string list."
            )
        if not isinstance(should_answer, bool):
            raise DatasetValidationError(f"Case {case_id} shouldAnswer must be boolean.")
        if not set(expected).issubset(known_documents):
            raise DatasetValidationError(
                f"Case {case_id} references an unknown document."
            )
        if len(set(expected)) != len(expected):
            raise DatasetValidationError(
                f"Case {case_id} repeats an expected document ID."
            )
        if bool(expected) != should_answer:
            raise DatasetValidationError(
                f"Case {case_id} has an invalid answerability label."
            )
        if (category == "unanswerable") == should_answer:
            raise DatasetValidationError(
                f"Case {case_id} category conflicts with shouldAnswer."
            )
        cases.append(
            EvaluationCase(
                id=case_id,
                question=question,
                expected_document_ids=tuple(expected),
                category=category,
                should_answer=should_answer,
            )
        )

    chunks = [
        StoredChunk(
            id=f"{document['id']}:{index}",
            document_id=document["id"],
            title=document["title"],
            text=text,
        )
        for document in documents
        for index, text in enumerate(chunk_text(document["text"]))
    ]
    categories = {case.category for case in cases}
    metadata: dict[str, Any] = {
        "version": version,
        "title": title,
        "documents": len(documents),
        "chunks": len(chunks),
        "cases": len(cases),
        "sha256": hashlib.sha256(raw_dataset).hexdigest(),
        "labelsSha256": labels_sha256,
        "categories": {
            category: sum(1 for case in cases if case.category == category)
            for category in sorted(categories)
        },
        "provenance": dataset.get("provenance", {}),
        "evaluationPolicy": policy,
    }
    return metadata, chunks, cases
