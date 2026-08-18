import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.evaluation_dataset import DatasetValidationError, load_dataset
from scripts.evaluate import DEFAULT_OUTPUT


def _write_json(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _external_dataset() -> dict[str, object]:
    return {
        "version": "0.5.0-external.1",
        "title": "Independent holdout fixture",
        "evaluationPolicy": {
            "kind": "external-holdout",
            "authorship": "independent",
            "labelMode": "separate",
            "source": "Independent reviewer fixture",
            "license": "CC-BY-4.0",
        },
        "documents": [
            {
                "id": "doc-rag",
                "title": "RAG",
                "text": "检索增强生成需要记录证据来源，并在证据不足时拒答。",
            }
        ],
        "cases": [
            {
                "id": "external-01",
                "category": "direct",
                "question": "RAG 为什么要记录来源？",
            },
            {
                "id": "external-02",
                "category": "unanswerable",
                "question": "长沙今天的气温是多少？",
            },
        ],
    }


def _external_labels() -> dict[str, object]:
    return {
        "datasetVersion": "0.5.0-external.1",
        "cases": [
            {
                "id": "external-01",
                "expectedDocumentIds": ["doc-rag"],
                "shouldAnswer": True,
            },
            {
                "id": "external-02",
                "expectedDocumentIds": [],
                "shouldAnswer": False,
            },
        ],
    }


def test_v04_dataset_contract() -> None:
    dataset_path = Path(__file__).resolve().parents[2] / "examples" / "evaluation-v0.4.json"
    metadata, chunks, cases = load_dataset(dataset_path)

    assert metadata["documents"] == 11
    assert metadata["cases"] == 44
    assert len(chunks) >= 22
    assert sum(case.should_answer for case in cases) == 37
    assert sum(not case.should_answer for case in cases) == 7
    assert metadata["categories"] == {
        "adversarial": 7,
        "cross": 8,
        "direct": 11,
        "paraphrase": 11,
        "unanswerable": 7,
    }
    assert metadata["evaluationPolicy"] == {
        "kind": "development",
        "authorship": "project",
        "labelMode": "inline",
        "source": "根据阿里云 ACA 大模型工程师课程的 11 个课时主题，由 EvidenceLens 项目重新组织和原创撰写",
        "license": "project-authored",
    }
    assert metadata["labelsSha256"] is None


def test_v05_default_report_does_not_overwrite_published_snapshot() -> None:
    assert DEFAULT_OUTPUT.parent.name == "work"
    assert "v0.5" in DEFAULT_OUTPUT.name


def test_external_holdout_loads_labels_from_separate_file(tmp_path: Path) -> None:
    dataset_path = _write_json(tmp_path / "external.json", _external_dataset())
    labels_path = _write_json(tmp_path / "external.labels.json", _external_labels())

    metadata, chunks, cases = load_dataset(dataset_path, labels_path)

    assert metadata["evaluationPolicy"]["kind"] == "external-holdout"
    assert metadata["labelsSha256"]
    assert len(chunks) == 1
    assert cases[0].expected_document_ids == ("doc-rag",)
    assert cases[1].should_answer is False


def test_external_holdout_requires_private_labels_file(tmp_path: Path) -> None:
    dataset_path = _write_json(tmp_path / "external.json", _external_dataset())

    with pytest.raises(DatasetValidationError, match="requires --labels"):
        load_dataset(dataset_path)


def test_external_holdout_rejects_inline_label_leakage(tmp_path: Path) -> None:
    dataset = _external_dataset()
    cases = dataset["cases"]
    assert isinstance(cases, list)
    assert isinstance(cases[0], dict)
    cases[0]["expectedDocumentIds"] = ["doc-rag"]
    cases[0]["shouldAnswer"] = True
    dataset_path = _write_json(tmp_path / "external.json", dataset)
    labels_path = _write_json(tmp_path / "external.labels.json", _external_labels())

    with pytest.raises(DatasetValidationError, match="inline labels"):
        load_dataset(dataset_path, labels_path)


def test_external_holdout_requires_exact_label_ids(tmp_path: Path) -> None:
    labels = _external_labels()
    label_cases = labels["cases"]
    assert isinstance(label_cases, list)
    label_cases.pop()
    dataset_path = _write_json(tmp_path / "external.json", _external_dataset())
    labels_path = _write_json(tmp_path / "external.labels.json", labels)

    with pytest.raises(DatasetValidationError, match="match public case IDs exactly"):
        load_dataset(dataset_path, labels_path)


def test_dataset_rejects_category_answerability_conflict(tmp_path: Path) -> None:
    labels = _external_labels()
    label_cases = labels["cases"]
    assert isinstance(label_cases, list)
    assert isinstance(label_cases[1], dict)
    label_cases[1]["expectedDocumentIds"] = ["doc-rag"]
    label_cases[1]["shouldAnswer"] = True
    dataset_path = _write_json(tmp_path / "external.json", _external_dataset())
    labels_path = _write_json(tmp_path / "external.labels.json", labels)

    with pytest.raises(DatasetValidationError, match="category conflicts"):
        load_dataset(dataset_path, labels_path)


def test_external_holdout_cannot_claim_project_authorship(tmp_path: Path) -> None:
    dataset = _external_dataset()
    policy = dataset["evaluationPolicy"]
    assert isinstance(policy, dict)
    policy["authorship"] = "project"
    dataset_path = _write_json(tmp_path / "external.json", dataset)
    labels_path = _write_json(tmp_path / "external.labels.json", _external_labels())

    with pytest.raises(DatasetValidationError, match="independent authorship"):
        load_dataset(dataset_path, labels_path)


def test_evaluate_cli_accepts_external_holdout(tmp_path: Path) -> None:
    dataset_path = _write_json(tmp_path / "external.json", _external_dataset())
    labels_path = _write_json(tmp_path / "external.labels.json", _external_labels())
    output_path = tmp_path / "report.json"
    backend_root = Path(__file__).resolve().parents[1]

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.evaluate",
            "--suite",
            "baseline",
            "--dataset",
            str(dataset_path),
            "--labels",
            str(labels_path),
            "--output",
            str(output_path),
        ],
        cwd=backend_root,
        check=True,
        capture_output=True,
        text=True,
    )

    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert completed.returncode == 0
    assert report["schemaVersion"] == 2
    assert report["release"] == "0.5.0-dev.1"
    assert report["dataset"]["evaluationPolicy"]["kind"] == "external-holdout"
    assert report["dataset"]["labelsSha256"]
