from pathlib import Path

from scripts.evaluate import load_dataset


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
