import json

import pytest

from backend.app.evaluation.dataset import load_dataset
from backend.app.evaluation.schemas import (
    EvaluationCase,
    EvaluationDataset,
)


def valid_dataset():
    return {
        "dataset_name": "test_dataset",
        "dataset_version": "1.0",
        "cases": [
            {
                "id": "Q1",
                "query": "What is the eligibility percentage?",
                "answerable": True,
                "relevant_chunk_ids": ["chunk-1"],
                "expected_answer": "The requirement is 70%.",
                "expected_facts": ["70%"],
                "expected_citation_ids": ["chunk-1"],
            },
            {
                "id": "Q2",
                "query": "What are the interview rounds?",
                "answerable": False,
                "relevant_chunk_ids": [],
                "expected_answer": None,
                "expected_facts": [],
                "expected_citation_ids": [],
            },
        ],
    }


def test_load_valid_dataset(tmp_path):
    path = tmp_path / "dataset.json"

    path.write_text(
        json.dumps(valid_dataset()),
        encoding="utf-8",
    )

    dataset = load_dataset(path)

    assert isinstance(dataset, EvaluationDataset)
    assert len(dataset.cases) == 2
    assert dataset.cases[0].id == "Q1"
    assert dataset.cases[1].answerable is False


def test_load_dataset_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.json")


def test_load_dataset_rejects_invalid_json(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSON"):
        load_dataset(path)


def test_dataset_rejects_duplicate_case_ids():
    data = valid_dataset()
    data["cases"][1]["id"] = "Q1"

    with pytest.raises(ValueError, match="unique"):
        EvaluationDataset.model_validate(data)


def test_answerable_case_requires_relevant_chunks():
    with pytest.raises(ValueError, match="relevant chunk IDs"):
        EvaluationCase(
            id="Q1",
            query="What is the eligibility?",
            answerable=True,
            relevant_chunk_ids=[],
            expected_answer="70%",
        )


def test_unanswerable_case_rejects_relevant_chunks():
    with pytest.raises(ValueError, match="cannot have relevant"):
        EvaluationCase(
            id="Q1",
            query="What is the interview process?",
            answerable=False,
            relevant_chunk_ids=["chunk-1"],
        )


def test_dataset_rejects_non_list_path():
    with pytest.raises(TypeError):
        load_dataset(123)
