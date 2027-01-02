import json
from pathlib import Path

from pydantic import ValidationError

from backend.app.evaluation.schemas import EvaluationDataset


def load_dataset(path: str | Path) -> EvaluationDataset:
    """Load and validate a JSON evaluation dataset."""

    if not isinstance(path, (str, Path)):
        raise TypeError("Dataset path must be a string or Path.")

    dataset_path = Path(path)

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_path}"
        )

    try:
        with dataset_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

    except json.JSONDecodeError as exc:
        raise ValueError(
            "Evaluation dataset contains invalid JSON."
        ) from exc

    try:
        return EvaluationDataset.model_validate(data)

    except ValidationError as exc:
        raise ValueError(
            "Evaluation dataset does not match the expected schema."
        ) from exc
