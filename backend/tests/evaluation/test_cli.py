from argparse import Namespace
from pathlib import Path

from backend.app.evaluation.cli import (
    DEFAULT_LLM_REPORT,
    DEFAULT_RETRIEVAL_REPORT,
    resolve_output_path,
)


def test_retrieval_only_uses_retrieval_report_path():
    args = Namespace(output=None, with_llm=False)

    result = resolve_output_path(args)

    assert result == DEFAULT_RETRIEVAL_REPORT
    assert result.name == "haystek_retrieval_report.json"


def test_llm_evaluation_uses_llm_report_path():
    args = Namespace(output=None, with_llm=True)

    result = resolve_output_path(args)

    assert result == DEFAULT_LLM_REPORT
    assert result.name == "haystek_llm_report.json"


def test_explicit_output_path_takes_precedence():
    custom_path = Path("custom/report.json")
    args = Namespace(output=custom_path, with_llm=True)

    assert resolve_output_path(args) == custom_path


def test_explicit_output_path_works_for_retrieval_only():
    custom_path = Path("custom/retrieval.json")
    args = Namespace(output=custom_path, with_llm=False)

    assert resolve_output_path(args) == custom_path
