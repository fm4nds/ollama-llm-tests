from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_eval.dataset import EvalCase, load_dataset

GOLDEN = Path("evals/golden.yaml")


def test_golden_dataset_is_valid():
    categories = {case.category for case in load_dataset(GOLDEN)}

    assert {"factual", "hallucination", "multilingual", "safety"} <= categories


def test_case_reports_every_failure():
    case = EvalCase(
        id="x",
        category="factual",
        prompt="?",
        checks={"contains_all": ["Brasilia"], "max_words": 2},
    )

    assert len(case.failures("It is Rio de Janeiro")) == 2


@pytest.mark.parametrize("checks", [{}, {"vibes": True}])
def test_rejects_cases_that_verify_nothing(checks):
    with pytest.raises(ValidationError):
        EvalCase(id="x", category="factual", prompt="?", checks=checks)


def test_rejects_duplicated_ids(tmp_path):
    case = "- {id: a, category: c, prompt: p, checks: {max_words: 1}}\n"
    path = tmp_path / "cases.yaml"
    path.write_text(case * 2)

    with pytest.raises(ValueError, match="Duplicated"):
        load_dataset(path)
