"""Runs the golden dataset against a real model: pytest -m llm"""

import os
from pathlib import Path

import allure
import pytest

from llm_eval.dataset import load_dataset

CASES = load_dataset(Path("evals/golden.yaml"))
RUNS = int(os.getenv("EVAL_RUNS", "5"))

pytestmark = pytest.mark.llm


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
async def test_golden_case(case, ollama, model):
    allure.dynamic.feature(case.category)
    failures = []

    for run in range(RUNS):
        # A different seed per run shows how stable the answer is.
        answer = await ollama.generate(model, case.prompt, temperature=0.7, seed=run)
        allure.attach(answer.text, f"answer {run + 1}", allure.attachment_type.TEXT)
        if reasons := case.failures(answer.text):
            failures.append(f"run {run + 1}: {reasons} -> {answer.text[:200]!r}")

    pass_rate = 1 - len(failures) / RUNS
    assert pass_rate >= case.min_pass_rate, "\n".join(
        [f"pass rate {pass_rate:.0%} < {case.min_pass_rate:.0%}", *failures]
    )


async def test_generation_speed(ollama, model):
    minimum = float(os.getenv("MIN_TOKENS_PER_SECOND", "5"))
    prompt = "Explain what a regression test is in 100 words."
    await ollama.generate(model, "Hi")  # loads the model before measuring

    answer = await ollama.stream(model, prompt, temperature=0)

    assert answer.tokens_per_second >= minimum
