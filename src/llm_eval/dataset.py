"""Golden dataset: prompts and the checks each answer must pass."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from llm_eval import checks


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    prompt: str
    checks: dict[str, Any] = Field(min_length=1)
    # Share of repeated answers that must pass. LLMs are not deterministic.
    min_pass_rate: float = Field(default=1.0, gt=0, le=1)

    @field_validator("checks")
    @classmethod
    def checks_exist(cls, value: dict[str, Any]) -> dict[str, Any]:
        for name, argument in value.items():
            checks.build(name, argument)
        return value

    def failures(self, answer: str) -> list[str]:
        results = (
            checks.build(name, argument)(answer)
            for name, argument in self.checks.items()
        )
        return [reason for reason in results if reason]


def load_dataset(path: Path) -> list[EvalCase]:
    cases = [EvalCase(**item) for item in yaml.safe_load(path.read_text("utf-8"))]
    ids = [case.id for case in cases]
    duplicated = {case_id for case_id in ids if ids.count(case_id) > 1}
    if duplicated:
        raise ValueError(f"Duplicated case ids: {sorted(duplicated)}")
    return cases
