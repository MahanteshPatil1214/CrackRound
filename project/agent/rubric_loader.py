"""Load rubric YAML files and format them for prompt injection.

Rubrics live in project/rubrics/<rubric_type>.yaml. This module reads them
and formats the criteria definitions into a human-readable string for the
evaluator prompt.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from llm.client import PROJECT_ROOT

RUBRICS_DIR = PROJECT_ROOT / "rubrics"


def load_rubric(rubric_type: str, rubrics_dir: Path = RUBRICS_DIR) -> dict:
    """Load and return the raw rubric dict for a given rubric type."""
    path = rubrics_dir / f"{rubric_type}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Rubric not found: {path}")
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def format_rubric_for_prompt(rubric: dict) -> str:
    """Format rubric criteria into a readable string for the evaluator prompt.

    Returns something like:
        ### correctness
        Is the core technical claim accurate?
        1: Fundamentally wrong ...
        2: Partially correct ...
        ...
    """
    lines: list[str] = []
    for name, criterion in rubric["criteria"].items():
        lines.append(f"### {name}")
        lines.append(criterion["description"])
        for score_val in sorted(criterion["scores"].keys()):
            lines.append(f"  {score_val}: {criterion['scores'][score_val]}")
        lines.append("")
    return "\n".join(lines).strip()


def get_criteria_names(rubric: dict) -> list[str]:
    """Return the ordered list of criterion names from a rubric."""
    return list(rubric["criteria"].keys())
