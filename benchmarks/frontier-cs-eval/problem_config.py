"""Write config.yaml with one problem's statement and limits in the prompt, and print its path.

Usage: uv run python problem_config.py [PROBLEM_ID]   (default: $FRONTIER_CS_PROBLEM, else 0)
"""

import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PROBLEMS = HERE / "Frontier-CS" / "algorithmic" / "problems"


def problem_config(problem_id: str) -> Path:
    problem = PROBLEMS / str(problem_id)
    limits = yaml.safe_load((problem / "config.yaml").read_text()) or {}
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    prompt = config["prompt"]["system_message"]
    prompt = prompt.replace("{problem_statement}", (problem / "statement.txt").read_text().strip())
    prompt = prompt.replace(
        "{problem_constraints}",
        f"Time limit: {limits.get('time')}. Memory limit: {limits.get('memory')}.",
    )
    config["prompt"]["system_message"] = prompt
    out = HERE / "outputs" / "frontier_cs" / "configs" / f"problem_{problem_id}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    return out


if __name__ == "__main__":
    problem_id = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FRONTIER_CS_PROBLEM", "0")
    print(problem_config(problem_id))
