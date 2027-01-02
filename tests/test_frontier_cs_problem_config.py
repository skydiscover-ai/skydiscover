"""The Frontier-CS prompt must carry the problem's statement and limits, not the placeholders."""

import importlib.util
import shutil
from pathlib import Path

from skydiscover.optimize.config import load_config

_DIR = Path(__file__).resolve().parents[1] / "benchmarks/frontier-cs-eval"
_SPEC = importlib.util.spec_from_file_location(
    "_frontier_cs_problem_config", _DIR / "problem_config.py"
)
problem_config = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(problem_config)


def test_problem_config_fills_the_prompt(tmp_path, monkeypatch):
    problem = tmp_path / "problems" / "7"
    problem.mkdir(parents=True)
    (problem / "statement.txt").write_text("# Pack the Boxes\nMinimize the area.\n")
    (problem / "config.yaml").write_text("time: 2s\nmemory: 256m\n")
    shutil.copy(_DIR / "config.yaml", tmp_path / "config.yaml")
    monkeypatch.setattr(problem_config, "HERE", tmp_path)
    monkeypatch.setattr(problem_config, "PROBLEMS", tmp_path / "problems")

    prompt = load_config(problem_config.problem_config("7")).context_builder.system_message

    assert "# Pack the Boxes\nMinimize the area." in prompt
    assert "Time limit: 2s. Memory limit: 256m." in prompt
    assert "{problem_" not in prompt
