"""Exercise the generated ShinkaEvolve evaluator CLI without calling an LLM."""

import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from skydiscover.optimize.config import Config
from skydiscover.optimize.extras.external import shinkaevolve_backend


async def _run_evaluator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evaluator_source: str
) -> Path:
    program = tmp_path / "candidate.py"
    program.write_text("x = 1\n")
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text(evaluator_source)
    results_dir = tmp_path / "results"

    class LocalRunner:
        """Run the exact evaluator string passed to the external runner."""

        def __init__(self, evaluate_str: str, **kwargs: Any):
            self.evaluate_str = evaluate_str
            self.db = SimpleNamespace(get_best_program=lambda: None, get_all_programs=lambda: [])

        async def run(self) -> None:
            generated = tmp_path / "generated_evaluator.py"
            generated.write_text(self.evaluate_str)
            subprocess.run(
                [
                    sys.executable,
                    str(generated),
                    "--program_path",
                    str(program),
                    "--results_dir",
                    str(results_dir),
                ],
                check=True,
            )

    core = ModuleType("shinka.core")
    monkeypatch.setattr(core, "AsyncEvolutionRunner", LocalRunner, raising=False)
    monkeypatch.setitem(sys.modules, "shinka.core", core)
    monkeypatch.setattr(shinkaevolve_backend, "_map_config", lambda *args: (None, None, None))
    monkeypatch.setattr("skydiscover.optimize.config.bridge_provider_env", lambda config: None)

    await shinkaevolve_backend.run(str(program), str(evaluator), Config(), 1, str(tmp_path))
    return results_dir


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metrics,expected",
    [
        ({"combined_score": 2.5, "accuracy": 0.7}, True),
        ({"combined_score": 0, "validity": 1.0}, True),
        ({"combined_score": -1.5}, True),
        ({"combined_score": 0.5, "judge_result": "ACCEPTED"}, True),
        ({"combined_score": 3, "error": "invalid layout"}, False),
        ({"combined_score": 3, "validity": 0}, False),
        ({"combined_score": 3, "validity": "unknown"}, False),
        ({"combined_score": 3, "validity": float("inf")}, False),
        ({"combined_score": 3, "judge_result": "WRONG_ANSWER"}, False),
        ({"combined_score": True}, False),
        ({"combined_score": "1.0"}, False),
        ({"combined_score": float("nan")}, False),
        ({"combined_score": float("inf")}, False),
        ({"combined_score": 10**1000}, False),
        ({"other_metric": 0.9}, False),
    ],
)
async def test_generated_evaluator_writes_metrics_and_correctness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metrics: dict[str, Any], expected: bool
) -> None:
    evaluator = (
        f"import json\ndef evaluate(path):\n    return json.loads({json.dumps(metrics)!r})\n"
    )
    results = await _run_evaluator(tmp_path, monkeypatch, evaluator)

    # Preserve the evaluator's metrics, even when a non-finite score is rejected.
    written_metrics = json.loads((results / "metrics.json").read_text())
    assert json.dumps(written_metrics) == json.dumps(metrics)
    verdict = json.loads((results / "correct.json").read_text())
    assert verdict["correct"] is expected
    if expected:
        assert not verdict.get("error")
    else:
        assert verdict.get("error")
        if "error" in metrics:
            assert verdict["error"] == metrics["error"]


@pytest.mark.asyncio
async def test_native_evaluator_cli_is_not_wrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluator = """
import argparse, json
from pathlib import Path

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--program_path', required=True)
    parser.add_argument('--results_dir', required=True)
    args = parser.parse_args()
    results = Path(args.results_dir)
    results.mkdir()
    (results / 'metrics.json').write_text(json.dumps({'combined_score': 0.5}))
    (results / 'correct.json').write_text(json.dumps({'correct': False, 'error': 'custom verdict'}))
"""
    results = await _run_evaluator(tmp_path, monkeypatch, evaluator)
    assert json.loads((results / "correct.json").read_text()) == {
        "correct": False,
        "error": "custom verdict",
    }


@pytest.mark.asyncio
async def test_generated_evaluator_accepts_serializable_float_subclass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A valid result can be a NumPy scalar (e.g. np.float64), as used by benchmarks.
    evaluator = """
class Score(float):
    pass

def evaluate(path):
    return {"combined_score": Score(0.5)}
"""
    results = await _run_evaluator(tmp_path, monkeypatch, evaluator)
    assert json.loads((results / "metrics.json").read_text()) == {"combined_score": 0.5}
    assert json.loads((results / "correct.json").read_text())["correct"] is True
