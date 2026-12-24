"""sglang-pr: make a model serve faster by editing SGLang and aiter source, as pull requests do."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # grades run under python -I: import hotswap from the repo

from skydiscover.skyopt.hotswap import aiter_swap, bench, tasks  # noqa: E402

WORKLOAD = HERE / "workload.json"
CONFIG = {
    "timeout": 1800,  # a cold start, which may build an aiter module, one reading, a stop
    "noise_threshold": 0.01,
    "fidelity": {"aggregator": "geomean"},
    "snapshot": {"ignore": [f"/aiter/{path}" for path in aiter_swap.SKIPPED]},
    "diffs": {"sglang.diff": "sglang", "aiter.diff": "aiter"},
}
CASES = bench.case_names(WORKLOAD)
COVERAGE_REGIONS = [{"key": k, "weight": 1 / len(CASES)} for k in CASES]


def seed(ws):
    tasks.seed(ws, HERE, "sglang")


def evaluate(ws):
    return tasks.evaluate(ws, HERE, "sglang")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "setup":
        sys.exit("usage: python3 adapter.py setup PRISTINE")
    tasks.setup(HERE, Path(sys.argv[2]), "sglang", "srt/managers/**/*.py", aiter=True)
