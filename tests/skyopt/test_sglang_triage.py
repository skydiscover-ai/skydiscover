"""sglang-triage: triage_to_profile reads the analyzer's kernel table exactly and fails loudly."""

import importlib.util
import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "sglang_triage_report.txt"


@pytest.fixture
def ttp(kit):
    path = kit / "references" / "profiling" / "tools" / "sglang-triage" / "triage_to_profile.py"
    spec = importlib.util.spec_from_file_location("_skyopt_triage_to_profile", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_region_shares(ttp, tmp_path, capsys):
    stages = ttp.parse_kernel_table(FIXTURE.read_text())
    assert set(stages) == {"prefill", "decode"}  # "##### extend/prefill" lands under prefill
    prefill = ttp.to_profile(stages, {"comm": ["rccl|nccl"], "attn": ["fmha"]}, "prefill")
    # mapped rows leave their category, the rest keep it, and the report's hidden rows are "other"
    expected = {
        "gemm": 0.37,
        "attn": 0.30,
        "comm": 0.20,
        "elementwise": 0.08,
        "other (<1% rows)": 0.05,
    }
    assert prefill == pytest.approx(expected, abs=1e-3)
    # 100 ms of prefill and 20 ms of decode: gemm is (37 + 9) / 120, not the mean of 37% and 45%
    assert ttp.to_profile(stages, {}, "all")["gemm"] == pytest.approx(46 / 120, abs=1e-3)
    out = tmp_path / "profile.json"
    ttp.main([str(FIXTURE), "--stage", "decode", "-o", str(out)])
    decode = ttp.to_profile(stages, {}, "decode")
    assert json.loads(out.read_text()) == json.loads(capsys.readouterr().out) == decode


@pytest.mark.parametrize(
    "old, new, error",
    [
        ("\nKernel Table\n", "\n", "no Kernel Table"),
        ("| GPU time | Share |", "| Share | GPU time |", "header changed"),
        ("| 37.00 ms | 37.0% |", "| n/a | 37.0% |", "unparseable"),
        ("##### decode", "##### extend", "no rows for stage"),  # a prefill-only report
    ],
)
def test_unrecognised_reports_fail_loudly(ttp, tmp_path, old, new, error):
    report = tmp_path / "report.txt"
    report.write_text(FIXTURE.read_text().replace(old, new))
    with pytest.raises(SystemExit, match=error):
        ttp.main([str(report), "--stage", "decode"])
