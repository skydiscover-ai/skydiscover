"""hotswap's parallelism cost model (costmodel.py), TKCC's equations on cases worked out by hand,
parallelism.py's shortlist and engine flags, and the scheme continual.py measures and chooses."""

import json
import math
import sys

import numpy as np
import pytest

from skydiscover.skyopt.hotswap import continual
from skydiscover.skyopt.hotswap import costmodel as cm
from skydiscover.skyopt.hotswap import parallelism
from skydiscover.skyopt.hotswap.costmodel import Model, Scheme

QWEN3_30B = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "decoder_sparse_step": 1,
    "head_dim": 128,
    "hidden_size": 2048,
    "mlp_only_layers": [],
    "moe_intermediate_size": 768,
    "num_attention_heads": 32,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 48,
    "num_key_value_heads": 4,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "use_sliding_window": False,
    "vocab_size": 151936,
}
QWEN = Model("Qwen/Qwen3-30B-A3B", 48, 2048, 32, 4, 128, 128, 128, 8, 768, 151936)
# 2 layers; hidden 4; 2 query heads and 1 KV head of width 2; 2 experts of width 1, top-1
TOY = Model("toy", 2, 4, 2, 1, 2, 2, 2, 1, 1, 8)
FLAT = {"flops": 1e3, "hbm_bw": 1e3, "hbm_bytes": 1e9, "domain": 8, "topology": "full_mesh"}
FLAT["link_bw"] = 1e30  # collectives take no time
UNIFORM2 = cm.zipf(2, 1, 0.0)
MESH = {"domain": 8, "topology": "full_mesh", "link_bw": 7e9, "alpha_hop": 1e-6}  # 7 GB/s links
SWITCH = {"topology": "switch", "link_bw": 1e9, "alpha_hop": 0.0}
TORUS = {"topology": "torus", "torus": [4, 4, 4], "link_bw": 6e9, "alpha_hop": 1e-6}
MEASURED = {
    "curves": {"all_reduce": {"2": [[1e3, 1e-5], [1e5, 1e-4]]}},
    "fit": {"all_gather": {"alpha": 2e-5, "bw": 1e9}},
}
A2A = {"domain": 8, "fit": {"all_to_all": {"alpha": 0.0, "bw": 1e9}}, "nic_bw": 1e8}
TIMED = {**FLAT, "fit": {op: {"alpha": 1.0, "bw": 1e30} for op in ("all_reduce", "all_gather")}}
SHAPE = {
    "prefill": [{"tokens": 2048, "requests": 8}],
    "decode": [
        {"concurrency": 1, "prompt_tokens": 512, "max_tokens": 128},
        {"concurrency": 32, "prompt_tokens": 512, "max_tokens": 128},
    ],
}
SMALL = {
    "prefill": [{"tokens": 1000, "requests": 2}],
    "decode": [{"concurrency": 4, "prompt_tokens": 100, "max_tokens": 50}],
}
SMALL_READ = {
    "cases": {"prefill_1000": 10000.0, "decode_c4": 50.0},
    "stats": {"prefill_1000": {"ttft_s": 0.1}},
}
F_PAIR, EXPERT_BYTES = 6 * 2048 * 768, 3 * 2048 * 768 * 2  # one (token, expert) pair; one expert
ONE = Scheme(1, 1, 1, "ep")
ROWS = [cm.Row(Scheme(n, n, 1, "ep"), 8, 0.1, s) for n, s in ((4, 1.00), (2, 1.04), (1, 1.10))]


def model(**kw):
    """A one-layer model of width 1 with `kw`'s attention."""
    return Model("m", 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, **kw)


def drawn_max(trials, shares, seed):
    """E[max_j A_j], A_j ~ Binomial(trials, f_j), by drawing."""
    draws = np.random.default_rng(seed).binomial(trials, shares, size=(200_000, len(shares)))
    return draws.max(axis=1).mean()


WORKED = [  # (name, a value the model computes, the value by hand)
    # D.1, eqs 7 to 13: query-key pairs and KV bytes
    ("causal-1+2+3+4", lambda: cm.pairs(4, 0, math.inf), 10),
    ("decode-sees-cache-and-itself", lambda: cm.pairs(1, 100, math.inf), 101),
    ("capped-at-m-keys", lambda: cm.pairs(4, 2, 5), 17),
    ("every-token-at-m", lambda: cm.pairs(4, 10, 8), 32),
    ("eq9-cache-over-r", lambda: cm.layer_pairs(model(ratio=4), 4, 0), 2.5),
    ("sliding-no-cache", lambda: cm.layer_pairs(model(window=5), 4, 2), 17),
    (
        "window-and-sparse-cache",
        lambda: cm.layer_pairs(model(window=5, ratio=4, select=2), 4, 10),
        4 * 5 + 4 * 8 / 4,  # the window, and the top-s entries of r tokens over r
    ),
    ("kv-bf16-k-v", lambda: cm.kv_stored(QWEN, 1000, 4), 1000 * 2 * 4 * 256),
    ("kv-one-tp-head", lambda: cm.kv_stored(QWEN, 1000, 1), 1000 * 2 * 256),
    ("kv-window", lambda: cm.kv_stored(model(window=100), 1000, 1), 2 * 100 * 2),
    ("kv-stores-n/r", lambda: cm.kv_stored(model(ratio=4, select=64), 1000, 1), 2 * 250 * 2),
    ("kv-reads-s", lambda: cm.kv_read(model(ratio=4, select=64), 1000, 1), 2 * 64 * 2),
    # D.2: routed experts
    ("zipf-0-uniform", lambda: cm.zipf(128, 8, 0.0)[5], pytest.approx(8 / 128)),
    (
        "zipf-capped-at-1-and-falling",
        lambda: (cm.zipf(128, 8, 2.0)[0], bool(np.all(np.diff(cm.zipf(128, 8, 2.0)) <= 0))),
        (1.0, True),
    ),
    ("zipf-sums-to-k", lambda: cm.zipf(128, 8, 2.0).sum(), pytest.approx(8)),
    ("max-of-two-coins", lambda: cm.max_experts(np.array([[0.5], [0.5]])), pytest.approx(0.75)),
    ("one-rank-its-mean", lambda: cm.max_experts(np.array([[0.5, 0.5]])), pytest.approx(1.0)),
    ("max-pairs-coins", lambda: cm.max_pairs(1, np.array([0.5, 0.5])), pytest.approx(0.75)),
    ("one-rank-all-pairs", lambda: cm.max_pairs(1000, np.array([1.0])), pytest.approx(1000)),
    (
        "max-pairs-as-drawn",
        lambda: cm.max_pairs(10000, np.full(4, 0.25)) - drawn_max(10000, [0.25] * 4, 0),
        pytest.approx(0, abs=0.3),
    ),
    (
        "max-pairs-uneven-as-drawn",
        lambda: cm.max_pairs(4000, np.array([0.1, 0.2, 0.3, 0.4]))
        - drawn_max(4000, [0.1, 0.2, 0.3, 0.4], 1),
        pytest.approx(0, abs=0.3),
    ),
    (
        "moe-tp-no-imbalance",
        lambda: cm.moe_load(QWEN, Scheme(4, 4, 1, "tp"), 64, cm.zipf(128, 8, 0.0)),
        pytest.approx((F_PAIR * 64 * 8 / 4, EXPERT_BYTES * 128 * (1 - (1 - 1 / 16) ** 64) / 4)),
    ),
    (
        "moe-ep-one-rank-all-pairs",
        lambda: cm.moe_load(QWEN, Scheme(1, 1, 1, "ep"), 64, cm.zipf(128, 8, 0.0))[0],
        pytest.approx(F_PAIR * 64 * 8),
    ),
    (
        "moe-ep-waits-for-its-busiest",
        lambda: 1 / 4
        < cm.moe_load(QWEN, Scheme(4, 1, 4, "ep"), 64, cm.zipf(128, 8, 0.0))[0] / (F_PAIR * 64 * 8)
        < 1 / 3,
        True,  # above the mean rank's share: the busiest rank's
    ),
    # D.3, eqs 14 to 16: collectives
    (
        "mesh-all-links",
        lambda: cm.comm_time(MESH, "all_reduce", 1e6, 8),
        pytest.approx(1e-6 + 1e6 * 1.75 / 7e9),
    ),
    (
        "mesh-one-link",
        lambda: cm.comm_time(MESH, "all_gather", 1e6, 2),
        pytest.approx(1e-6 + 0.5e6 / 1e9),
    ),
    ("one-chip", lambda: cm.comm_time(MESH, "all_reduce", 1e6, 1), 0.0),
    ("switch-rs", lambda: cm.comm_time(SWITCH, "reduce_scatter", 1e6, 4), pytest.approx(1e-3)),
    ("switch-rs-ag", lambda: cm.comm_time(SWITCH, "all_reduce", 1e6, 4), pytest.approx(1.75e-3)),
    (
        "torus-2x2x2",
        lambda: cm.comm_time(TORUS, "all_gather", 6e6, 8),
        pytest.approx(3e-6 + 6e6 * 7 / 8 / 6e9),
    ),
    (
        "curve-log-log",
        lambda: cm.comm_time(MEASURED, "all_reduce", 1e4, 2),
        pytest.approx(math.sqrt(1e-9)),
    ),
    ("curve-flat-below", lambda: cm.comm_time(MEASURED, "all_reduce", 10, 2), 1e-5),
    (
        "curve-linear-past",
        lambda: cm.comm_time(MEASURED, "all_reduce", 1e6, 2),
        pytest.approx(1e-3),
    ),
    (
        "eq14-fit",
        lambda: cm.comm_time(MEASURED, "all_gather", 1e6, 2),
        pytest.approx(2e-5 + 0.5e-3),
    ),
    (
        "a2a-nic-and-links-at-once",
        lambda: cm.a2a_time(A2A, "decode", 1e6, 16, 8),
        pytest.approx(max(0.5e6 * 7 / 8 / 1e9, 0.5e6 / 1e8)),
    ),
    (
        "a2a-over-pcie",
        lambda: cm.a2a_time({**A2A, "pcie": True}, "decode", 1e6, 16, 8),
        pytest.approx(0.5e6 * 7 / 8 / 1e9 + 0.5e6 / 1e8),
    ),
    (
        "a2a-prefill",
        lambda: cm.a2a_time(A2A, "prefill", 1e6, 16, 8),
        pytest.approx(
            max(1e6 * 7 / 8 / 1e9, 1e6 / 8 * (1 - 0.5**8) / 1e8)
        ),  # reach the other domain
    ),
    # eqs 1 to 6: a pass, chip-seconds, tokens per minute
    (
        "decode-larger-of-compute-and-memory",
        # FLOPs: projections and router 2 * 56, attention 2 * 5 pairs * 2 heads * 4, an expert
        # 24; bytes: weights 2 * 56, KV 2 * 4 tokens * 4, the expected expert 24
        lambda: cm.pass_time(TOY, FLAT, Scheme(1, 1, 1, "ep"), "decode", 1, 3, 2, UNIFORM2),
        pytest.approx(2 * max(0.216, 0.168)),
    ),
    (
        "prefill-compute-bound",
        lambda: cm.pass_time(TOY, FLAT, Scheme(1, 1, 1, "ep"), "prefill", 1, 3, 2, UNIFORM2),
        pytest.approx(2 * 0.504),  # 2 * 3 * 56 + 2 * 6 * 2 * 4 + 3 * 24: compute alone
    ),
    (
        "tp-collectives",
        lambda: cm.pass_time(TOY, TIMED, Scheme(2, 2, 1, "tp"), "decode", 1, 3, 2, UNIFORM2)
        - cm.pass_time(TOY, FLAT, Scheme(2, 2, 1, "tp"), "decode", 1, 3, 2, UNIFORM2),
        pytest.approx(2 * 2),  # attention TP's and expert TP's all-reduce, per layer
    ),
    (
        "dp-gathers-for-expert-tp",
        lambda: cm.pass_time(TOY, TIMED, Scheme(2, 1, 2, "tp"), "decode", 2, 3, 2, UNIFORM2)
        - cm.pass_time(TOY, FLAT, Scheme(2, 1, 2, "tp"), "decode", 2, 3, 2, UNIFORM2),
        pytest.approx(2 * 2),  # expert TP's gather of the DP tokens, and its all-reduce
    ),
    (
        "qwen3-30b-weights",
        lambda: cm.weight_bytes(QWEN, Scheme(1, 1, 1, "ep")),
        pytest.approx(2 * 30.53e9, rel=1e-3),
    ),
    (
        "kv-capacity",
        lambda: cm.c_memory(QWEN, cm.MI355X, Scheme(1, 1, 1, "ep"), 2000),
        int((288e9 - cm.weight_bytes(QWEN, Scheme(1, 1, 1, "ep"))) // (48 * 2 * 4 * 256 * 2000)),
    ),
    (
        "kv-cp-doubles-capacity",
        lambda: cm.c_memory(QWEN, cm.MI355X, Scheme(8, 8, 1, "ep", cp_kv=2), 2000)
        / cm.c_memory(QWEN, cm.MI355X, Scheme(8, 8, 1, "ep"), 2000),
        pytest.approx(2, rel=1e-3),  # KV CP halves each copied head's cache
    ),
    (
        "weights-do-not-fit",
        lambda: cm.c_memory(QWEN, {**cm.MI355X, "hbm_bytes": 1e9}, Scheme(1, 1, 1, "ep"), 2000),
        0,
    ),
    (
        "fewer-chips-within-eps",
        lambda: [cm.choose(ROWS, eps).scheme.n for eps in (0.05, 0.0)],
        [2, 4],
    ),
    (
        "eq6-tpm",
        lambda: cm.tpm((1000, 200), cm.Row(ONE, 1, 0.1, 0.1), cm.Row(ONE, 1, 0.1, 0.5)),
        pytest.approx(60 * 1200 / 0.6),
    ),
    # parallelism.py: a shape's ISL and OSL, the shortlist's length, a reading's score
    ("isl-osl", lambda: parallelism.traffic(SHAPE), (round((8 * 2048 + 33 * 512) / 41), 128)),
    ("prefill-only", lambda: parallelism.traffic({"prefill": SHAPE["prefill"]}), (2048, 0)),
    ("top-k", lambda: [parallelism.top_k((1.5, t)) for t in (40, 60, 61, 150)], [3, 3, 5, 5]),
    (
        "score",
        # 2000 prompt tokens at 10000/s on 2 chips: 0.4 chip-s; 4 x 50 tokens in 1 s on 2: 2
        lambda: parallelism.score(SMALL, SMALL_READ, 2, (1.5, 40.0)),
        {"tpm": pytest.approx(60 * 2200 / 2.4), "misses": []},
    ),
    (
        "score-misses",
        lambda: parallelism.score(SMALL, SMALL_READ, 2, (0.05, 60.0))["misses"],
        ["prefill_1000", "decode_c4"],
    ),
]


FLAGS = [  # (scheme, engine, the flags given, the flags it adds)
    (Scheme(1, 1, 1, "ep"), "vllm", [], []),
    (Scheme(1, 1, 1, "ep"), "sglang", [], []),
    (Scheme(2, 2, 1, "tp"), "vllm", [], ["--tensor-parallel-size", "2"]),
    (Scheme(2, 2, 1, "tp"), "sglang", [], ["--tp-size", "2"]),
    (
        Scheme(2, 2, 1, "ep"),
        "vllm",
        [],
        ["--tensor-parallel-size", "2", "--enable-expert-parallel"],
    ),
    (Scheme(2, 2, 1, "ep"), "sglang", [], ["--tp-size", "2", "--ep-size", "2"]),
    (Scheme(4, 1, 4, "tp"), "vllm", [], ["--data-parallel-size", "4"]),
    (
        Scheme(4, 1, 4, "tp"),
        "sglang",
        [],  # attention DP's default memory share can leave none to capture graphs in
        ["--tp-size", "4", "--attn-dp-size", "4", "--mem-fraction-static", "0.8"],
    ),
    (
        Scheme(4, 1, 4, "tp"),
        "sglang",
        ["--mem-fraction-static", "0.7"],
        ["--tp-size", "4", "--attn-dp-size", "4"],
    ),
    (
        Scheme(4, 2, 2, "ep"),
        "vllm",
        [],
        ["--tensor-parallel-size", "2", "--data-parallel-size", "2", "--enable-expert-parallel"],
    ),
    (
        Scheme(4, 2, 2, "ep"),
        "sglang",
        [],
        [
            "--tp-size",
            "4",
            "--attn-dp-size",
            "2",
            "--mem-fraction-static",
            "0.8",
            "--ep-size",
            "4",
        ],
    ),
    (Scheme(8, 8, 1, "ep", cp_kv=2), "vllm", [], ValueError),  # no engine flags for CP
]


def test_the_cost_model_and_each_engine_s_flags_on_cases_worked_out_by_hand():
    for name, value, want in WORKED:
        assert value() == want, name
    for scheme, engine, given, want in FLAGS:
        if want is ValueError:
            with pytest.raises(ValueError, match="no engine flags"):
                parallelism.server_args(scheme, engine, given)
        else:
            assert parallelism.server_args(scheme, engine, given) == want, (str(scheme), engine)


def test_the_shortlist_is_the_admissible_schemes_that_meet_both_slas_ranked_by_tpm(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "models--Qwen--Qwen3-30B-A3B" / "snapshots" / "abc" / "config.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(QWEN3_30B))
    assert Model.from_hf(path.parent) == QWEN
    decode = {str(s) for s in cm.schemes(QWEN, cm.MI355X, 4, "decode")}
    assert decode == {
        "TP1",
        *("DP2/EP2", "TP2/EP2", "DP2/MoE-TP2", "TP2/MoE-TP2"),
        "DP3/MoE-TP3",  # 3 divides 768 but neither 128 experts nor 32 heads
        *("DP4/EP4", "TP2xDP2/EP4", "TP4/EP4", "DP4/MoE-TP4", "TP2xDP2/MoE-TP4", "TP4/MoE-TP4"),
    }
    prefill = {str(s) for s in cm.schemes(QWEN, cm.MI355X, 4, "prefill")}
    assert {"CPact2/EP2", "TP2xCPact2/MoE-TP4", "CPact2xDP2/EP4"} <= prefill
    eight = {str(s) for s in cm.schemes(QWEN, cm.MI355X, 8, "decode")}
    assert {"TP8/EP8", "TP8xCPkv2/EP8"} <= eight  # 2 TP ranks per KV head share its cache

    pi = cm.zipf(QWEN.experts, QWEN.topk, 0.0)
    top = parallelism.shortlist(QWEN, SHAPE, (1.5, 40.0), 3, 4, cm.MI355X, pi)
    assert [str(s) for s, _ in top] == ["TP1", "DP4/MoE-TP4", "DP3/MoE-TP3"]
    assert [t for _, t in top] == sorted((t for _, t in top), reverse=True)
    assert not parallelism.shortlist(QWEN, SHAPE, (1e-6, 40.0), 3, 4, cm.MI355X, pi)
    # TOY admits TP2xCPkv2/EP2, which no engine has flags for, and DP2/EP2, which no swap covers
    for dp, names in ((True, ["TP1", "DP2/EP2", "TP2/EP2"]), (False, ["TP1", "TP2/EP2"])):
        top = parallelism.shortlist(TOY, SHAPE, (1.5, 40.0), 9, 2, cm.MI355X, UNIFORM2, dp)
        assert [str(s) for s, _ in top] == names

    measured = tmp_path / "micro.json"
    measured.write_text(json.dumps({"source": "own micro", "flops": 1.2e15}))
    argv = ["costmodel", str(path), "--spec", "MI355X", "--spec", str(measured)]
    monkeypatch.setattr(sys, "argv", argv + ["--max-chips", "4", "--top", "3"])
    cm.main()
    out = capsys.readouterr().out
    assert "spec: AMD Instinct MI355X data sheet + own micro" in out
    assert "\nprefill: " in out and "\ndecode: " in out and "\nchosen: prefill " in out

    # a scheme's concurrency is the smaller of what memory holds and what the SLA allows
    monkeypatch.setattr(cm, "pass_time", lambda m, spec, s, phase, c, *rest: 0.01 + 0.001 * c)
    s, args = Scheme(2, 2, 1, "tp"), ("decode", (1000, 200), (1.5, 40.0), None)
    monkeypatch.setattr(cm, "c_memory", lambda *a: 100)
    assert cm.concurrency(TOY, FLAT, s, *args) == (15, pytest.approx(0.025))  # 1 / 40 s a step
    monkeypatch.setattr(cm, "c_memory", lambda *a: 10)
    assert cm.concurrency(TOY, FLAT, s, *args)[0] == 10
    assert cm.concurrency(TOY, FLAT, s, "prefill", (1000, 200), (0.005, 40.0), None) is None
    monkeypatch.setattr(cm, "schemes", lambda *a: [s])
    (row,) = cm.rank(TOY, FLAT, "decode", (1000, 200), (1.5, 40.0), None, 2)
    assert row.chip_s == pytest.approx(2 * 0.02 * 200 / 10)  # eq 4: N T_pass OSL / C


def reading(prefill, c1, c32):
    """A bench reading of SHAPE: prompt tokens/s, then tokens/s per user at 1 and 32 users."""
    return {
        "cases": {"prefill_2048": prefill, "decode_c1": c1, "decode_c32": c32},
        "stats": {"prefill_2048": {"ttft_s": 2048 / prefill}},
        "nll": 1.0,
        "ready_s": 50.0,
    }


GPUS = ["GPU-m0", "GPU-m1", "GPU-m2", "GPU-m3"]
TP2, TP4 = ("--tensor-parallel-size", "2"), ("--tensor-parallel-size", "4")
NINE = {"ROCR_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7,8"}  # the fleet's grade GPUs
BUDGETS = [  # (a change of continual.py's config, the most GPUs a candidate may take)
    ({}, 4),
    ({"yard_fast": {"state": "/fast", "pin": "GPU-4,GPU-5", "layers": 16}}, 2),  # each pin
    ({"fleet": {"writers": 2, "env": NINE}}, 3),  # over 2 writers and the control
    ({"fleet": {"writers": 2, "control": False, "env": NINE}}, 4),
    ({"fleet": {"writers": 2, "env": {"ROCR_VISIBLE_DEVICES": "0"}}}, 1),  # fewer than the agents
]


def test_a_shape_s_parallelism_is_the_measured_scheme_with_the_most_tokens_a_gpu_in_the_sla(
    tmp_path, monkeypatch
):
    hf, template, traffic = tmp_path / "config.json", tmp_path / "vllm-pr", tmp_path / "t.json"
    hf.write_text(json.dumps(QWEN3_30B))
    template.mkdir()
    (template / "workload.json").write_text(json.dumps({"corpus": "corpus.txt", "gate": {}}))
    (template / "corpus.txt").write_text("x")  # the template's setup wrote it
    traffic.write_text(json.dumps(SHAPE))
    par = {"hf_config": str(hf), "sla": {"ttft": 1.5, "tps": 40}, "max_gpus": 4}
    par["gpus"] = ",".join(GPUS)
    config = {"state": str(tmp_path / "state"), "engine": "vllm", "model": "M"}
    config.update(hardware="MI355X", template=str(template), traffic=str(traffic))
    config.update(yard={"state": "/yard", "pin": "GPU-0,GPU-1,GPU-2,GPU-3"}, parallelism=par)
    config["fleet"] = {"writers": 2, "hours": 1}
    path = tmp_path / "continual.json"
    readings = {
        (): reading(30000.0, 200.0, 30.0),  # 32 users under 40 tokens/s each
        TP4: SystemExit("vLLM exited (1) while starting"),
        TP2: reading(20000.0, 100.0, 45.0),  # slower a chip, but within the SLA
    }
    measured = []

    def measure(server_args, gpus, workload, tree, state):
        measured.append((tuple(server_args), tuple(gpus)))
        if isinstance(readings[tuple(server_args)], BaseException):
            raise readings[tuple(server_args)]
        return readings[tuple(server_args)]

    for change, budget in BUDGETS:
        path.write_text(json.dumps({**config, **change}))
        assert continual.Compiler(path).gpu_budget() == budget, change
    path.write_text(json.dumps(config))
    c = continual.Compiler(path)
    monkeypatch.setattr(c, "measure", measure)
    key = continual.shape_key(SHAPE, config)
    c.select(key, str(tmp_path / "seed"))
    # parallelism.top_k: 3 schemes; none with attention DP, which no engine's swaps cover
    assert measured == [((), tuple(GPUS[:1])), (TP4, tuple(GPUS)), (TP2, tuple(GPUS[:2]))]
    chosen = json.loads((tmp_path / "state" / "parallelism" / f"{key}.json").read_text())
    rows = {row["scheme"]: row for row in chosen["candidates"]}
    assert rows["TP1"]["misses"] == ["decode_c32"]
    assert rows["TP1"]["tpm"] > rows["TP2/MoE-TP2"]["tpm"]
    assert rows["TP4/MoE-TP4"]["error"].startswith("SystemExit: vLLM exited")
    assert chosen["choice"]["scheme"] == "TP2/MoE-TP2" and chosen["isl_osl"] == [812, 128]
    assert c.server_args(key) == list(TP2)
