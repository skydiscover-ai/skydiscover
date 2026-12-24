"""hotswap's readings and gates: timing, the NLL and greedy decode reads of each engine, the
verdict of a submit, the KV-cache contamination probe, and a task's setup, grade and adapters.
CPU only."""

import importlib.util
import json
import math
import sys
from types import SimpleNamespace

import pytest

from skydiscover.skyopt.hotswap import bench, launch, newtask, tasks, verdict

NAN, INF = float("nan"), float("inf")


def decoded(tokens, logprobs, tops):
    """A greedy decode as bench._generate reads one."""
    return {"tokens": tokens, "logprobs": logprobs, "top": tops}


SEED = [decoded([5, 6], [-0.1, -0.3], [{5: -0.1}, {6: -0.3}])]
MOVED = [decoded([5, 6], [-0.6, -0.8], [{5: -0.6}, {6: -0.8}])]  # every logprob 0.5 nats off
FLIPPED = [decoded([5, 9], [-0.1, -0.31], [{5: -0.1}, {9: -0.31, 6: -0.32}])]  # a near tie
NAN_TOP = [decoded([5, 6], [-0.1, -0.3], [{5: NAN}, {6: -0.3}])]
STATS = {"ttft_s": 0.2, "itl_p99_s": 0.010}
UNCHECKED = "the workload sets no gate.max_change: the decode is read, not checked"


def pair(candidate=110.0, gate=SEED, nll=2.0, stats=None):
    """One round of a submit: the seed read 100 and NLL 2.0, the candidate `candidate` and
    `nll` (None: no NLL read)."""
    seed = {"cases": {"d": 100.0}, "gate": SEED, "nll": 2.0}
    cand = {"cases": {"d": candidate}, "gate": gate}
    if nll is not None:
        cand["nll"] = nll
    if stats:
        seed["stats"], cand["stats"] = stats
    return {"seed": seed, "candidate": cand}


READINGS = [  # (name, the row, what its reading holds)
    (
        "median-of-rounds",
        {"rounds": [pair(110.0), pair(90.0), pair(105.0)]},
        {"ok": True, "score": pytest.approx(1.05)},
    ),
    (
        "latency",  # candidate over seed
        {"rounds": [pair(stats=({"d": STATS}, {"d": {"ttft_s": 0.1, "itl_p99_s": 0.012}}))]},
        {"latency": {"d": {"ttft_s": 0.5, "itl_p99_s": 1.2}}},
    ),
    (
        "greedy-outputs-differ",
        {"min_match": 1.0, "rounds": [pair(), pair(gate=FLIPPED)]},
        {"ok": False, "gate_match": 0.0},
    ),
    ("nll-within-limit", {"rounds": [pair(nll=2.0003)]}, {"ok": True}),
    (
        "nll-worse",
        {"rounds": [pair(nll=2.004)]},
        {
            "ok": False,
            "nll_change": pytest.approx(0.002),
            "refused": ["mean NLL moved +0.200% from the seed's (limit 0.10%)"],
        },
    ),
    (
        "nll-better",
        {"rounds": [pair(nll=1.996)]},
        {"ok": False, "nll_change": pytest.approx(0.002)},
    ),
    ("nll-unread", {"rounds": [pair(), pair(nll=None)]}, {"ok": False}),
    (
        "decode-moved",
        {"rounds": [pair(gate=MOVED)]},
        {"ok": False, "decode_change": pytest.approx(0.5)},
    ),
    (
        "decode-unchecked",
        {"max_decode_change": None, "rounds": [pair(gate=MOVED)]},
        {"ok": True, "warnings": [UNCHECKED]},
    ),
    ("nan-decode", {"rounds": [pair(), pair(gate=NAN_TOP)]}, {"ok": False}),
    ("nan-nll", {"rounds": [pair(), pair(nll=NAN)]}, {"ok": False}),
    (
        "none-ran",
        {"ran": {"watched": 1, "ran": [], "never": ["f"]}, "rounds": [pair(120.0)]},
        {"ok": False},
    ),
    (
        "none-ran-but-it-sets-values",  # which code no check watches may read
        {
            "ran": {"watched": 1, "ran": [], "never": ["helper"], "values": ["m.BLOCK_M"]},
            "rounds": [pair(120.0)],
        },
        {"ok": True},
    ),
    ("error", {"error": "boom", "rounds": []}, {"ok": False, "score": 0.0, "ratios": {}}),
]
DECODES = [  # (name, the seed's decode, the other, how far it moved)
    ("same", SEED, SEED, 0.0),
    ("near-tie-read-up-to-where-it-parts", SEED, FLIPPED, 0.01),
    ("moved-both-ways", SEED, [decoded([5, 6], [-0.12, -0.28], [{5: -0.12}, {6: -0.28}])], 0.02),
    (
        "wrong-from-golden-json",
        SEED,
        [decoded([7, 7], [-0.5, -0.5], [{"7": -0.5, "5": -2.1}, {"7": -0.5}])],
        2.0,
    ),
    ("moved", SEED, MOVED, 0.5),
    ("generated-nothing", SEED, [decoded([], [], [])], INF),
    ("stopped-early", SEED, [decoded([5], [-0.1], [{5: -0.1}])], INF),
    ("fewer-prompts", [*SEED, *SEED], SEED, INF),
    ("no-top", SEED, [decoded([5, 6], [-0.1, -0.3], [{}, {}])], INF),
    ("nan", SEED, NAN_TOP, NAN),
]


def test_a_reading_is_ok_only_within_every_gate():
    limits = {"min_match": 0.0, "max_decode_change": 0.04, "max_nll_change": 0.001}
    for name, row, want in READINGS:
        reading = verdict.reading({**limits, **row})
        assert {k: reading.get(k) for k in want} == want, name
    for name, seed, other, moved in DECODES:
        assert bench.decode_change(seed, other) == pytest.approx(moved, nan_ok=True), name


VLLM_NLL = [  # prompt logprobs, as vLLM returns them: the first token has none
    [None, {"23811": {"logprob": -5.0}}, {"4555": {"logprob": -4.0}}],
    [None, {"9": {"logprob": -3.0}}],
]
SGLANG_NLL = {  # [logprob, token id, text] per prompt token, as SGLang 0.5.21 returns them
    750: {"input_token_logprobs": [[None, 750, None], [-5.0, 23811, None], [-4.0, 4555, None]]},
    751: {"input_token_logprobs": [[None, 751, None], [-3.0, 9, None]]},
}
VLLM_GREEDY = {
    "tokens": ["token_id:7", "token_id:8"],
    "token_logprobs": [-0.1, -0.5],
    "top_logprobs": [{"token_id:7": -0.1, "token_id:3": -2.5}, {"token_id:8": -0.5}],
}
SGLANG_GREEDY = {
    "output_token_logprobs": [[-0.1, 7, None], [-0.5, 8, None]],
    "output_top_logprobs": [[[-0.1, 7, None], [-2.5, 3, None]], [[-0.5, 8, None]]],
    "cached_tokens": 512,
}


@pytest.mark.parametrize("sglang", [False, True], ids=["vllm", "sglang"])
def test_the_nll_and_a_greedy_decode_read_each_engine_s_reply(monkeypatch, sglang):
    sent = []

    def post(url, body):
        sent.append(body)
        if sglang:
            nll = "logprob_start_len" in body
            return {"meta_info": SGLANG_NLL[body["input_ids"][0]] if nll else SGLANG_GREEDY}
        if body.get("prompt_logprobs") == 0:
            return {
                "choices": [{"index": i, "prompt_logprobs": lp} for i, lp in enumerate(VLLM_NLL)]
            }
        return {"choices": [{"logprobs": VLLM_GREEDY}]}

    monkeypatch.setattr(bench, "post", post)
    monkeypatch.setattr(bench, "_reset", lambda w: None)
    w = SimpleNamespace(sglang=sglang, url="u", model="m", nll=[[750, 23811, 4555], [751, 9]])
    w.probe_tokens = 2
    assert bench._nll(w) == 4.0  # (5 + 4 + 3) / 3: every token after its prompt's first
    greedy = bench._generate(w, [1, 2, 3])
    assert {k: greedy[k] for k in ("tokens", "logprobs", "top")} == {
        "tokens": [7, 8],
        "logprobs": [-0.1, -0.5],
        "top": [{7: -0.1, 3: -2.5}, {8: -0.5}],
    }
    # a prompt logprob would skip vLLM's cache and cap SGLang's hit at its start
    assert not {"prompt_logprobs", "logprob_start_len"} & set(sent[-1])
    if sglang:
        assert greedy["cached"] == 512
        with pytest.raises(ValueError, match="other tokens"):
            bench._nll(SimpleNamespace(**{**vars(w), "nll": [[750, 1, 2]]}))


SEED_PROBE = {"prefix": 0.01, "batch": 0.015, "reuse": 0.0, "prefix_cached": 1.0}
LEAKS = [  # (name, a candidate's probe, why the KV check fails it)
    ("within-the-margin", {"batch": 0.06}, None),
    (
        "leaks-in-a-batch",
        {"batch": 1.2},
        "KV-cache contamination: the probes' logprobs moved batched with other requests by "
        "1.200 nats a token (the seed 0.015); limit +0.05 nats",
    ),
    (
        "leaks-two-ways",
        {"prefix": 0.3, "reuse": 0.2},
        "after a prefix-cache hit by 0.300 nats a token (the seed 0.010); on KV blocks",
    ),
    ("nan", {"prefix": NAN}, "after a prefix-cache hit by nan"),
    (
        "no-prefix-hit-to-test",
        {"prefix_cached": 0.0},
        "the prefix-hit probes read 0% of the shared prefix from the cache, the seed's 100%",
    ),
]


def test_the_contamination_probe_reads_each_condition_and_fails_one_that_moved_beyond_the_seed(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(bench, "get", lambda url: {"data": [{"id": "m", "owned_by": "vllm"}]})
    monkeypatch.setattr(bench, "post", lambda url, body: {"tokens": list(range(100_000))})
    spec = {
        "corpus": "c.txt",
        "prefill": [{"tokens": 64, "requests": 2}],
        "gate": {"requests": 1, "prompt_tokens": 8, "max_tokens": 4},
        "contamination": {"probes": 2, "prefix_tokens": 32, "probe_tokens": 16, "max_tokens": 8},
    }
    (tmp_path / "c.txt").write_text("x")
    (tmp_path / "w.json").write_text(json.dumps(spec))
    w = bench.Workload(tmp_path / "w.json", "http://x")
    assert [p[:32] for p in w.probes] == [w.prefix] * 2 and w.probes[0] != w.probes[1]
    assert len(w.distractors) == 4 and {len(d) for d in w.distractors} == {48}
    assert [len(f) for f in w.fillers] == [bench.FILLER_TOKENS] * math.ceil((48 + 8) / bench.BLOCK)
    assert w._cursor == bench.prompt_tokens(spec)  # a corpus this long never wraps around

    resets, completes = [], []
    shift = {"cold": 0.0, "prefix": 0.1, "batch": 0.5, "reuse": 0.0}

    def condition():
        n = len(resets) - len(w.probes)  # each cold probe runs alone, after an empty cache
        return "cold" if n <= 0 else "prefix" if n == 1 else "batch" if n == 2 else "reuse"

    def generate(w, prompt):
        logprobs = [-1.0 - shift[condition()], -1.0]
        return decoded([prompt[-1], 0], logprobs, [{prompt[-1]: logprobs[0]}, {0: -1.0}])

    hits = iter([100.0, 100.0 + 2 * 32])  # vLLM's counter, before and after the prefix hits
    monkeypatch.setattr(bench, "_reset", resets.append)
    monkeypatch.setattr(bench, "_complete", lambda w, prompts, n: completes.append((prompts, n)))
    monkeypatch.setattr(bench, "_generate", generate)
    monkeypatch.setattr(bench, "_prefix_hits", lambda w: next(hits))
    out = bench.contamination(w)
    assert {c: out[c] for c in bench.CONDITIONS} == pytest.approx(
        {"prefix": 0.05, "batch": 0.25, "reuse": 0.0}  # the shift on one of each probe's 2 tokens
    )
    assert out["prefix_cached"] == 1.0
    assert sum(n == 2 * w.probe_tokens for _, n in completes) == len(w.distractors)

    for name, probe, why in LEAKS:
        got = verdict.contaminated({**SEED_PROBE, **probe}, SEED_PROBE, margin=0.05)
        assert got is None if why is None else why in got, name


GOLDEN = {"cases": {"decode_c1": 100.0}, "nll": 2.0, "gate": SEED, "contamination": SEED_PROBE}
COLD = {**GOLDEN, "cases": {"decode_c1": 110.0}, "ready_s": 50.0, "measure_s": 20.0}
PROBE = {"probes": 1, "prefix_tokens": 8, "probe_tokens": 8, "max_tokens": 8}
WORKLOAD = {
    "corpus": "corpus.txt",
    "prefill": [{"tokens": 100, "requests": 4}],
    "gate": {"requests": 2, "prompt_tokens": 50, "max_tokens": 4, "max_change": 0.04},
    "nll": {"max_change": 0.001},
    "contamination": {**PROBE, "max_change": 0.05},
}
NO_BASELINE = {k: v for k, v in GOLDEN.items() if k != "contamination"}
GRADED = [  # (name, the cold reading or what it raises, the task files it changes, why it fails)
    ("ok", COLD, {}, None),
    ("nll-moved", {**COLD, "nll": 2.01}, {}, "mean NLL moved +0.500%"),
    ("nan-nll", {**COLD, "nll": NAN}, {}, "mean NLL moved"),
    ("decode-moved", {**COLD, "gate": MOVED}, {}, "its greedy decode moved 0.500 nats"),
    (
        "kv-leak",  # batched with other requests, the probes read 1 nat a token off
        {**COLD, "contamination": {**SEED_PROBE, "batch": 1.0}},
        {},
        "KV-cache contamination",
    ),
    (
        "no-kv-limit",
        COLD,
        {"workload.json": {**WORKLOAD, "contamination": PROBE}},
        "workload.json sets no contamination.max_change",
    ),
    ("no-golden-json", COLD, {"golden.json": None}, "no golden.json: run the task's setup first"),
    (
        "golden-json-without-logprobs",
        COLD,
        {"golden.json": {**GOLDEN, "gate": [[5, 6]]}},
        "golden.json holds no greedy decode logprobs",
    ),
    (
        "no-kv-baseline",
        COLD,
        {"golden.json": NO_BASELINE},
        "golden.json holds no contamination baseline",
    ),
    ("does-not-start", SystemExit("vLLM exited (1) while starting"), {}, "SystemExit: vLLM"),
]


def test_a_grade_scores_each_case_over_the_seed_s_and_fails_what_moved_beyond_the_task_s_limits(
    tmp_path, monkeypatch
):
    task, pristine = tmp_path / "task", tmp_path / "pristine"
    task.mkdir()
    (task / "serve.json").write_text(json.dumps({"model": "M", "server_args": []}))

    def cold(reading, tree):
        """launch.cold_reading on `tree`, with the probe: it returns `reading`, or raises it."""

        def cold_reading(state, opts, workload, probe=False):
            assert probe and opts["tree"] == str(tree)
            if isinstance(reading, BaseException):
                raise reading
            return reading

        monkeypatch.setattr(launch, "cold_reading", cold_reading)

    for name, reading, files, why in GRADED:
        for file, spec in {"workload.json": WORKLOAD, "golden.json": GOLDEN, **files}.items():
            (task / file).unlink(missing_ok=True)
            if spec is not None:  # None: no such file
                (task / file).write_text(json.dumps(spec))
        cold(reading, tmp_path / "ws")
        graded = tasks.evaluate(tmp_path / "ws", task, "vllm")
        assert graded["detail"]["ok"] is (why is None), name
        if why is None:
            assert graded["score"] == pytest.approx(1.1), name
        else:
            assert why in graded["detail"]["reason"], (name, graded["detail"]["reason"])

    core = pristine / "vllm" / "v1" / "core" / "a.py"
    for path in (core, *(pristine / "vllm" / f"{c}.py" for c in "bcdef")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {path.name}\n" + "pass\n" * 200)  # about 1000 characters
    (task / "workload.json").write_text(json.dumps(WORKLOAD))
    cold(COLD, pristine)
    tasks.setup(task, pristine, "vllm", "v1/core/**/*.py")
    assert json.loads((task / "golden.json").read_text()) == json.loads(json.dumps(COLD))
    assert (task / "pristine").is_symlink() and (task / "pristine").resolve() == pristine
    corpus = (task / "corpus.txt").read_text()  # the core first, then enough for every prompt
    assert corpus.startswith(core.read_text())
    assert len(corpus) >= tasks.CHARS_PER_TOKEN * bench.prompt_tokens(WORKLOAD)

    calls = []
    monkeypatch.setattr(tasks, "evaluate", lambda *args: calls.append(("evaluate", *args)))
    monkeypatch.setattr(tasks, "seed", lambda *args: calls.append(("seed", *args)))
    monkeypatch.setattr(sys, "path", list(sys.path))  # an adapter puts the repo first
    for engine in ("vllm", "sglang"):  # each task's adapter is the shared grade's
        here = newtask.TASKS / newtask.TEMPLATES[engine]
        spec = importlib.util.spec_from_file_location(f"_{engine}_adapter", here / "adapter.py")
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        adapter.seed("ws")
        adapter.evaluate("ws")
        assert calls[-2:] == [("seed", "ws", here, engine), ("evaluate", "ws", here, engine)]


class Response:
    """A streamed decode: (time, tokens so far) per chunk, with a 1 s stall before the last."""

    def __init__(self, clock):
        self.clock = clock

    def __enter__(self):
        for t, count in [(0.5, 1), (0.6, 2), (0.7, 3), (1.7, 5)]:
            self.clock[0] = t
            yield b"data: " + json.dumps({"usage": {"completion_tokens": count}}).encode()
        yield b"data: [DONE]"

    def __exit__(self, *exc):
        return False


def test_a_reading_takes_each_prompt_s_fastest_prefill_and_each_stream_s_decode_pace(
    monkeypatch,
):
    clock, calls = [0.0], []
    # the untimed first request, then three reads of each of two prompts: one read is delayed
    durations = iter([5.0, 0.10, 0.50, 0.10, 0.20, 0.20, 0.21])

    def complete(w, prompts, max_tokens):
        calls.append("complete")
        clock[0] += next(durations)

    monkeypatch.setattr(bench, "_complete", complete)
    monkeypatch.setattr(bench, "_reset", lambda w: calls.append("reset"))
    monkeypatch.setattr(bench.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(bench, "PREFILL_MIN_READS", 6)  # 3 reads of each of 2 prompts
    rate, stats = bench._prefill(None, [[0] * 100] * 2)
    assert rate == pytest.approx(750.0)  # the median of 1000 and 500 tokens/s
    assert calls[1:] == ["reset", "complete"] * 6  # every timed read starts from an empty cache
    assert stats == {"requests": 6, "ttft_s": pytest.approx(0.15)}

    clock[0] = 0.0
    monkeypatch.setattr(bench.urllib.request, "urlopen", lambda req, timeout: Response(clock))
    monkeypatch.setattr(bench, "_complete", lambda w, prompts, max_tokens: None)
    value, stats = bench._decode(SimpleNamespace(model="m", url="http://x"), [[1, 2, 3]], 5)
    assert value == pytest.approx(1 / 0.3)  # 4 tokens in 1.2 s after the first
    assert stats == {"requests": 1, "ttft_s": 0.5, "itl_p99_s": pytest.approx(0.5)}

    monkeypatch.setattr(bench, "_prefill", lambda w, prompts: (750.0, {"requests": 6}))
    monkeypatch.setattr(bench, "_decode", lambda w, prompts, n: (3.0, {"requests": 1}))
    monkeypatch.setattr(bench, "_gate", lambda w: SEED)
    monkeypatch.setattr(bench, "_nll", lambda w: 2.0)
    w = SimpleNamespace(prefill=[("prefill_100", [[0] * 100])], decode=[("decode_c1", [[1]], 5)])
    w.nll = [[1, 2]]
    assert bench.measure(w) == {
        "cases": {"prefill_100": 750.0, "decode_c1": 3.0},
        "stats": {"prefill_100": {"requests": 6}, "decode_c1": {"requests": 1}},
        "gate": SEED,
        "nll": 2.0,
    }
