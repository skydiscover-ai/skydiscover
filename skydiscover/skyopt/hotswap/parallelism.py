"""A traffic shape's parallelism scheme: shortlisted by TKCC's cost model, chosen by measurement."""

from __future__ import annotations

import numpy as np

from . import costmodel as cm
from .bench import case_name
from .costmodel import Model, Scheme

LOOSE_TPS = 60  # the decode SLA, tokens/s per user, up to which the model's top 3 held the best


def top_k(sla: tuple[float, float]) -> int:
    """How many shortlisted schemes to measure: 3 up to LOOSE_TPS, else 5 (VALIDATION.md)."""
    return 3 if sla[1] <= LOOSE_TPS else 5


def traffic(workload: dict) -> tuple[int, int]:
    """(ISL, OSL): the mean prompt over every request the cases send, the mean decode output."""
    prompts = [(c["tokens"], c["requests"]) for c in workload.get("prefill", [])]
    prompts += [(c["prompt_tokens"], c["concurrency"]) for c in workload.get("decode", [])]
    outputs = [(c["max_tokens"], c["concurrency"]) for c in workload.get("decode", [])]
    return _mean(prompts), _mean(outputs)


def _mean(weighted: list[tuple[int, int]]) -> int:
    count = sum(w for _, w in weighted)
    return round(sum(v * w for v, w in weighted) / count) if count else 0


def shortlist(
    m: Model,
    workload: dict,
    sla: tuple[float, float],
    top: int,
    max_gpus: int,
    spec: dict,
    pi: np.ndarray,
    attention_dp: bool = True,
) -> list[tuple[Scheme, float]]:
    """The `top` schemes that meet both SLAs in both phases, by modeled TPM, the most first."""
    shape = traffic(workload)
    prefill = {r.scheme: r for r in cm.rank(m, spec, "prefill", shape, sla, pi, max_gpus)}
    rows = []
    for d in cm.rank(m, spec, "decode", shape, sla, pi, max_gpus):
        p = prefill.get(d.scheme)
        if p and d.scheme.cp_kv == 1 and (attention_dp or d.scheme.dp == 1):
            rows.append((d.scheme, cm.tpm(shape, p, d)))
    return sorted(rows, key=lambda row: -row[1])[:top]


def server_args(s: Scheme, engine: str, given: list[str] | tuple = ()) -> list[str]:
    """The flags that serve scheme s on vLLM or SGLang, beside the `given` ones."""
    # vLLM: -tp, -dp, and --enable-expert-parallel for EP over all tp x dp GPUs, else MoE-TP.
    # SGLang: --tp-size is every GPU, --attn-dp-size the attention groups, --ep-size EP.
    if s.cp_act > 1 or s.cp_kv > 1:
        raise ValueError(f"{s}: no engine flags for context parallelism")
    ep = s.moe == "ep" and s.n > 1
    if engine == "sglang":
        args = ["--tp-size", str(s.n)] if s.n > 1 else []
        args += ["--attn-dp-size", str(s.dp)] if s.dp > 1 else []
        if s.dp > 1 and "--mem-fraction-static" not in given:
            # with attention DP its default static share can leave no memory to capture graphs in
            args += ["--mem-fraction-static", "0.8"]
        return args + (["--ep-size", str(s.n)] if ep else [])
    args = ["--tensor-parallel-size", str(s.tp)] if s.tp > 1 else []
    args += ["--data-parallel-size", str(s.dp)] if s.dp > 1 else []
    return args + (["--enable-expert-parallel"] if ep else [])


def score(workload: dict, reading: dict, gpus: int, sla: tuple[float, float]) -> dict:
    """A reading's tokens per minute per chip and the cases that miss the SLA."""
    tokens = chip_s = 0.0
    misses = []
    for c in workload.get("prefill", []):
        name = case_name("prefill", c)
        tokens += c["tokens"] * c["requests"]
        chip_s += gpus * c["tokens"] * c["requests"] / reading["cases"][name]
        if reading["stats"][name]["ttft_s"] > sla[0]:
            misses.append(name)
    for c in workload.get("decode", []):
        name = case_name("decode", c)
        per_user = reading["cases"][name]
        tokens += c["concurrency"] * c["max_tokens"]
        chip_s += gpus * c["max_tokens"] / per_user
        if per_user < sla[1]:
            misses.append(name)
    return {"tpm": 60 * tokens / chip_s, "misses": misses}


def choose(candidates: list[dict]) -> dict:
    """Of the measured candidates, the one with the fewest misses, then the most TPM."""
    measured = [c for c in candidates if "tpm" in c]
    if not measured:
        raise RuntimeError("no parallelism candidate could be measured")
    return min(measured, key=lambda c: (len(c["misses"]), -c["tpm"]))
