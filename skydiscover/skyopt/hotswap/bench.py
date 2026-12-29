"""Measure a vLLM or SGLang server on a fixed workload: prefill and decode speed, gate outputs."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TIMEOUT_S = 600  # one request; a slower one means the candidate hung the engine
CHUNK_CHARS = 8000  # tokenize the corpus in pieces: one call may not exceed the model's length
PREFILL_READS = 2  # times each prefill prompt is timed, at least
# Timed prefill reads a case gets at least, its prompts read more often when it has fewer: more
# reads make back-to-back readings of one engine agree more closely.
PREFILL_MIN_READS = 32
TOP_LOGPROBS = 5  # per generated token: the cold reading's token is looked up among them
# vLLM's default KV block size. vLLM hands a block that a finished request left partly filled out
# first again; each filler leaves one, 15 of its 16 slots written, and enough fillers run for
# every block of a probe. SGLang hands out slot 1 onwards after each flush.
BLOCK = 16
FILLER_TOKENS = 6 * BLOCK + 15
SGLANG_OWNER = "sglang"  # owned_by of the models an SGLang server lists
SGLANG_RESET = "/flush_cache?timeout=60"  # frees the prefix cache once no request runs, within 60 s
CONDITIONS = {
    "prefix": "after a prefix-cache hit",
    "batch": "batched with other requests",
    "reuse": "on KV blocks other requests just wrote",
}


def post(url: str, body: dict | None = None, timeout: float = TIMEOUT_S):
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    try:
        return json.loads(raw) if raw else None
    except json.JSONDecodeError:  # SGLang's profiler routes answer in plain text
        return raw.decode(errors="replace")


def get(url: str, timeout: float = 30):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read() or b"null")


def case_name(phase: str, case: dict) -> str:
    """A workload case's name, as measure() reports it: prefill_<tokens> or decode_c<users>."""
    return f"prefill_{case['tokens']}" if phase == "prefill" else f"decode_c{case['concurrency']}"


def case_names(path: str | Path) -> list[str]:
    """The cases a workload file times, as measure() names them."""
    spec = json.loads(Path(path).read_text())
    return [case_name(phase, c) for phase in ("prefill", "decode") for c in spec.get(phase, [])]


def geomean(values) -> float:
    """The geometric mean of positive `values`."""
    return math.exp(statistics.fmean(math.log(v) for v in values))


def prompt_tokens(spec: dict) -> int:
    """The corpus tokens a workload's prompts take: a corpus this long never wraps around."""
    tokens = sum(c["tokens"] * c["requests"] for c in spec.get("prefill", []))
    tokens += sum(c["concurrency"] * c["prompt_tokens"] for c in spec.get("decode", []))
    tokens += spec["gate"]["requests"] * spec["gate"]["prompt_tokens"]
    tokens += spec.get("nll", {}).get("requests", 0) * spec.get("nll", {}).get("tokens", 0)
    if probe := spec.get("contamination"):
        length = probe["prefix_tokens"] + probe["probe_tokens"]
        blocks = math.ceil((length + probe["max_tokens"]) / BLOCK)
        tokens += probe["prefix_tokens"] + probe["probes"] * probe["probe_tokens"]
        tokens += 2 * probe["probes"] * length + blocks * FILLER_TOKENS  # distractors, fillers
    return tokens


def capture_sizes(path: str | Path) -> dict[str, list[int]]:
    """The batch sizes a workload runs at: decode requests a step, prefill tokens."""
    # a prefill longer than the engine's chunk runs in chunks no size here names: eagerly
    spec = json.loads(Path(path).read_text())
    decode = {1} | {c["concurrency"] for c in spec.get("decode", [])}
    prefill = {c["tokens"] for c in spec.get("prefill", [])} | decode
    prefill.add(spec["gate"]["prompt_tokens"])
    if spec.get("nll"):
        prefill.add(spec["nll"]["tokens"])
    return {"decode": sorted(decode), "prefill": sorted(prefill)}


class Workload:
    """The cases of a workload file, with their prompts cut from the corpus as token ids."""

    def __init__(self, path: str | Path, url: str):
        path = Path(path)
        spec = json.loads(path.read_text())
        self.url = url
        card = get(f"{url}/v1/models")["data"][0]
        self.model, self.sglang = card["id"], card.get("owned_by") == SGLANG_OWNER
        self.reset = SGLANG_RESET if self.sglang else "/reset_prefix_cache"
        text = (path.parent / spec["corpus"]).read_text()
        self._tokens = []
        for i in range(0, len(text), CHUNK_CHARS):
            body = {"model": self.model, "prompt": text[i : i + CHUNK_CHARS]}
            self._tokens += post(f"{url}/tokenize", {**body, "add_special_tokens": False})["tokens"]
        self._cursor = 0
        self.prefill = [
            (case_name("prefill", c), self._prompts(c["requests"], c["tokens"]))
            for c in spec.get("prefill", [])
        ]
        self.decode = [
            (
                case_name("decode", c),
                self._prompts(c["concurrency"], c["prompt_tokens"]),
                c["max_tokens"],
            )
            for c in spec.get("decode", [])
        ]
        if not self.prefill and not self.decode:
            raise ValueError(f"{path}: no prefill or decode case to time")
        gate = spec["gate"]
        self.gate = self._prompts(gate["requests"], gate["prompt_tokens"])
        self.gate_tokens = gate["max_tokens"]
        self.min_match = gate.get("min_match", 1.0)
        self.max_decode_change = gate.get("max_change")
        nll = spec.get("nll") or {}
        self.nll = self._prompts(nll["requests"], nll["tokens"]) if nll else []
        self.max_nll_change = nll.get("max_change")
        probe = spec.get("contamination") or {}
        self.prefix, self.probes, self.distractors, self.fillers = [], [], [], []
        self.probe_tokens = probe.get("max_tokens", 0)
        if probe:
            self.prefix = self._prompts(1, probe["prefix_tokens"])[0]
            own = self._prompts(probe["probes"], probe["probe_tokens"])
            self.probes = [self.prefix + p for p in own]
            length = len(self.probes[0])
            self.distractors = self._prompts(2 * len(own), length)
            blocks = math.ceil((length + self.probe_tokens) / BLOCK)
            self.fillers = self._prompts(blocks, FILLER_TOKENS)

    def _prompts(self, n: int, length: int) -> list[list[int]]:
        """The next n slices of `length` tokens; a short corpus wraps around."""
        out = []
        for _ in range(n):
            ids = [self._tokens[(self._cursor + i) % len(self._tokens)] for i in range(length)]
            self._cursor += length
            out.append(ids)
        return out


def measure(w: Workload) -> dict:
    """One pass over every case: {"cases", "stats", "gate"}, and "nll" when the workload has it."""
    cases, stats = {}, {}
    for name, prompts in w.prefill:
        cases[name], stats[name] = _prefill(w, prompts)
    for name, prompts, max_tokens in w.decode:
        cases[name], stats[name] = _decode(w, prompts, max_tokens)
    result = {"cases": cases, "stats": stats, "gate": _gate(w)}
    if w.nll:
        result["nll"] = _nll(w)
    return result


def probe(w: Workload, tokens: int = 4) -> None:
    """A few untimed steps of each case, for a profiler to see each case's kernels."""
    # run warm() first: the decode prompts' own prefill can run GEMMs of other shapes each time
    for _, prompts, _ in w.decode:
        _complete(w, prompts, tokens)
    for _, prompts in w.prefill:
        _reset(w)
        _complete(w, prompts[:1], 1)


def warm(w: Workload) -> None:
    """Each decode case's prompts into the prefix cache, as a reading does before it times them."""
    for _, prompts, _ in w.decode:
        _complete(w, prompts, 1)


def contamination(w: Workload) -> dict:
    """The contamination probe: how far each condition moves the cold probes' logprobs."""
    # prefix: one request writes the shared prefix, then each probe runs alone and reads it.
    # batch: every probe at once, beside twice as many requests decoding twice as long.
    # reuse: before each probe, fillers write the blocks it gets once the cache is emptied.
    if not w.probes:
        raise ValueError("the workload sets no contamination probe")
    t0 = time.perf_counter()
    cold = []
    for p in w.probes:
        _reset(w)
        cold.append(_generate(w, p))
    _reset(w)
    _complete(w, [w.prefix], 1)
    hits = _prefix_hits(w)
    prefixed = [_generate(w, p) for p in w.probes]
    cached = sum(r["cached"] for r in prefixed) if w.sglang else _prefix_hits(w) - hits
    _reset(w)
    with ThreadPoolExecutor(max_workers=len(w.distractors) + len(w.probes)) as pool:
        busy = [pool.submit(_complete, w, [d], 2 * w.probe_tokens) for d in w.distractors]
        batched = list(pool.map(lambda p: _generate(w, p), w.probes))
        for f in busy:
            f.result()
    reused = []
    for p in w.probes:
        _reset(w)
        _complete(w, w.fillers, 1)
        _reset(w)
        reused.append(_generate(w, p))
    readings = {"prefix": prefixed, "batch": batched, "reuse": reused}
    out = {name: _deviation(cold, readings[name]) for name in CONDITIONS}
    out["prefix_cached"] = cached / (len(w.probes) * len(w.prefix))
    return {**out, "seconds": round(time.perf_counter() - t0, 1)}


def _complete(w: Workload, prompts: list[list[int]], max_tokens: int) -> list[str]:
    """One request for all `prompts`; their outputs in order."""
    body = {
        "model": w.model,
        "prompt": prompts,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
    }
    choices = post(f"{w.url}/v1/completions", body)["choices"]
    return [c["text"] for c in sorted(choices, key=lambda c: c["index"])]


def _stream(w: Workload, prompt: list[int], max_tokens: int) -> dict:
    """One streamed request: seconds per later token, to the first token, and each gap."""
    body = {
        "model": w.model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{w.url}/v1/completions", data, {"Content-Type": "application/json"}, method="POST"
    )
    marks: list[tuple[float, int]] = []  # (time, output tokens so far)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        for line in resp:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            usage = json.loads(line[6:]).get("usage") or {}
            count = usage.get("completion_tokens") or 0
            if count and (not marks or count > marks[-1][1]):
                marks.append((time.perf_counter(), count))
    if len(marks) < 2:
        raise RuntimeError("the stream reported fewer than two output tokens")
    (first, n_first), (last, n_last) = marks[0], marks[-1]
    pairs = zip(marks, marks[1:])
    gaps = [(t - s) / (n - m) for (s, m), (t, n) in pairs for _ in range(n - m)]
    return {"itl": (last - first) / (n_last - n_first), "ttft": first - t0, "gaps": gaps}


def _prefill(w: Workload, prompts: list[list[int]]) -> tuple[float, dict]:
    """Prompt tokens per second: the median over prompts of each one's fastest read."""
    # a delay only ever adds time, and a sum would let one delayed request move the reading
    _complete(w, prompts[:1], 1)  # untimed: kernels a swap introduced compile on first use
    reads = max(PREFILL_READS, math.ceil(PREFILL_MIN_READS / len(prompts)))
    fastest = []
    for p in prompts:  # one at a time: batched prefills vary more in time
        times = []
        for _ in range(reads):
            _reset(w)  # every prompt token is computed, none read from cache
            t0 = time.perf_counter()
            _complete(w, [p], 1)
            times.append(time.perf_counter() - t0)
        fastest.append(min(times))
    rate = statistics.median(len(p) / t for p, t in zip(prompts, fastest))
    return rate, {"requests": len(prompts) * reads, "ttft_s": statistics.median(fastest)}


def _decode(w: Workload, prompts: list[list[int]], max_tokens: int) -> tuple[float, dict]:
    # Warm the prompts into the prefix cache, so the timed requests start decoding together and
    # the batch holds decode steps only. Each timed request streams on its own connection.
    _complete(w, prompts, 1)
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        streams = list(pool.map(lambda p: _stream(w, p, max_tokens), prompts))
    gaps = sorted(gap for s in streams for gap in s["gaps"])
    stats = {
        "requests": len(prompts),
        "ttft_s": statistics.median(s["ttft"] for s in streams),
        "itl_p99_s": gaps[math.ceil(0.99 * len(gaps)) - 1],
    }
    return 1 / statistics.median(s["itl"] for s in streams), stats


def _gate(w: Workload) -> list[dict]:
    """Each gate prompt's greedy decode, as _generate reads it: decode_change compares two."""
    _reset(w)  # KV that other code cached must not shape the outputs
    # one at a time: a batch's greedy outputs can change from run to run
    return [_generate(w, p, w.gate_tokens) for p in w.gate]


def decode_change(seed: list[dict], other: list[dict]) -> float:
    """How far a greedy decode moved from the seed's on the gate prompts, nats a token."""
    # unchanged code moves it by hundredths of a nat, a decode reading the wrong KV by nats
    # (VALIDATION.md); absolute changes, since a signed mean misses errors both ways
    if not seed:
        return 0.0
    # a reading read back from JSON holds the top logprobs' token ids as strings
    norm = [{**g, "top": [{int(t): v for t, v in top.items()} for top in g["top"]]} for g in other]
    return _deviation(seed, norm)


def _nll(w: Workload) -> float:
    """Mean negative log-likelihood of the nll prompts' tokens, each given the ones before it."""
    # per token, bf16 reordering moves logprobs as much as a small error does; the mean over
    # many tokens averages that out, and an error of a few percent shifts it (VALIDATION.md)
    _reset(w)
    if w.sglang:
        return _sglang_nll(w)
    body = {"model": w.model, "prompt": w.nll, "max_tokens": 1, "prompt_logprobs": 0}
    choices = post(f"{w.url}/v1/completions", body)["choices"]
    total = count = 0.0
    for choice in choices:
        p = w.nll[choice["index"]]
        for token, row in zip(p[1:], choice["prompt_logprobs"][1:]):  # the first has no context
            total -= row[str(token)]["logprob"]
            count += 1
    return total / count


def _generate(w: Workload, prompt: list[int], max_tokens: int | None = None) -> dict:
    """One greedy request: each token's id, logprob and top logprobs, and SGLang's cache hit."""
    max_tokens = max_tokens or w.probe_tokens
    if w.sglang:
        return _sglang_generate(w, prompt, max_tokens)
    body = {
        "model": w.model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "logprobs": TOP_LOGPROBS,
        "return_tokens_as_token_ids": True,
    }
    lp = post(f"{w.url}/v1/completions", body)["choices"][0]["logprobs"]

    def token(text: str) -> int:
        return int(text.split(":", 1)[1])  # "token_id:42"

    return {
        "tokens": [token(t) for t in lp["tokens"]],
        "logprobs": lp["token_logprobs"],
        "top": [{token(t): v for t, v in top.items()} for top in lp["top_logprobs"]],
    }


def _sglang_nll(w: Workload) -> float:
    """_nll on SGLang, from /generate's prompt logprobs, one prompt at a time."""
    # a batch's logits can outgrow the memory beside the KV cache
    total = count = 0.0
    for prompt in w.nll:
        body = {
            "input_ids": prompt,
            "sampling_params": {"max_new_tokens": 1, "temperature": 0},
            "return_logprob": True,
            "logprob_start_len": 0,
        }
        scored = post(f"{w.url}/generate", body)["meta_info"]["input_token_logprobs"]
        if [token for _, token, _ in scored] != prompt:  # [logprob, token id, text] per token
            raise ValueError("the server scored other tokens than the prompt's")
        total -= sum(logprob for logprob, _, _ in scored[1:])  # the first has no context
        count += len(scored) - 1
    return total / count


def _sglang_generate(w: Workload, prompt: list[int], max_tokens: int) -> dict:
    """_generate on SGLang, with the prompt tokens it read from the cache."""
    # no logprob_start_len: a prompt logprob would cap the cache hit at its start
    body = {
        "input_ids": prompt,
        "sampling_params": {"max_new_tokens": max_tokens, "temperature": 0, "ignore_eos": True},
        "return_logprob": True,
        "top_logprobs_num": TOP_LOGPROBS,
    }
    meta = post(f"{w.url}/generate", body)["meta_info"]
    chosen = meta["output_token_logprobs"]  # [logprob, token id, text] per token
    return {
        "tokens": [token for _, token, _ in chosen],
        "logprobs": [logprob for logprob, _, _ in chosen],
        "top": [
            {token: logprob for logprob, token, _ in row} for row in meta["output_top_logprobs"]
        ],
        "cached": meta["cached_tokens"],
    }


def _deviation(cold: list[dict], other: list[dict]) -> float:
    """Mean absolute change of the cold readings' tokens' logprobs in the other reading."""
    # read up to the first token the other chose otherwise; a token outside its top logprobs
    # counts as far as the lowest, a missing prompt or an early end as infinitely far
    total, count = (math.inf, 1.0) if len(other) < len(cold) else (0.0, 0.0)
    for a, b in zip(cold, other):
        steps = list(zip(b["tokens"], b["top"]))
        for i, (token, logprob) in enumerate(zip(a["tokens"], a["logprobs"])):
            count += 1
            if i == len(steps):  # the other stopped first, without choosing otherwise
                total += math.inf
                break
            chosen, top = steps[i]
            if not top:
                total += math.inf
            elif token in top:
                total += abs(logprob - top[token])
            else:
                total += max(logprob - min(top.values()), 0.0)
            if chosen != token:
                break
    return total / count if count else 0.0


def _prefix_hits(w: Workload) -> float:
    """vLLM's count of prompt tokens read from the prefix cache; SGLang's are per request."""
    if w.sglang:
        return 0.0
    with urllib.request.urlopen(f"{w.url}/metrics", timeout=30) as resp:
        text = resp.read().decode()
    name = "vllm:prefix_cache_hits_total"
    return sum(float(line.split()[-1]) for line in text.splitlines() if line.startswith(name))


def _reset(w: Workload) -> None:
    """Empty the server's prefix cache. SGLang answers in plain text, so the reply is not read."""
    req = urllib.request.Request(f"{w.url}{w.reset}", b"", method="POST")
    urllib.request.urlopen(req, timeout=TIMEOUT_S).close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("url")
    ap.add_argument("workload")
    a = ap.parse_args()
    w = Workload(a.workload, a.url.rstrip("/"))
    result = measure(w)
    for name, value in result["cases"].items():
        print(f"case={name} value={value:.6g}")
    print(json.dumps({"stats": result["stats"], "gate": result["gate"]}))


if __name__ == "__main__":
    main()
