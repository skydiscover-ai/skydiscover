"""TKCC's parallelism cost model: rank a model's schemes on a chip by tokens per minute per chip."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# "eq N" and "D.N" number the equations and appendix sections of "Together Compiler: Continual
# Compilation for AI Inference" (Together AI, 2026), Section 4.3 and Appendix D; "paper silent"
# marks the simplest reading where the paper does not say.

# AMD Instinct MI355X GPU data sheet (amd.com, amd-instinct-mi355x-gpu-brochure.pdf): BFLOAT16
# 2.5166 PFLOPS dense; 288 GB HBM3E at 8 TB/s; scale-up Infinity Fabric links 7 x 144 GB/s, "144
# GB/s bidirectional bandwidth between each GPU" of the eight on a baseboard: a full mesh. It
# publishes no latency.
MI355X = {
    "source": "AMD Instinct MI355X data sheet",
    "flops": 2.5166e15,
    "hbm_bw": 8e12,
    "hbm_bytes": 288e9,
    "domain": 8,
    "topology": "full_mesh",
    "link_bw": 7 * 144e9 / 2,  # all links, one way: a chip sends and receives at once
    "alpha_hop": 0.0,
}
CHIPS = {"MI355X": MI355X}  # --spec names; a JSON spec file adds another chip
PHASES = ("prefill", "decode")


@dataclass(frozen=True)
class Model:
    """A softmax-attention MoE model: attention as D.1 parameterizes it, experts as D.2 does."""

    name: str
    layers: int
    hidden: int
    heads: int  # H
    kv_heads: int  # H_kv
    dqk: int
    dv: int
    experts: int  # E, routed
    topk: int  # k
    expert_width: int
    vocab: int
    tied: bool = False
    window: int | None = None  # W
    ratio: int = 1  # r, tokens per kv cache entry
    select: int | None = None  # s, kv cache entries a sparse layer attends to
    bytes: int = 2  # weights, activations, and KV cache, in bf16

    @classmethod
    def from_hf(cls, path: str | Path) -> Model:
        path = Path(path)
        path = path / "config.json" if path.is_dir() else path
        cfg = json.loads(path.read_text())
        dense = cfg.get("mlp_only_layers") or cfg.get("decoder_sparse_step", 1) != 1
        if dense or cfg.get("shared_expert_intermediate_size"):
            raise SystemExit(f"{path}: dense FFN layers and shared experts are not modeled")
        head = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
        repo = next((p for p in path.parts if p.startswith("models--")), path.parent.name)
        return cls(
            name=repo.removeprefix("models--").replace("--", "/"),
            layers=cfg["num_hidden_layers"],
            hidden=cfg["hidden_size"],
            heads=cfg["num_attention_heads"],
            kv_heads=cfg.get("num_key_value_heads", cfg["num_attention_heads"]),
            dqk=head,
            dv=head,
            experts=cfg["num_experts"],
            topk=cfg["num_experts_per_tok"],
            expert_width=cfg["moe_intermediate_size"],
            vocab=cfg["vocab_size"],
            tied=cfg.get("tie_word_embeddings", False),
            window=cfg.get("sliding_window") if cfg.get("use_sliding_window") else None,
        )

    def kv_heads_per_chip(self, tp: int) -> int:
        """A TP rank's KV heads: its share, or one copied head when ranks outnumber them."""
        return max(self.kv_heads // tp, 1)

    def attn_weights(self, tp: int) -> int:
        """Elements of one layer's Q, K, V, and output projections on a TP rank, and the router."""
        hq, hkv = self.heads // tp, self.kv_heads_per_chip(tp)
        proj = hq * self.dqk + hkv * (self.dqk + self.dv) + hq * self.dv
        return self.hidden * (proj + self.experts)


@dataclass(frozen=True)
class Scheme:
    """A replica of n chips: attention TP x CP_act x DP, the MoE layers EP or TP over n."""

    # CP_kv splits a KV head's cache among the TP ranks that share it

    n: int
    tp: int
    dp: int
    moe: str
    cp_act: int = 1
    cp_kv: int = 1

    def __str__(self) -> str:
        if self.n == 1:
            return "TP1"
        parts = [("TP", self.tp), ("CPkv", self.cp_kv), ("CPact", self.cp_act), ("DP", self.dp)]
        attn = "x".join(f"{name}{k}" for name, k in parts if k > 1)
        return f"{attn}/{'EP' if self.moe == 'ep' else 'MoE-TP'}{self.n}"


@dataclass(frozen=True)
class Row:
    scheme: Scheme
    batch: int  # C
    t_pass: float
    chip_s: float  # chip-seconds per request


# D.1: attention


def pairs(q: float, c: float, m: float) -> float:
    """Query-key pairs of q new tokens after c cached ones, each seeing at most m keys (eq 7, 8)."""
    u = max(0.0, min(q, m - c - 1))
    return u * c + u * (u + 1) / 2 + ((q - u) * m if q > u else 0.0)


def layer_pairs(m: Model, q: float, c: float) -> float:
    """One sequence's query-key pairs in a layer: its window and its kv cache in entries (eq 9)."""
    cap = m.select * m.ratio if m.select else math.inf
    cache = pairs(q, c, cap) / m.ratio
    if m.window is None:
        return cache
    return pairs(q, c, m.window) + (0.0 if _sliding(m) else cache)


def _sliding(m: Model) -> bool:
    """A sliding-window layer: a window and no other kv cache."""
    return m.window is not None and m.ratio == 1 and m.select is None


def _entries(m: Model, n_ctx: float) -> tuple[float, float]:
    """(n_win, n_kv): the tokens the window holds and the kv cache's entries."""
    n_win = min(n_ctx, m.window) if m.window else 0.0
    return n_win, 0.0 if _sliding(m) else math.ceil(n_ctx / m.ratio)


def kv_stored(m: Model, n_ctx: float, heads: int) -> float:
    """Bytes one request stores in one layer for `heads` KV heads (eq 12; no sparse indexer)."""
    n_win, n_kv = _entries(m, n_ctx)
    return m.bytes * (n_win + n_kv) * heads * (m.dqk + m.dv)


def kv_read(m: Model, n_ctx: float, heads: int) -> float:
    """Bytes one decode step of one request reads in one layer (eq 13)."""
    n_win, n_kv = _entries(m, n_ctx)
    return m.bytes * (n_win + min(n_kv, m.select or math.inf)) * heads * (m.dqk + m.dv)


# D.2: mixture of experts


def zipf(experts: int, k: int, a: float) -> np.ndarray:
    """pi(i) = min(1, c / i^a) for the i-th most popular expert, c such that sum pi = k."""
    w = np.arange(1, experts + 1, dtype=float) ** -a
    lo, hi = 0.0, float(experts) ** a
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.minimum(1, mid * w).sum() < k else (lo, mid)
    return np.minimum(1, hi * w)


def expected_max(cdf: np.ndarray, lo: int = 0, step: int = 1) -> float:
    """E[max_j X_j] for independent ranks, from cdf[x, rank]: sum of 1 - prod_j F_j(x)."""
    # each row stands for `step` values of x from lo on; the product is 0 below lo, 1 past the end
    return lo + step * float((1 - cdf.prod(axis=1)).sum())


def max_pairs(trials: int, shares: np.ndarray) -> float:
    """E[max_j A_j] for A_j ~ Binomial(trials, f_j): (token, expert) pairs on the busiest rank."""
    from scipy.stats import binom

    mean, sd = trials * shares, np.sqrt(trials * shares * (1 - shares))
    lo = int(max(0.0, (mean - 12 * sd).max()))
    half = int(sd.max() / 40)  # the CDFs are smooth at this scale: one term per 2 half + 1 x
    x = np.arange(lo + half, int((mean + 12 * sd).max()) + 2 * half + 2, 2 * half + 1)
    unique, count = np.unique(shares, return_counts=True)
    cdf = binom.cdf(x[:, None], trials, unique[None, :]) ** count
    return expected_max(cdf, lo, 2 * half + 1)


def max_experts(hit: np.ndarray) -> float:
    """E[max_j Z_j] for Z_j a sum of Bernoulli(R_e) over rank j's experts; hit is [rank, R_e]."""
    pmf = np.ones((hit.shape[0], 1))
    for p in hit.T:
        p = p[:, None]
        pmf = np.pad(pmf * (1 - p), ((0, 0), (0, 1))) + np.pad(pmf * p, ((0, 0), (1, 0)))
    return expected_max(np.cumsum(pmf, axis=1).T)


def moe_load(m: Model, s: Scheme, tokens: int, pi: np.ndarray) -> tuple[float, float]:
    """(FLOPs, bytes) of one layer's routed experts on its busiest chip, for B = tokens."""
    f_pair = 6 * m.hidden * m.expert_width  # gate, up, and down projections
    expert_bytes = 3 * m.hidden * m.expert_width * m.bytes  # S_exp / E
    hit = 1 - (1 - pi) ** tokens  # R_e
    if s.moe == "tp":  # each chip holds 1/n of every expert: no imbalance
        return f_pair * tokens * m.topk / s.n, expert_bytes * hit.sum() / s.n
    # paper silent on placement: rank j holds experts j*E/n to (j+1)*E/n - 1, as vLLM does
    shares = np.clip(pi.reshape(s.n, -1).sum(axis=1) / m.topk, 0, 1)  # f_j = mu_j / k
    busiest = max_pairs(tokens * m.topk, shares), max_experts(hit.reshape(s.n, -1))
    return f_pair * busiest[0], expert_bytes * busiest[1]


# D.3: collectives and network


def bus(op: str, n: int) -> float:
    """nccl-tests' bus factor phi(n)."""
    return 2 * (n - 1) / n if op == "all_reduce" else (n - 1) / n


def comm_time(spec: dict, op: str, size: float, n: int) -> float:
    """Seconds for one collective over n chips of one domain, from the spec's best data."""
    # size is nccl-tests' message size: the vector reduced or gathered, or an all-to-all's buffer
    if n <= 1 or size <= 0:
        return 0.0
    if curve := spec.get("curves", {}).get(op, {}).get(str(n)):
        return _loglog(curve, size)
    if fit := spec.get("fit", {}).get(op):
        return fit["alpha"] + size * bus(op, n) / fit["bw"]  # eq 14
    return link_time(spec, op, size, n)


def _loglog(curve: list, size: float) -> float:
    """Measured (bytes, seconds) interpolated log-log; flat below, linear past (paper silent)."""
    xs, ts = zip(*sorted(curve))
    if size <= xs[0]:
        return ts[0]
    if size >= xs[-1]:
        return ts[-1] * size / xs[-1]
    return float(np.exp(np.interp(np.log(size), np.log(xs), np.log(ts))))


def link_time(spec: dict, op: str, size: float, n: int) -> float:
    """h(n) alpha_hop + S_link / BW_link from the spec sheet (eq 15), for its topology."""
    alpha, bw, topology = spec.get("alpha_hop", 0.0), spec["link_bw"], spec["topology"]
    if topology == "switch":
        if op == "all_reduce":  # paper silent: a reduce-scatter, then an all-gather
            return sum(link_time(spec, o, size, n) for o in ("reduce_scatter", "all_gather"))
        return alpha + (size if op == "reduce_scatter" else size * (n - 1) / n) / bw
    if topology == "full_mesh":  # n - 1 of the chip's domain - 1 links
        return alpha + size * bus(op, n) / (n - 1) / (bw / (spec["domain"] - 1))
    # torus: paper silent on S_link; the chip's bytes spread over the links its slice uses
    shape = _cube_like(n, len(spec["torus"]))
    used = 2 * sum(k > 1 for k in shape)
    per_link = bw / (2 * len(spec["torus"]))
    return sum(k // 2 for k in shape) * alpha + size * bus(op, n) / used / per_link


def _cube_like(n: int, axes: int) -> tuple[int, ...]:
    """The axis lengths of n chips on `axes` axes with the shortest longest axis."""
    if axes == 1:
        return (n,)
    shapes = (tuple(sorted((d, *_cube_like(n // d, axes - 1)))) for d in _divisors(n))
    return min(shapes, key=lambda shape: (max(shape), -min(shape)))


def a2a_time(spec: dict, phase: str, size: float, n: int, topk: int) -> float:
    """One expert all-to-all of `size` bytes per chip (eq 16 across domains)."""
    # paper silent on S_NIC: experts spread evenly over the domains
    dom = spec["domain"]
    if n <= dom:
        return comm_time(spec, "all_to_all", size, n)
    domains = n / dom
    if phase == "decode":  # each (token, expert) pair goes straight to its chip
        inside = comm_time(spec, "all_to_all", size * dom / n, dom)
        nic = size * (1 - dom / n)
    else:  # a token crosses the NIC once per domain it reaches, then that domain's links
        inside = comm_time(spec, "all_to_all", size, dom)
        nic = size / topk * (domains - 1) * (1 - (1 - 1 / domains) ** topk)
    t_nic = nic / spec["nic_bw"]
    return inside + t_nic if spec.get("pcie") else max(inside, t_nic)


# Forward pass, concurrency, and chip-seconds


def pass_time(
    m: Model, spec: dict, s: Scheme, phase: str, batch: int, isl: int, osl: int, pi: np.ndarray
) -> float:
    """T_pass of one forward pass over `batch` requests (eqs 1, 2); pi is [layers, E] or [E]."""
    decode = phase == "decode"
    q, ctx = (1, isl + osl / 2) if decode else (isl, 0)  # paper silent: decode at mean context
    seqs = math.ceil(batch / s.dp)  # the busiest attention group's
    tokens = seqs * q / s.cp_act  # new tokens on each of its chips
    hq, hkv = m.heads // s.tp, m.kv_heads_per_chip(s.tp)
    weights = m.attn_weights(s.tp)
    flops = 2 * tokens * weights  # projections and router
    flops += 2 * seqs / s.cp_act * layer_pairs(m, q, ctx) * hq * (m.dqk + m.dv)  # eq 10
    nbytes = m.bytes * weights + (seqs * kv_read(m, ctx, hkv) / s.cp_kv if decode else 0.0)
    comm = _attention_comm(m, spec, s, seqs * q, tokens) + _moe_comm(m, spec, s, phase, batch * q)
    per_pi = {}
    total = 0.0
    for layer in np.broadcast_to(pi, (m.layers, m.experts)):
        key = layer.tobytes()
        if key not in per_pi:
            moe_flops, moe_bytes = moe_load(m, s, batch * q, layer)
            t_c = (flops + moe_flops) / spec["flops"]
            t_m = (nbytes + moe_bytes) / spec["hbm_bw"]
            per_pi[key] = (max(t_c, t_m) if decode else t_c) + comm  # prefill: compute bound
        total += per_pi[key]
    return total


def _attention_comm(m: Model, spec: dict, s: Scheme, group_tokens: float, tokens: float) -> float:
    """One layer's attention TP, KV CP, and activation CP collectives (D.3's table)."""
    b, hq, hkv = m.bytes, m.heads // s.tp, m.kv_heads_per_chip(s.tp)
    t = comm_time(spec, "all_reduce", tokens * m.hidden * b, s.tp)
    shared = tokens * hq * s.cp_kv * b  # per head width: queries in, outputs out
    t += comm_time(spec, "all_gather", shared * m.dqk, s.cp_kv)
    t += comm_time(spec, "reduce_scatter", shared * m.dv, s.cp_kv)
    if s.cp_act > 1:
        kv = comm_time(spec, "all_gather", group_tokens * hkv * (m.dqk + m.dv) * b, s.cp_act)
        queries = comm_time(spec, "all_gather", group_tokens * hq * m.dqk * b, s.cp_act)
        outputs = comm_time(spec, "reduce_scatter", group_tokens * hq * m.dv * b, s.cp_act)
        t += min(kv, queries + outputs)
    return t


def _moe_comm(m: Model, spec: dict, s: Scheme, phase: str, tokens: int) -> float:
    """One layer's expert TP all-reduce, or EP all-to-all dispatch and combine (D.3's table)."""
    act = tokens * m.hidden * m.bytes
    if s.moe == "tp":  # paper silent: first gather tokens DP or CP split, as Dense TP does
        gather = comm_time(spec, "all_gather", act, s.n) if s.dp * s.cp_act > 1 else 0.0
        return gather + comm_time(spec, "all_reduce", act, s.n)
    return 2 * a2a_time(spec, phase, act * m.topk / s.n, s.n, m.topk)


def weight_bytes(m: Model, s: Scheme) -> float:
    """Weights on one chip: attention per TP group, 1/n of the experts, and embeddings."""
    # paper silent: embeddings shard as attention does, as vLLM's do
    experts = m.experts * 3 * m.hidden * m.expert_width / s.n
    embed = (1 if m.tied else 2) * m.vocab * m.hidden / s.tp
    return m.bytes * (m.layers * (m.attn_weights(s.tp) + experts) + embed)


def c_memory(m: Model, spec: dict, s: Scheme, n_ctx: int) -> int:
    """C_memory: the most requests whose KV cache, at n_ctx tokens, fits beside the weights."""
    per_request = m.layers * kv_stored(m, n_ctx, m.kv_heads_per_chip(s.tp))
    free = spec["hbm_bytes"] - weight_bytes(m, s)
    return s.dp * int(free // (per_request / (s.cp_kv * s.cp_act))) if free > 0 else 0


def concurrency(
    m: Model, spec: dict, s: Scheme, phase: str, traffic: tuple, sla: tuple, pi: np.ndarray
) -> tuple[int, float] | None:
    """C = min(C_memory, C_speed) (eq 3) and T_pass at C; None if one request misses."""
    (isl, osl), decode = traffic, phase == "decode"
    limit = 1 / sla[1] if decode else sla[0]
    cap = c_memory(m, spec, s, isl + osl if decode else isl)  # paper silent: a whole request

    def t(c: int) -> float:
        return pass_time(m, spec, s, phase, c, isl, osl, pi)

    if cap < 1 or t(1) > limit:
        return None
    lo, hi = 1, 2
    while hi <= cap and t(hi) <= limit:
        lo, hi = hi, 2 * hi
    hi = min(hi, cap + 1)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if t(mid) <= limit else (lo, mid)
    return lo, t(lo)


def schemes(m: Model, spec: dict, max_chips: int, phase: str) -> list[Scheme]:
    """Appendix D's admissible schemes on up to max_chips (TP_dense = N: no dense layers)."""
    # paper silent: attention TP and CP stay in one domain, as only the expert all-to-all is
    # modeled across domains; decode has one new token per sequence, so no activation CP
    dom, out = spec["domain"], []
    for n in range(1, max_chips + 1):
        for moe in ("ep", "tp"):
            if moe == "ep" and (m.experts % n or (n > dom and not spec.get("nic_bw"))):
                continue  # rule 2a
            if moe == "tp" and (n == 1 or n > dom or m.expert_width % n):
                continue  # rule 2b; on one chip MoE TP is EP
            for tp in _divisors(n):
                if tp > dom or m.heads % tp or (m.kv_heads % tp and tp % m.kv_heads):
                    continue  # rule 4a, KV heads copied when TP ranks outnumber them
                for cp_kv in _divisors(max(tp // m.kv_heads, 1)):  # rule 4c
                    for cp_act in _divisors(n // tp) if phase == "prefill" else (1,):
                        if tp * cp_act <= dom:  # rules 4b, 4d: tp * cp_act divides n
                            out.append(Scheme(n, tp, n // (tp * cp_act), moe, cp_act, cp_kv))
    return out


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def rank(
    m: Model,
    spec: dict,
    phase: str,
    traffic: tuple,
    sla: tuple,
    pi: np.ndarray,
    max_chips: int,
) -> list[Row]:
    """The schemes that meet the phase's SLA, fewest chip-seconds per request first (eqs 4, 5)."""
    rows = []
    for s in schemes(m, spec, max_chips, phase):
        if found := concurrency(m, spec, s, phase, traffic, sla, pi):
            c, t = found
            passes = traffic[1] if phase == "decode" else 1
            rows.append(Row(s, c, t, s.n * t * passes / c))
    return sorted(rows, key=lambda r: r.chip_s)


def choose(rows: list[Row], eps: float) -> Row:
    """Of the schemes within eps of the fewest chip-seconds, the one on the fewest chips."""
    near = [r for r in rows if r.chip_s <= rows[0].chip_s * (1 + eps)]
    return min(near, key=lambda r: (r.scheme.n, r.chip_s))


def tpm(traffic: tuple, prefill: Row, decode: Row) -> float:
    """Tokens per minute per chip (eq 6)."""
    return 60 * sum(traffic) / (prefill.chip_s + decode.chip_s)


def load_spec(sources: list[str]) -> dict:
    """The chip spec: each source, a chip of CHIPS or a JSON file, over the ones before it."""
    spec: dict = {}
    names: list[str] = []
    for source in sources:
        if source not in CHIPS and not Path(source).is_file():
            raise SystemExit(f"{source}: neither a chip of {', '.join(CHIPS)} nor a spec file")
        part = CHIPS.get(source) or json.loads(Path(source).read_text())
        spec.update(part)
        names.append(str(part.get("source", source)))
    return {**spec, "source": " + ".join(names)}


def load_pi(m: Model, routing: str | None, a: float) -> np.ndarray:
    if not routing:
        return zipf(m.experts, m.topk, a)
    pi = np.asarray(json.loads(Path(routing).read_text())["pi"], dtype=float)
    if pi.shape != (m.layers, m.experts):
        raise SystemExit(f"{routing}: pi is {pi.shape}, not [{m.layers}, {m.experts}]")
    return pi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", help="a Hugging Face config.json, or the directory that holds it")
    ap.add_argument(
        "--spec", action="append", help=f"{', '.join(CHIPS)}, or a JSON file; later win"
    )
    ap.add_argument("--nic-gbps", type=float, help="each chip's scale-out NIC, Gb/s")
    ap.add_argument("--isl", type=int, default=1024)
    ap.add_argument("--osl", type=int, default=256)
    ap.add_argument("--ttft", type=float, default=1.5, help="prefill SLA, seconds")
    ap.add_argument("--tps", type=float, default=40.0, help="decode SLA, tokens/s per user")
    ap.add_argument("--max-chips", type=int, default=4096, help="N_max")
    ap.add_argument("--routing", help="measured pi_e per layer, JSON")
    ap.add_argument("--zipf", type=float, default=0.0, help="Zipf exponent a without --routing")
    ap.add_argument("--top", type=int, default=10, help="schemes to list per phase")
    ap.add_argument(
        "--eps", type=float, default=0.05, help="chip-seconds within which fewer chips win"
    )
    a = ap.parse_args()
    m, spec = Model.from_hf(a.config), load_spec(a.spec or ["MI355X"])
    if a.nic_gbps:
        spec["nic_bw"] = a.nic_gbps * 1e9 / 8
    pi, traffic, sla = load_pi(m, a.routing, a.zipf), (a.isl, a.osl), (a.ttft, a.tps)
    print(f"{m.name}: {m.layers} layers, {m.experts} experts top-{m.topk}")
    print(f"spec: {spec['source']}")
    print(f"routing: {a.routing or f'Zipf a={a.zipf}'}; ISL {a.isl}, OSL {a.osl}")
    print(f"SLA: TTFT {a.ttft} s, decode {a.tps} tokens/s per user; N_max {a.max_chips}")
    rows = {p: rank(m, spec, p, traffic, sla, pi, a.max_chips) for p in PHASES}
    if missing := [p for p in PHASES if not rows[p]]:
        raise SystemExit("no admissible scheme meets the SLA: " + ", ".join(missing))
    chosen = {p: choose(rows[p], a.eps) for p in PHASES}
    head = ("scheme", "chips", "C", "T_pass ms", "chip-s/req", "TPM/chip")
    for phase in PHASES:
        twin = "decode" if phase == "prefill" else "prefill"
        other = chosen[twin]
        print(
            f"\n{phase}: {len(rows[phase])} schemes meet the SLA; TPM with {twin} on {other.scheme}"
        )
        print("  {:22s} {:>5s} {:>7s} {:>10s} {:>11s} {:>10s}".format(*head))
        for r in rows[phase][: a.top]:
            pair = (r, other) if phase == "prefill" else (other, r)
            mark = " <" if r is chosen[phase] else ""
            print(
                f"  {str(r.scheme):22s} {r.scheme.n:5d} {r.batch:7d} {1e3 * r.t_pass:10.2f} "
                f"{r.chip_s:11.4g} {tpm(traffic, *pair):10.0f}{mark}"
            )
    p, d = chosen["prefill"], chosen["decode"]
    print(f"\nchosen: prefill {p.scheme}, decode {d.scheme}: {tpm(traffic, p, d):.0f} TPM per chip")


if __name__ == "__main__":
    main()
