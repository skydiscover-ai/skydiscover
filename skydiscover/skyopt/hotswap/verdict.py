"""What a submit's readings say: candidate over seed per case, the gates' verdict, the reach."""

from __future__ import annotations

import math
import statistics

from . import bench

ABBA = ("seed", "candidate")
DRIFT = 0.03  # a bracket whose seed readings differ by more, in any case, is read once more
GATES = {  # each change a gate reads: its limit's key, and why it refuses beyond the limit
    "nll": ("nll", "mean NLL moved {change:+.3%} from the seed's (limit {limit:.2%})"),
    "decode": (
        "decode",
        "its greedy decode moved {change:.3f} nats a token from the seed's (limit {limit})",
    ),
    "match": ("min_match", "{change:.0%} of greedy outputs match the seed's (limit {limit:.0%})"),
}


def arms(rounds: int, cached: bool) -> list[str]:
    """What each reading of a submit measures: a bracket for one round, else ABBA rounds."""
    if rounds == 1:
        return ["candidate", "seed"] if cached else ["seed", "candidate", "seed"]
    return [arm for i in range(rounds) for arm in (ABBA if i % 2 == 0 else ABBA[::-1])]


def pairs(readings: list[tuple[str, dict]], rounds: int) -> list[dict]:
    """Each candidate reading with the seed readings beside it, as reading() compares them."""
    if rounds == 1:  # seed, candidate, seed[, candidate, seed]
        seeds, candidates = [r for _, r in readings[::2]], [r for _, r in readings[1::2]]
        paired = [(seeds[i + j], c) for i, c in enumerate(candidates) for j in (0, 1)]
        return [{"seed": s, "candidate": c} for s, c in paired]
    return [dict(readings[i : i + 2]) for i in range(0, len(readings), 2)]


def drift(readings: list[tuple[str, dict]]) -> bool:
    """Whether the seed's two readings around the last candidate reading differ beyond DRIFT."""
    before, after = readings[-3][1]["cases"], readings[-1][1]["cases"]
    return any(abs(after[n] / before[n] - 1) > DRIFT for n in before)


def reading(row: dict) -> dict:
    """Per-case median ratio, its spread, their geomean, and the gate's verdict."""
    if row.get("error") or not row["rounds"]:
        return {"ratios": {}, "score": 0.0, "ok": False}
    rounds = row["rounds"]
    per_round = {
        name: [r["candidate"]["cases"][name] / r["seed"]["cases"][name] for r in rounds]
        for name in rounds[0]["seed"]["cases"]
    }
    ratios = {name: statistics.median(values) for name, values in per_round.items()}
    spread = {name: max(values) - min(values) for name, values in per_round.items()}
    match = min(share_equal(r["seed"]["gate"], r["candidate"]["gate"]) for r in rounds)
    out = {"ratios": ratios, "spread": spread, "score": bench.geomean(ratios.values())}
    out.update(gate_match=match, latency=_latency(rounds))
    out["decode_change"] = _worst(
        bench.decode_change(r["seed"]["gate"], r["candidate"]["gate"]) for r in rounds
    )
    limits = {"nll": row.get("max_nll_change"), "decode": row.get("max_decode_change")}
    limits["min_match"] = row["min_match"]
    warnings = []
    if limits["decode"] is None:
        warnings.append("the workload sets no gate.max_change: the decode is read, not checked")
    if all("nll" in r[arm] for r in rounds for arm in ABBA):
        out["nll_change"] = _worst(
            abs(r["candidate"]["nll"] / r["seed"]["nll"] - 1) for r in rounds
        )
    elif limits["nll"] is not None:
        warnings.append("the workload sets nll.max_change but a reading has no NLL")
    if warnings:
        out["warnings"] = warnings
    changes = {"nll": out.get("nll_change"), "decode": out["decode_change"], "match": match}
    refused = failures(changes, limits)
    # no change read is not no change made: an unreached edit never passes
    return {**out, "refused": refused, "ok": not refused and not unreached(row)}


def failures(changes: dict, limits: dict) -> list[str]:
    """Why the gates refuse a candidate: each change beyond its limit, where a limit is set."""
    out = []
    for key, (limit_key, why) in GATES.items():
        change, limit = changes.get(key), limits.get(limit_key)
        if limit is None:
            continue
        if change is None:
            out.append(f"no {key} reading to check against its limit ({limit})")
        elif not (change >= limit if key == "match" else abs(change) <= limit):  # NaN fails
            out.append(why.format(change=change, limit=limit))
    return out


def contaminated(reading: dict, seed: dict, margin: float) -> str | None:
    """Why a candidate's contamination probe fails against the seed's, or None."""
    # a prefix-hit probe that read far less from the cache leaves that condition untested
    if reading["prefix_cached"] < seed["prefix_cached"] / 2:
        return (
            f"KV-cache check: the prefix-hit probes read {reading['prefix_cached']:.0%} of the "
            f"shared prefix from the cache, the seed's {seed['prefix_cached']:.0%}"
        )
    far = [n for n in bench.CONDITIONS if not reading[n] <= seed[n] + margin]  # NaN fails
    if not far:
        return None
    moved = "; ".join(
        f"{bench.CONDITIONS[n]} by {reading[n]:.3f} nats a token (the seed {seed[n]:.3f})"
        for n in far
    )
    return f"KV-cache contamination: the probes' logprobs moved {moved}; limit +{margin} nats"


def share_equal(a: list, b: list) -> float:
    """The share of the gate prompts whose greedy outputs are equal, token for token."""
    return sum(x["tokens"] == y["tokens"] for x, y in zip(a, b)) / max(len(a), 1)


def _worst(values) -> float:
    """The largest of `values`, or NaN if any is: max() lets a later NaN pass."""
    values = list(values)
    return math.nan if any(math.isnan(v) for v in values) else max(values)


def _latency(rounds: list[dict]) -> dict:
    """Per case, the median ratio of each latency stat, candidate over seed: lower is better."""
    out: dict = {}
    for name in rounds[0]["seed"].get("stats", {}):
        for stat in ("ttft_s", "itl_p99_s"):
            both = [
                (_stat(r["seed"], name, stat), _stat(r["candidate"], name, stat)) for r in rounds
            ]
            values = [c / s for s, c in both if s and c is not None]
            if values:
                out.setdefault(name, {})[stat] = round(statistics.median(values), 4)
    return out


def _stat(reading: dict, case: str, stat: str) -> float | None:
    return reading.get("stats", {}).get(case, {}).get(stat)


def unreached(row: dict) -> bool:
    """Whether the edit had no effect: none of its functions ran, and it sets no value or file."""
    ran = row.get("ran") or {}
    may_act = ran.get("ran") or ran.get("values") or ran.get("files")
    return bool(ran.get("watched")) and not may_act


def reach_lines(row: dict) -> list[str]:
    """What a submit prints about its reach: aiter modules' launches, then Python functions."""
    return _module_lines(row) + _python_lines(row.get("ran") or {}, unreached(row))


def _module_lines(row: dict) -> list[str]:
    built, probe = row.get("aiter") or {}, row.get("launches") or {}
    lines = []
    for module in built.get("modules", {}):
        how = "cached" if module in built["cached"] else f"built in {built['build_s']} s"
        line = f"aiter {module}: rebuilt ({how})"
        launches = probe.get("launches", {}).get(module)
        if "error" in probe:
            line += f"; reach unknown: {probe['error']}"
        elif launches:
            line += f"; its kernels launched {launches} times in a short prefill and decode"
        elif launches == 0 and probe["kernels"]:
            line += (
                "; no effect: none of its kernels launched in a short prefill and decode, so the "
                "engine runs other kernels at these shapes"
            )
        elif launches == 0:
            line += "; reach unknown: the profiler saw no kernel launch at all"
        lines.append(line)
    return lines


def _python_lines(ran: dict, none_ran: bool) -> list[str]:
    if "error" in ran:
        return [f"reach unknown: {ran['error']}"]
    lines = []
    if none_ran:
        lines.append(
            f"no effect: none of the {ran['watched']} functions this edit changed ran during the "
            "swap's graph capture or the reading. Code that runs only when the engine starts "
            "(choosing an attention backend, a default, a config) needs a grade to be measured"
        )
    elif ran.get("never"):
        lines.append(f"of the edit's functions, these never ran: {', '.join(ran['never'][:8])}")
    if ran.get("monitoring") is False:
        lines.append(
            "reach unknown: this Python has no sys.monitoring (3.12 and later), so an edit that "
            "acts only when the engine starts reads as no change here"
        )
    if ran.get("values"):
        lines.append(
            f"not watched: the edit sets values ({', '.join(ran['values'][:8])}); no check sees "
            "code read them, and one read only when the engine starts reads as no change here"
        )
    if ran.get("files") and not ran.get("ran"):
        lines.append(
            f"not watched: the edit writes files ({', '.join(ran['files'][:8])}); no check "
            "sees the engine read them, and one read only when the engine starts reads as no "
            "change here"
        )
    return lines
