"""Each GPU kernel's launches and GPU time on one rank, and the report a submit prints of them."""

from __future__ import annotations

from typing import Any, Iterable

TOP = 8  # kernels a report prints
KEPT = 20  # kernels a report keeps in results.jsonl
NAME_CHARS = 160
# A kernel changed beyond noise when its GPU time moved by more than NOISE of its own and
# NOISE_TOTAL of the probe's: probes of unchanged code move a kernel's time by a few percent, and
# GEMM libraries pick other tiles from probe to probe, which moves time between kernels of the
# same launch count; so launch counts alone say nothing.
NOISE = 0.10
NOISE_TOTAL = 0.015
_profile: Any = None  # this process's running profile, between start() and stop()


def start() -> None:
    """Start recording the kernels this process launches, in place of a recording left running."""
    from torch.profiler import ProfilerActivity, profile

    global _profile
    if _profile is not None:  # a submit that died between start and stop
        _profile.stop()
    _profile = profile(activities=[ProfilerActivity.CUDA])
    _profile.start()


def stop() -> dict[str, list]:
    """Stop recording: {kernel name: [launches, GPU microseconds]} since start()."""
    global _profile
    if _profile is None:
        raise RuntimeError("no kernel trace was started")
    profile, _profile = _profile, None
    profile.stop()
    table: dict[str, list] = {}
    for event in profile.events():
        if event.device_type.name == "CUDA":  # the runtime's own calls are CPU events
            entry = table.setdefault(event.name, [0, 0.0])
            entry[0] += 1
            entry[1] += event.time_range.elapsed_us()
    return table


def merge(tables: Iterable[dict[str, list]]) -> dict[str, list]:
    """The tables of every rank, summed per kernel."""
    out: dict[str, list] = {}
    for table in tables:
        for name, (count, us) in table.items():
            entry = out.setdefault(name, [0, 0.0])
            entry[0] += count
            entry[1] += us
    return out


def diff(seed: dict[str, list], candidate: dict[str, list]) -> dict:
    """Both totals, and the KEPT kernels whose GPU time changed most, candidate against seed."""
    rows: list[list[Any]] = []
    for name in set(seed) | set(candidate):
        (sn, sus), (cn, cus) = seed.get(name, (0, 0.0)), candidate.get(name, (0, 0.0))
        rows.append([name, sn, cn, round(sus, 1), round(cus, 1)])
    rows.sort(key=lambda r: (-abs(r[4] - r[3]), r[0]))
    return {
        "seed_us": round(sum(us for _, us in seed.values()), 1),
        "candidate_us": round(sum(us for _, us in candidate.values()), 1),
        "seed_launches": sum(n for n, _ in seed.values()),
        "candidate_launches": sum(n for n, _ in candidate.values()),
        "changed": rows[:KEPT],
    }


def compare(seed: dict, candidate: dict) -> dict:
    """diff() of two probes, with the seconds tracing added (the seed's, unless cached)."""
    if "error" in seed or "error" in candidate:
        return {"error": seed.get("error") or candidate["error"]}
    seconds = candidate["seconds"] + (0 if seed.get("cached") else seed["seconds"])
    out = diff(seed["kernels"], candidate["kernels"])
    return {**out, "seconds": round(seconds, 1), "seed_cached": bool(seed.get("cached"))}


def changed(report: dict) -> list[list]:
    """The kept kernels whose GPU time changed beyond noise."""
    floor = NOISE_TOTAL * report["seed_us"]
    return [r for r in report["changed"] if abs(r[4] - r[3]) > max(NOISE * r[3], floor)]


def lines(report: dict) -> list[str]:
    """What a submit prints about its kernel report."""
    if "error" in report:
        return [f"kernels: no report: {report['error']}"]
    seed, cand = report["seed_us"] / 1000, report["candidate_us"] / 1000
    change = cand / seed - 1 if seed else 0.0
    head = (
        f"kernels in a short probe of each case, candidate against seed: GPU time {cand:.2f} ms "
        f"against {seed:.2f} ms ({change:+.1%}), {report['candidate_launches']:,} launches against "
        f"{report['seed_launches']:,}; tracing added {report['seconds']} s"
    )
    rows = changed(report)[:TOP]
    if not rows:
        noise = f"{NOISE:.0%} of its own and {NOISE_TOTAL:.1%} of the probe's"
        return [head, f"  no kernel's GPU time changed beyond noise ({noise})"]
    out = [head + "; the kernels that changed most:"]
    for name, sn, cn, sus, cus in rows:
        what = " (new)" if not sn else " (gone)" if not cn else ""
        launches = f"{cn - sn:+,} launches" if cn != sn else "same launches"
        out.append(f"  {(cus - sus) / 1000:+.3f} ms  {launches}  {short(name)}{what}")
    return out


def short(name: str) -> str:
    """A kernel's name without its parameter list, which repeats the template, cut to NAME_CHARS."""
    name = name.removeprefix("void ")
    if name.endswith(")"):
        depth = 0
        for i in range(len(name) - 1, -1, -1):
            depth += {")": 1, "(": -1}.get(name[i], 0)
            if depth == 0:
                name = name[:i] if i else name
                break
    return name if len(name) <= NAME_CHARS else name[: NAME_CHARS - 3] + "..."
