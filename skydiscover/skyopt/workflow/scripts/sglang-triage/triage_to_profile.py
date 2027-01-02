#!/usr/bin/env python3
"""Turn an llm-torch-profiler-analysis report into SkyOpt's profile.json."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict

HEADER = (
    "| Kernel | Category | GPU time | Share | Launches | Python location (site share) | CPU op |"
)


def parse_kernel_table(text: str) -> dict[str, list[dict]]:
    """{stage: [{"kernel", "category", "ms", "share", "where"}]} from the report's Kernel Table."""
    stages: dict[str, list[dict]] = {}
    stage, inside, header_seen = "all", False, False
    for line in text.splitlines():
        bare = line.strip()
        if bare == "Kernel Table":
            inside = True
            continue
        if not inside:
            continue
        if bare.endswith("Table") and not bare.startswith("|"):
            break  # the next section of the report
        m = re.match(r"^#####\s+(.+?)$", bare)
        if m:
            name = m.group(1).lower()
            stage = "prefill" if "prefill" in name or "extend" in name else m.group(1)
            continue
        if not bare.startswith("|"):
            if bare:
                raise SystemExit(f"unrecognised line in the Kernel Table: {line!r}")
            continue
        if bare == HEADER:
            header_seen = True
            continue
        if set(bare) <= set("|-: "):  # the |---| separator row
            continue
        if not header_seen:
            raise SystemExit(f"Kernel Table header changed; expected: {HEADER}")
        cells = [c.strip() for c in bare.strip("|").split("|")]
        if len(cells) > 1 and all(c == "-" for c in cells[1:]):
            continue  # "No kernel rows at or above 1.0% share."
        ms = re.fullmatch(r"([\d.]+)\s*(us|ms|s)", cells[2]) if len(cells) == 7 else None
        share = re.fullmatch(r"([\d.]+)%", cells[3]) if ms else None
        if not ms or not share:
            raise SystemExit(f"unparseable Kernel Table row: {line!r}")
        scale = {"us": 1e-3, "ms": 1.0, "s": 1e3}[ms.group(2)]
        stages.setdefault(stage, []).append(
            {
                "kernel": cells[0],
                "category": cells[1],
                "ms": float(ms.group(1)) * scale,
                "share": float(share.group(1)) / 100,
                "where": cells[5],
            }
        )
    if not stages:
        raise SystemExit("no Kernel Table rows found: is this llm-torch-profiler-analysis output?")
    return stages


def to_profile(
    stages: dict[str, list[dict]], mapping: dict[str, list[str]], stage: str
) -> dict[str, float]:
    rules = [(region, [re.compile(p, re.I) for p in pats]) for region, pats in mapping.items()]
    ms_by_region: dict[str, float] = defaultdict(float)
    for name, rows in stages.items():
        if stage != "all" and name != stage:
            continue
        shown = sum(r["share"] for r in rows)
        # The stage's whole GPU time, hidden rows included.
        total_ms = sum(r["ms"] for r in rows) / shown if shown else 0.0
        for r in rows:
            key = f"{r['kernel']} | {r['category']} | {r['where']}"
            region = next(
                (reg for reg, pats in rules if any(p.search(key) for p in pats)), r["category"]
            )
            ms_by_region[region] += r["ms"]
        ms_by_region["other (<1% rows)"] += max(0.0, total_ms - sum(r["ms"] for r in rows))
    total = sum(ms_by_region.values())
    if not total:
        return {}
    shares = sorted(ms_by_region.items(), key=lambda kv: -kv[1])
    return {k: round(v / total, 4) for k, v in shares if v / total >= 0.001}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("triage")
    ap.add_argument("--map", help="JSON {region: [regex, ...]}; default: group by kernel category")
    ap.add_argument("--stage", default="all", choices=["all", "prefill", "decode"])
    ap.add_argument("-o", "--output", help="write profile.json here (default: stdout only)")
    a = ap.parse_args(argv)
    with open(a.triage, errors="replace") as f:
        stages = parse_kernel_table(f.read())
    mapping: dict[str, list[str]] = {}
    if a.map:
        with open(a.map) as f:
            mapping = json.load(f)
    prof = to_profile(stages, mapping, a.stage)
    if not prof:
        raise SystemExit(f"no rows for stage {a.stage!r}; the report has: {', '.join(stages)}")
    for name, rows in stages.items():
        print(
            f"{name}: {len(rows)} rows, {sum(r['ms'] for r in rows):.2f} ms shown", file=sys.stderr
        )
    print(json.dumps(prof, indent=1))
    if a.output:
        with open(a.output, "w") as f:
            json.dump(prof, f, indent=1)


if __name__ == "__main__":
    main()
