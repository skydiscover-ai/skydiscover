"""plan_point.py <task.json> <conc> [<pushed serve.json>]: one point's recipe and KV-offload plan.

Prints shell assignments (PLAN_RECIPE, PLAN_SHAPE, PLAN_KV, PLAN_BACKEND, PLAN_META, PLAN_DRAM)
for run.sh point to export. The rules live in task.json "benchmark": "offload" turns KV offload on
from a concurrency; "routing" picks the recipe, first matching rule wins.
"""

import json
import shlex
import sys


def plan(task, conc, serve=None):
    """The recipe, serve.json shape, and KV-offload variables for one concurrency."""
    bench = task["benchmark"]
    off = bench.get("offload") or {}
    offload = bool(off) and conc >= off.get("min_concurrency", 0)
    recipe = None
    for rule in bench["routing"]:
        if "concurrencies" in rule and conc not in rule["concurrencies"]:
            continue
        if conc < rule.get("min", 0) or conc > rule.get("max", 10**9):
            continue
        key = rule.get("if_serve_json_has", "").format(conc=conc)
        if key and key not in (serve or {}):
            continue
        recipe = rule["recipe"]
        if rule.get("offload") is False:
            offload = False
        break
    if recipe is None:
        raise SystemExit(f"no routing rule in task.json matches c{conc}")
    if not offload:
        return {
            "recipe": recipe,
            "shape": "kvnone",
            "kv": "none",
            "backend": "",
            "meta": "",
            "dram": 0,
        }
    return {"recipe": recipe, "shape": off["backend"], "kv": off.get("kv", "dram"),
            "backend": off["backend"], "meta": json.dumps(off.get("metadata") or {}),
            "dram": off.get("dram_gb", 0)}  # fmt: skip


if __name__ == "__main__":
    task = json.load(open(sys.argv[1]))
    serve = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
    point = plan(task, int(sys.argv[2]), serve)
    for name in ("recipe", "shape", "kv", "backend", "meta", "dram"):
        print(f"PLAN_{name.upper()}={shlex.quote(str(point[name]))}")
