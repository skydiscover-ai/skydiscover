#!/usr/bin/env bash
# digest.sh [<run>]: a read-only summary of a live run: grades, the crown, each writer's stage, and
# the latest decisions. It never runs status.py, so it is safe beside the lead. Without <run>, it
# picks the newest run under $SKYDISCOVER_RUNS or ./.skydiscover. Example: watch -n 300 digest.sh
set -u
RUN=${1:-$(ls -dt "${SKYDISCOVER_RUNS:-.skydiscover}"/skyopt-*/ 2>/dev/null | head -1)}
[ -n "$RUN" ] && [ -f "$RUN/run.json" ] || { echo "no run found"; exit 0; }
python3 - "$RUN" <<'PY'
import glob, json, os, sys, time
run = sys.argv[1]
def read(path):
    try:
        return open(path).read()
    except (OSError, ValueError):
        return ""
def parse(text):
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}
clock = lambda t: time.strftime("%a %H:%M", time.localtime(t)) if t else "?"
rows = map(parse, read(f"{run}/trusted/ledger.jsonl").splitlines())  # mirrors ledger.rows
grades = [r for r in rows if r and not r.get("cached")]
end = parse(read(f"{run}/run.json")).get("deadline")
print(f"{run}\nnow {clock(time.time())}, deadline {clock(end)}, {len(grades)} grades")
base = next((r["score"] for r in grades if r.get("worker") == "baseline" and r.get("score")), 0)
best = parse(read(f"{run}/trusted/best.json"))
if best:
    gain = f", {best['median'] / base:.3f}x the baseline" if base and best.get("median") else ""
    print(f"crown {best.get('worker')} median {best.get('median')}{gain}")
for r in grades[-8:]:
    d = r.get("detail")  # mirrors ledger.failure
    why = (d.get("reason") or d.get("error") or d) if isinstance(d, dict) else d
    fail = "" if r.get("ok") else f" FAIL {str(why)[:100]}"
    print(f"  {clock(r.get('ts'))} {r.get('worker')!s:12} {r.get('score') or 0:10.4g}{fail}")
for sig in sorted(glob.glob(f"{run}/workers/*/signal.json")):
    s = parse(read(sig))
    if not s:
        continue
    age = (time.time() - os.path.getmtime(sig)) / 60
    target = str(s.get("target", ""))[:70]
    print(f"  {sig.split('/')[-2]:12} {s.get('stage', '')!s:10} {target} ({age:.0f} min)")
PY
[ -f "$RUN/decisions.md" ] && tail -5 "$RUN/decisions.md"
exit 0
