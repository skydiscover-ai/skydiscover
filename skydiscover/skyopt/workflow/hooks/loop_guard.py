#!/usr/bin/env python3
"""Stop, SubagentStop, SessionStart: the lead and every slot keep working until the run ends."""

from __future__ import annotations

import fcntl
import json
import os
import re
import sys
import time
from pathlib import Path

SLOT = re.compile(r"^skyopt-slot: (.+) (\S+)\s*$", re.M)  # ends a writer's or the control's prompt
CONTROL = "w00_control"  # no wind-down: runs to the deadline or a stop; mirrors ledger.CONTROL
SPIN_S = 60  # an agent that stops again this soon after being sent back is let go
STALE_S = 1800  # a lead with no live process quiet this long is gone (keepalive.sh's STALE)
KIT = Path(__file__).resolve().parent.parent


def load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def last_grade(run: Path) -> float:
    """The ts of the ledger's last row, 0.0 before any."""
    try:
        lines = (run / "trusted" / "ledger.jsonl").read_bytes().splitlines()
    except OSError:
        return 0.0
    for line in reversed(lines):
        try:
            return float(json.loads(line)["ts"])
        except (ValueError, KeyError, TypeError):
            pass  # a torn line
    return 0.0


def finalized(run: Path) -> bool:
    """Whether the published result.json holds finalize.json's ts, later than the last grade's."""
    final, meta = load(run / "trusted" / "finalize.json"), load(run / "run.json")
    try:  # result.json in the folder publish.destination names
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(meta["start"]))
        dest = Path(meta["project"]) / "outputs" / "skyopt" / f"{meta['slug']}_{stamp}"
        ts = final["ts"]
        return load(dest / "result.json").get("ts") == ts and last_grade(run) < ts <= time.time()
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return False


def live(run: Path) -> bool:
    return (run / "trusted").is_dir() and not finalized(run)


def deadline(run: Path) -> float:
    return float(load(run / "run.json").get("deadline") or 0)


def lead_lives(lead: dict) -> bool:
    """Whether the lead's Claude process runs; mirrors status.lead_lives."""
    try:
        return b"claude" in Path(f"/proc/{int(lead['pid'])}/cmdline").read_bytes()
    except (KeyError, OSError, TypeError, ValueError):
        return False


def stopped(run: Path, worker: str) -> bool:
    """Whether decisions.md holds a `stop <worker>` line, in ledger.decided's line grammar."""
    try:
        text = (run / "decisions.md").read_text(errors="replace")
    except OSError:
        return False
    line = rf"^[\s*-]*(?:\d{{1,2}}:\d{{2}}\s+)?stop {re.escape(worker)}\b"
    return re.search(line, text, re.M) is not None


def spun(run: Path, key: str) -> bool:
    """Whether key was sent back under SPIN_S ago; stamps now either way."""
    stamp = run / "trusted" / "stops" / key
    recent = stamp.exists() and time.time() - stamp.stat().st_mtime < SPIN_S
    stamp.parent.mkdir(exist_ok=True)
    stamp.touch()
    return recent


def runs(payload: dict) -> list[Path]:
    cwd = Path(payload.get("cwd") or os.getcwd())
    metas = (f for d in (cwd, *cwd.parents) for f in d.glob(".skydiscover/*/run.json"))
    return sorted({f.parent.resolve() for f in metas if live(f.parent)})


def led(payload: dict) -> list[Path]:
    sid = payload.get("session_id")
    mine = [r for r in runs(payload) if load(r / "trusted" / "lead.json").get("session") == sid]
    return mine if sid else []


def prompt(transcript: str) -> str:
    try:
        with open(transcript) as f:
            content = json.loads(f.readline())["message"]["content"]
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    if isinstance(content, list):
        content = "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    return content if isinstance(content, str) else ""


def slot(payload: dict) -> str:
    """Why a writer or the control must keep working, or ''."""
    m = SLOT.search(prompt(payload.get("agent_transcript_path") or ""))
    if not m:
        return ""  # the critic, the analyst, or no SkyOpt agent
    run, worker = Path(m[1]), m[2]
    end = deadline(run)
    if worker != CONTROL:
        end = min(end, float(load(run / "trusted" / "lead.json").get("wind") or "inf"))
    if not live(run) or time.time() >= end or stopped(run, worker):
        return ""
    if spun(run, payload.get("agent_id") or worker):
        (run / "trusted" / "stops" / f"{worker}.released").touch()  # status.py: a dead slot
        return ""
    until = time.strftime("%Y-%m-%d %H:%M", time.localtime(end))
    until += f", {(end - time.time()) / 60:.0f} min away"
    if worker == CONTROL:
        return (
            f"skyopt: your deadline is {until}, and the lead has not told you to stop, so you are "
            "not done: try a structurally different approach on your weakest part, grading each "
            "real attempt."
        )
    brief = run / "workers" / worker / "brief.md"
    reread = f" (re-read {brief} first)" if brief.exists() else ""
    return (
        f"skyopt: your slot runs until {until}; ending your turn does not end it. Keep working "
        f"unless the lead wound you down{reread}."
    )


def idle(run: Path) -> None:
    path = run / "trusted" / "lead.json"
    beat = load(path)
    beat.pop("pid", None)
    tmp = path.with_name(f".{path.name}.hook")
    tmp.write_text(json.dumps(beat))
    os.replace(tmp, path)


def lead(payload: dict) -> str:
    """Why the lead must not end its turn yet, or ''."""
    for run in led(payload):
        left = deadline(run) - time.time()
        if left > 0 and payload.get("session_crons"):
            continue  # a scheduled wake brings the lead back
        if spun(run, str(payload["session_id"])):
            idle(run)  # it stopped twice in a row: keepalive.sh no longer waits on its process
            continue
        if left <= 0:
            return f"skyopt: run {run} is past its deadline: run finalize.py now (SKILL.md Step 4)."
        return (
            f"skyopt: run {run} is live for {left / 3600:.1f}h more and nothing will wake you: "
            "schedule your next wake (15 minutes at most) or sleep in a Bash call (under its "
            "2-minute default timeout, or pass a longer one), then go on with SKILL.md Step 3."
        )
    return ""


def orphaned(run: Path) -> bool:
    beat = load(run / "trusted" / "lead.json")
    stamps = beat.get("ts"), load(run / "run.json").get("start")
    if lead_lives(beat) or time.time() - max(float(s or 0) for s in stamps) < STALE_S:
        return False
    with open(run / "keepalive.lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False  # a keepalive drives the run
    return True


def started(payload: dict) -> str:
    """What a resumed or compacted lead must redo, or which live run nobody drives."""
    source = payload.get("source")
    if source in ("resume", "compact"):
        lost = "; its subagents died with the old process, so re-spawn every live slot"
        return "\n".join(
            f"skyopt: this session leads the run {run}: re-read {KIT}/SKILL.md and re-enter "
            "Step 3 from disk (run.json holds <python>; decisions.md, every decision)"
            f"{lost if source == 'resume' else ''}."
            for run in led(payload)
        )
    return "\n".join(
        f"skyopt: run {run} is live but no lead or keepalive drives it: tell the user that "
        f"`/skyopt resume {run}` resumes it."
        for run in runs(payload)
        if orphaned(run)
    )


EVENTS = {"SessionStart": started, "Stop": lead, "SubagentStop": slot}


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        event = payload["hook_event_name"]
        msg = EVENTS[event](payload)
    except Exception:
        return 0  # a bug here must never trap an agent
    if msg and event == "SessionStart":
        print(msg)  # SessionStart's stdout joins the session's context
    elif msg:
        sys.stderr.write(msg + "\n")  # exit 2 hands this to the agent and keeps it working
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
