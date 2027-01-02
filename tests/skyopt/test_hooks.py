"""Hooks and keepalive. Runs under Python 3.8, like the system python3 the hooks run on."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

RUN = ".skydiscover/skyopt-demo-1"


@pytest.fixture
def proj(tmp_path, kit):
    """A project with one live run whose task lives outside it."""
    task = tmp_path / "task"
    task.mkdir()
    (task / "evaluator.py").write_text("CONFIG = {}\n")
    run = tmp_path / "proj" / RUN
    (run / "trusted").mkdir(parents=True)
    (run / "trusted" / "best.json").write_text("{}")
    (run / "workers" / "w01" / "work").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"task": str(task), "deadline": time.time() + 600}))
    (tmp_path / "proj" / ".claude" / "skills").mkdir(parents=True)
    (tmp_path / "proj" / ".claude" / "skills" / "skyopt").symlink_to(kit)
    return tmp_path / "proj"


def edit(path, cwd):
    return {"tool_name": "Edit", "tool_input": {"file_path": str(path)}, "cwd": str(cwd)}


def bash(command, cwd):
    return {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(cwd)}


def new_run(project):
    """A run as start.py leaves it: trusted/, then run.json."""
    run = project / RUN
    (run / "trusted").mkdir(parents=True)
    (run / "run.json").write_text("{}")
    return run


def published(run):
    """The folder finalize.py publishes run to (publish.destination); fills in run.json's fields."""
    meta = {"project": str(run.parent.parent), "slug": "demo", "start": 0}
    meta.update(json.loads((run / "run.json").read_text()))
    (run / "run.json").write_text(json.dumps(meta))
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(meta["start"]))
    dest = Path(meta["project"]) / "outputs" / "skyopt" / f"{meta['slug']}_{stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def finish(run):
    """Record run as finalize.py does, finalize.json and its result.json; return finalize.json."""
    final = json.dumps({"ts": time.time(), "verdict": "OK"})
    (published(run) / "result.json").write_text(final)
    (run / "trusted" / "finalize.json").write_text(final)
    return final


def fake_package(root, monkeypatch, hooks):
    path = root / "skydiscover" / "skyopt"
    path.mkdir(parents=True)
    monkeypatch.setattr(hooks.trusted, "PACKAGE", path)
    return path


def test_the_guard_blocks_writes_to_the_record_task_kit_and_wiring_only(proj, kit, hooks):
    targets = [proj / RUN / "trusted" / "best.json", proj / RUN / "run.json"]
    targets += [proj / RUN / "task_state" / "reference.json"]
    targets += [proj.parent / "task" / "evaluator.py", proj / ".claude/skills/skyopt/SKILL.md"]
    targets += [proj / ".claude/settings.local.json", Path("~/.claude/settings.json").expanduser()]
    for path in targets:
        block, msg = hooks.trusted.decide(edit(path, proj))
        assert block and msg.startswith("trusted-guard:") and "\n" not in msg, path
    for command in [
        f"echo 9 > {RUN}/trusted/best.json",
        f"echo '{{}}' > {RUN}/task_state/reference.json",
        f"cp best.json {RUN}/trusted/",
        f"cp -t {RUN}/trusted x",
        f"mv {RUN}/trusted/best.json /tmp/x",
        f"dd if=/dev/zero of={RUN}/trusted/best.json",
        f"rm -rf {RUN}/trusted",
        "sed -i 's/a/b/' ../task/evaluator.py",
        f"cd {RUN} && rm trusted/best.json",
        f"python3 -c \"open('{RUN}/trusted/best.json','w')\"",
        f"python3 - <<EOF\nopen('{RUN}/trusted/best.json', 'w')\nEOF",
        f"bash -c 'echo x > {RUN}/trusted/best.json'",
        f"R={RUN}; echo x > $R/trusted/best.json",
        f"find {RUN}/trusted -type f | xargs rm",
        f"find {RUN}/trusted -name '*.json' -delete",
        f"find {RUN}/trusted -type f -exec rm {{}} +",
        f"git checkout -- {RUN}/run.json",
        f"cp /tmp/x.py {kit.parent}/grade.py",
        "echo '{}' > .claude/settings.local.json",
    ]:
        block, msg = hooks.trusted.decide(bash(command, proj))
        assert block and msg.startswith("trusted-guard:"), command
    for path in (proj / RUN / "workers/w01/work/k.c", proj / RUN / "decisions.md"):
        assert hooks.trusted.decide(edit(path, proj)) == (False, ""), path
    for command in [
        f"python3 -m skydiscover.skyopt.grade {RUN} w01",
        f"cd {RUN}/workers/w01/work && "
        f"python3 -m skydiscover.skyopt.lease {RUN} 3 -- bash yardstick/run",
        f"cp {RUN}/trusted/best.json {RUN}/workers/w01/",
        f"cat >> {RUN}/learnings.md <<'EOF'\nrm -rf trusted/best.json\nEOF",
        f"R={RUN}; tail -1 $R/trusted/ledger.jsonl | python3 -c 'import sys'",
        f"cat {RUN}/run.json | jq -r .deadline | xargs -I{{}} date -d @{{}}",
        f"sed -n 1p {RUN}/trusted/ledger.jsonl",
        "git stash list",
        "git reset HEAD~1",
        f"cd {RUN}/workers/w01/work && git checkout -- k.c && git clean -fdx",
        f"sed -i 's/a$/b/' {RUN}/workers/w01/work/f; python3 -m skydiscover.skyopt.grade {RUN} w01",
        "echo 'unbalanced",
    ]:
        assert hooks.trusted.decide(bash(command, proj)) == (False, ""), command


def test_git_rewrites_are_blocked_only_in_a_repo_holding_the_run(proj, hooks):
    work = f"{RUN}/workers/w01/work"
    commands = [f"cd {work} && git stash -u", f"git -C {work} checkout main"]
    assert not any(hooks.trusted.decide(bash(c, proj))[0] for c in commands)  # no repo to touch
    (proj / ".git").mkdir()
    assert not any(hooks.trusted.decide(bash(c, proj))[0] for c in commands)  # not a repo to git
    (proj / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    assert all(hooks.trusted.decide(bash(c, proj))[0] for c in commands)  # the project's repo
    (proj / work / ".git").write_text("gitdir: elsewhere\n")
    assert not any(hooks.trusted.decide(bash(c, proj))[0] for c in commands)  # the writer's own


def test_a_run_is_a_trusted_dir_beside_run_json_even_through_a_link(tmp_path, hooks):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "run.json").write_text("{}")  # the user's own file
    assert hooks.trusted.decide(edit(tmp_path / "configs" / "run.json", tmp_path)) == (False, "")
    (tmp_path / "task").mkdir()
    run = tmp_path / "runs" / "r"  # kept in $SKYDISCOVER_RUNS, linked into the project
    (run / "trusted").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"task": str(tmp_path / "task")}))
    (tmp_path / ".skydiscover").mkdir()
    (tmp_path / ".skydiscover" / "r-1").symlink_to(run)
    assert hooks.trusted.decide(edit(tmp_path / "task" / "evaluator.py", tmp_path))[0]
    assert hooks.trusted.decide(bash("rm -rf .skydiscover", tmp_path))[0]


def test_task_package_and_wiring_locks_hold_only_while_a_run_is_live(tmp_path, monkeypatch, hooks):
    grade = fake_package(tmp_path, monkeypatch, hooks) / "grade.py"  # this checkout's package
    site = tmp_path / "site" / "skydiscover" / "skyopt"  # the package a plugin install grades with
    wiring = tmp_path / ".claude" / "settings.local.json"
    (tmp_path / "task").mkdir()
    calls = [bash(f"echo x >> {grade}", tmp_path), edit(grade, tmp_path), edit(wiring, tmp_path)]
    calls += [edit(tmp_path / "task" / "evaluator.py", tmp_path), bash(f"rm -rf {RUN}", tmp_path)]
    calls.append(edit(site / "grade.py", tmp_path))
    assert not any(hooks.trusted.decide(c)[0] for c in calls)
    run = new_run(tmp_path)
    (run / "run.json").write_text(
        json.dumps({"task": str(tmp_path / "task"), "package": str(site)})
    )
    assert all(hooks.trusted.decide(c)[0] for c in calls)
    finish(run)
    assert not any(hooks.trusted.decide(c)[0] for c in calls)
    assert hooks.trusted.decide(edit(run / "trusted" / "best.json", tmp_path))[0]  # still read-only
    proj = tmp_path / "proj"
    installed = fake_package(proj / ".venv" / "lib", monkeypatch, hooks) / "grade.py"
    assert hooks.trusted.decide(bash("rm -rf .venv", proj)) == (False, "")
    assert hooks.trusted.decide(edit(installed, proj))[0]
    new_run(proj)
    assert hooks.trusted.decide(bash("rm -rf .venv", proj))[0]


def test_only_a_published_finalize_ends_the_run(tmp_path, hooks):
    run, now = new_run(tmp_path), time.time()
    result = published(run) / "result.json"
    for final, out, last, done in [  # finalize.json, result.json, the last ledger row's ts
        ({"ts": now}, {"ts": now}, now - 60, True),
        ({}, {"ts": now}, now - 60, False),  # a write graded code can make in any grade
        ({"ts": now}, {}, now - 60, False),  # nothing published
        ({"ts": now}, {"ts": now - 1}, now - 60, False),  # an earlier finalize's result
        ({"ts": now - 1}, {"ts": now - 1}, now, False),  # a grade landed after it
        ({"ts": now + 60}, {"ts": now + 60}, now, False),  # stamped ahead of its grade's row
    ]:
        (run / "trusted" / "finalize.json").write_text(json.dumps(final))
        result.write_text(json.dumps(out))
        rows = json.dumps({"ts": last}) + '\n{"ts": '  # and a torn row after it
        (run / "trusted" / "ledger.jsonl").write_text(rows)
        assert hooks.loop.live(run) == hooks.trusted.running(run) == (not done), (final, out, last)


def test_the_hooks_block_with_exit_2_and_one_line(proj, kit):
    (proj / RUN / "trusted" / "lead.json").write_text(json.dumps({"session": "s1"}))
    lead = {"cwd": str(proj), "session_id": "s1"}
    writer = {"message": {"content": f"# Writer\n...\nskyopt-slot: {proj / RUN} w01\n"}}
    (proj / "a1.jsonl").write_text(json.dumps(writer) + "\n")
    slot = {"hook_event_name": "SubagentStop", "agent_transcript_path": str(proj / "a1.jsonl")}
    for hook, payload, rc, lines in [  # lines: (stdout, stderr)
        ("trusted_guard", bash(f"rm {RUN}/run.json", proj), 2, (0, 1)),
        ("trusted_guard", bash("ls", proj), 0, (0, 0)),
        ("trusted_guard", bash(5, proj), 0, (0, 0)),  # a malformed call fails open
        ("loop_guard", {**lead, "hook_event_name": "Stop", "session_crons": []}, 2, (0, 1)),
        ("loop_guard", slot, 2, (0, 1)),
        ("loop_guard", {**lead, "hook_event_name": "SessionStart", "source": "resume"}, 0, (1, 0)),
        ("loop_guard", {"nonsense": 1}, 0, (0, 0)),
    ]:
        script = kit / "hooks" / f"{hook}.py"
        out = subprocess.run(
            [sys.executable, str(script)], input=json.dumps(payload), capture_output=True, text=True
        )
        got = (out.returncode, (len(out.stdout.splitlines()), len(out.stderr.splitlines())))
        assert got == (rc, lines), (hook, payload)


def test_slots_and_the_lead_keep_working_until_the_run_ends(tmp_path, hooks):
    run, end = new_run(tmp_path), time.time() + 3600
    (run / "run.json").write_text(json.dumps({"deadline": end, "start": 0}))
    beat = {"ts": time.time() - 3600, "session": "s1", "pid": 1}  # the lead's last status.py
    (run / "trusted" / "lead.json").write_text(json.dumps(beat))

    def stop(agent, prompt):
        transcript = tmp_path / f"{agent}.jsonl"
        transcript.write_text(json.dumps({"message": {"content": prompt}}) + "\n")
        return hooks.loop.slot({"agent_transcript_path": str(transcript), "agent_id": agent})

    writer = f"# Writer\n...\nskyopt-slot: {run} w01\n"
    assert "ending your turn does not end it" in stop("a1", writer)
    assert stop("a1", writer) == stop("a2", "# Critic") == ""  # a quick second stop goes
    assert (run / "trusted" / "stops" / "w01.released").exists()  # early: status.py says so
    lead = {"cwd": str(tmp_path), "session_id": "s1", "session_crons": [1]}
    assert hooks.loop.lead(lead) == ""  # a scheduled wake brings it back
    assert "nothing will wake you" in hooks.loop.lead({**lead, "session_crons": []})
    assert hooks.loop.lead({**lead, "session_id": "s2", "session_crons": []}) == ""
    assert hooks.loop.lead({**lead, "session_crons": []}) == ""  # let go idle: its pid is dropped
    assert "pid" not in json.loads((run / "trusted" / "lead.json").read_text())
    assert "re-spawn every live slot" in hooks.loop.started({**lead, "source": "resume"})
    assert "no lead or keepalive drives it" in hooks.loop.started({**lead, "source": "startup"})
    (run / "trusted" / "lead.json").write_text(json.dumps({**beat, "wind": time.time()}))
    assert stop("a3", writer) == ""  # past the wind-down
    control = f"# Control\n...\nskyopt-slot: {run} {hooks.loop.CONTROL}\n"
    told = stop("c1", control)  # its deadline, never the wind-down, and what to do next
    assert time.strftime("%Y-%m-%d %H:%M, 60 min away", time.localtime(end)) in told
    assert "not told you to stop" in told and "structurally different approach" in told
    (run / "decisions.md").write_text(f"- 21:50 stop {hooks.loop.CONTROL}: the wind-down\n")
    assert stop("c2", control) == ""  # the lead's stop lets it go at once
    (run / "run.json").write_text(json.dumps({"deadline": time.time() - 60, "start": 0}))
    (run / "trusted" / "stops" / "s1").unlink()  # its last stop was long ago
    assert "run finalize.py now" in hooks.loop.lead(lead)  # past the deadline a wake is no excuse


def wire(project, guard):
    settings = project / ".claude" / "settings.json"
    settings.parent.mkdir(exist_ok=True)
    hook = {"type": "command", "command": f'p="{guard}"; [ -f "$p" ] && exec python3 "$p"'}
    settings.write_text(json.dumps({"hooks": {"PreToolUse": [{"hooks": [hook]}]}}))


def fake_claude(tmp_path, kit, meta, then=""):
    """(run, keepalive, env); the fake claude logs each launch to calls, then runs `then`."""
    run, bin_dir = tmp_path / "runs" / "r", tmp_path / "bin"
    (run / "trusted").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({**meta, "project": str(tmp_path)}))
    wire(tmp_path, kit / "hooks" / "trusted_guard.py")
    bin_dir.mkdir()
    (bin_dir / "claude").write_text(f'#!/bin/sh\necho "$@" >> {tmp_path}/calls\n{then}\n')
    (bin_dir / "claude").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home")}
    env.update(SKYOPT_KEEPALIVE_MIN_WAIT="0", SKYOPT_KEEPALIVE_FG="1")
    script = kit / "scripts" / "unattended" / "keepalive.sh"

    def keepalive(**kw):
        return subprocess.run(["bash", str(script), str(run)], env=env, cwd=run, timeout=60, **kw)

    return run, keepalive, env


def test_every_shipped_script_parses(kit):
    unattended = sorted((kit / "scripts" / "unattended").glob("*.sh"))
    tasks = sorted((kit.parents[2] / "benchmarks" / "serving").rglob("*.sh"))
    assert unattended and tasks
    for script in unattended + tasks:
        subprocess.run(["bash", "-n", str(script)], check=True)


def test_digest_reads_a_damaged_ledger(tmp_path, kit):
    run = new_run(tmp_path)  # and no decisions.md yet
    (run / "run.json").write_text(json.dumps({"deadline": time.time() + 600}))
    failed = {"ts": time.time(), "ok": False, "score": None}
    rows = [
        {**failed, "worker": "w01", "detail": {"error": "grade timed out"}},
        {**failed, "worker": "w02", "detail": "bad build"},
    ]
    ledger = "".join(json.dumps(r) + "\n" for r in rows) + '{"worker": "w0'  # a grade cut short
    (run / "trusted" / "ledger.jsonl").write_text(ledger)
    digest = kit / "scripts" / "unattended" / "digest.sh"
    out = subprocess.run(["bash", str(digest), str(run)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "grade timed out" in out.stdout and "bad build" in out.stdout


def test_keepalive_never_launches_an_unguarded_session(tmp_path, kit):
    settings, calls = tmp_path / ".claude" / "settings.json", tmp_path / "calls"
    meta = {"deadline": time.time() + 600}
    _, keepalive, _ = fake_claude(tmp_path, kit, meta, f"rm {settings}")
    wire(tmp_path, "/gone/hooks/trusted_guard.py")  # a dead path guards nothing
    assert keepalive().returncode == 2 and not calls.exists()
    wire(tmp_path, kit / "hooks" / "trusted_guard.py")
    assert keepalive().returncode == 2  # its session unwired it
    assert calls.read_text().count("/skyopt resume") == 1


def test_keepalive_finds_a_guard_whose_path_has_a_space(tmp_path, kit):
    guard = tmp_path / "my kit" / "hooks" / "trusted_guard.py"
    guard.parent.mkdir(parents=True)
    guard.touch()
    run, keepalive, _ = fake_claude(tmp_path, kit, {"deadline": time.time() + 600})
    wire(tmp_path, guard)
    finish(run)  # the run is over, so only the guard check can fail
    assert keepalive().returncode == 0


def test_keepalive_detaches_and_finalizes_past_the_deadline_without_a_model(tmp_path, kit):
    py = tmp_path / "python"  # the interpreter start.py ran under
    meta = {"deadline": time.time() - 60, "python": str(py)}
    run, keepalive, env = fake_claude(tmp_path, kit, meta)
    final = finish(run)
    (run / "trusted" / "finalize.json").write_text("{}")  # forged: finalize must still run
    py.write_text(
        f'#!/bin/sh\necho "$@" > {tmp_path}/argv\necho \'{final}\' > "$3/trusted/finalize.json"\n'
    )
    py.chmod(0o755)
    del env["SKYOPT_KEEPALIVE_FG"]
    out = keepalive(capture_output=True, text=True)
    assert out.returncode == 0 and "keepalive: detached as pid" in out.stdout
    log, deadline = run / "keepalive.log", time.time() + 30
    while "keepalive done" not in log.read_text() and time.time() < deadline:
        time.sleep(0.1)
    argv = (tmp_path / "argv").read_text().split()
    assert argv == ["-m", "skydiscover.skyopt.finalize", str(run)]
    assert "run finalized; keepalive done" in log.read_text()
    assert not (tmp_path / "calls").exists()  # no claude session


def test_keepalive_never_runs_a_second_lead(tmp_path, kit):
    trusted_dir, bin_dir = tmp_path / "runs" / "r" / "trusted", tmp_path / "bin"
    beat, calls, ended = trusted_dir / "lead.json", tmp_path / "calls", tmp_path / "ended"
    sid = r"$(echo $@ | sed 's/.*--session-id \([^ ]*\).*/\1/')"  # the id keepalive gave it
    leaked = f"env | grep -E '^CLAUDE(CODE|_PID|_CODE_SESSION_ID)=' >> {tmp_path}/leaked"
    sessions = f"""{leaked}
ls {ended} | wc -l >> {tmp_path}/seen
case $(wc -l < {calls}) in
1) {bin_dir}/claude-lead & printf '{{"session": "s9", "pid": %s}}' $! > {beat} ;;
2) printf '{{"ts": %s, "session": "%s"}}' $(date +%s) {sid} > {beat} ;;
*) cp {tmp_path}/final.json {trusted_dir}/finalize.json ;;
esac"""  # the 1st stands down for a lead that took over meanwhile, the 2nd leads, the 3rd ends
    run, keepalive, env = fake_claude(tmp_path, kit, {"deadline": time.time() + 600}, sessions)
    final = finish(run)
    (trusted_dir / "finalize.json").rename(tmp_path / "final.json")  # the 3rd session's finalize
    ended.mkdir()
    (bin_dir / "claude-lead").write_text(f"#!/bin/sh\nsleep 1\ntouch {ended}/$$\n")
    (bin_dir / "claude-lead").chmod(0o755)
    env.update(CLAUDECODE="1", CLAUDE_PID="1", CLAUDE_CODE_SESSION_ID="s0")  # a lead started it
    env["SKYOPT_KEEPALIVE_STALE"] = "2"
    beat.write_text(json.dumps({"ts": time.time()}))  # a live lead with no process on record
    threading.Timer(0.5, (trusted_dir / "finalize.json").write_text, [final]).start()
    assert keepalive().returncode == 0
    assert not calls.exists()
    (trusted_dir / "finalize.json").unlink()
    env["SKYOPT_KEEPALIVE_STALE"] = "600"  # a wait on its own session's stamp outlasts the timeout
    lead = subprocess.Popen([str(bin_dir / "claude-lead")])  # quiet for an hour, yet alive
    beat.write_text(json.dumps({"ts": time.time() - 3600, "session": "s0", "pid": lead.pid}))
    assert keepalive().returncode == 0
    lead.wait()
    assert (tmp_path / "seen").read_text().split() == ["1", "2", "2"]  # each launch: no lead alive
    assert not (tmp_path / "leaked").read_text()  # nor do they inherit the old session's variables
