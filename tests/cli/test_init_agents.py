"""skydiscover init wires the coding agents it finds; with none found it says so and touches nothing."""

from __future__ import annotations

import json
import shutil

import pytest

import skydiscover.main as entry
from skydiscover.skyopt.core import install


def test_detect_agents_follows_path(monkeypatch):
    present = {"claude", "codex"}
    monkeypatch.setattr(entry.shutil, "which", lambda b: f"/bin/{b}" if b in present else None)
    assert entry.detect_agents() == ["claude", "codex"]


def test_detect_agents_accepts_any_cursor_binary(monkeypatch):
    monkeypatch.setattr(entry.shutil, "which", lambda b: "/bin/agent" if b == "agent" else None)
    assert entry.detect_agents() == ["cursor"]


def test_auto_with_no_agents_exits_2_and_creates_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(entry.shutil, "which", lambda b: None)
    target = tmp_path / "proj"
    assert entry.main(["init", "--path", str(target)]) == 2
    assert not target.exists()
    assert "--agent claude|cursor|codex|pi" in capsys.readouterr().err


def test_auto_wires_each_detected_agent(monkeypatch, tmp_path):
    monkeypatch.setattr(
        entry.shutil, "which", lambda b: "/bin/x" if b in ("claude", "pi") else None
    )
    wired = []
    monkeypatch.setattr(entry, "_wire", lambda agent, project, no_hook: wired.append(agent))
    assert entry.main(["init", "--path", str(tmp_path / "p")]) == 0
    assert wired == ["claude", "pi"]
    assert (tmp_path / "p" / ".skydiscover").is_dir()


def test_explicit_agent_ignores_path(monkeypatch, tmp_path):
    monkeypatch.setattr(entry.shutil, "which", lambda b: None)
    wired = []
    monkeypatch.setattr(entry, "_wire", lambda agent, project, no_hook: wired.append(agent))
    assert entry.main(["init", "--agent", "codex", "--path", str(tmp_path)]) == 0
    assert wired == ["codex"]


def test_init_links_the_skyopt_kit_into_claude_code_only(monkeypatch, tmp_path):
    monkeypatch.setattr(entry, "_wire", lambda agent, project, no_hook: None)
    kit = install.KIT
    link = tmp_path / ".claude" / "skills" / "skyopt"
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path)  # an older skyopt link is replaced, not refused
    assert entry.main(["init", "--agent", "all", "--path", str(tmp_path)]) == 0
    assert link.is_symlink() and link.resolve() == kit.resolve()
    others = (".cursor/skills/skyopt", ".agents/skills/skyopt", ".pi/extensions/skyopt-hooks.ts")
    assert not any((tmp_path / p).exists() for p in others)
    claude = (tmp_path / ".claude" / "settings.local.json").read_text()
    for hook in ("trusted_guard.py", "loop_guard.py"):
        assert f"{kit}/hooks/{hook}" in claude and (kit / "hooks" / hook).is_file()
    assert "CLAUDE_PLUGIN_ROOT" not in claude


def test_init_reaches_a_kit_inside_the_project_through_the_project_dir(monkeypatch, tmp_path):
    kit = tmp_path / ".venv" / "skyopt" / "workflow"
    (kit / "hooks").mkdir(parents=True)
    shutil.copy(install.KIT / "hooks" / "hooks.json", kit / "hooks")
    monkeypatch.setattr(install, "KIT", kit)
    install.hook(tmp_path)
    cfg = json.loads((tmp_path / ".claude" / "settings.local.json").read_text())
    command = cfg["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    assert '"$CLAUDE_PROJECT_DIR/.venv/skyopt/workflow/hooks/trusted_guard.py"' in command
    assert f'"{kit}/hooks/trusted_guard.py"' in command  # the fallback


def test_init_twice_wires_each_skysynth_and_skyopt_guard_once(tmp_path):
    settings = tmp_path / ".claude" / "settings.local.json"
    settings.parent.mkdir(parents=True)
    user = {"matcher": "Bash", "hooks": [{"type": "command", "command": "mine.sh"}]}
    stale = {"matcher": "Bash", "hooks": [{"type": "command", "command": "/old/trusted_guard.py"}]}
    settings.write_text(json.dumps({"env": {"A": "1"}, "hooks": {"PreToolUse": [user, stale]}}))
    for _ in range(2):
        assert entry.main(["init", "--agent", "claude", "--path", str(tmp_path)]) == 0
    cfg = json.loads(settings.read_text())
    hooks = cfg["hooks"]
    assert cfg["env"] == {"A": "1"} and hooks["PreToolUse"][0] == user  # the user's own stay
    guard = next(h for h in hooks["PreToolUse"] if "trusted_guard" in json.dumps(h))
    assert "Bash" in guard["matcher"] and "/old/" not in json.dumps(hooks)
    guards = {
        "TaskCompleted": ["delivery_check.sh"],
        "PreToolUse": ["clone_reuse_guard.py", "framework_edit_guard.py", "trusted_guard.py"],
        "SubagentStop": ["loop_guard.py"],
        "Stop": ["loop_guard.py"],
        "SessionStart": ["loop_guard.py"],
    }
    for event, scripts in guards.items():
        for script in scripts:
            assert json.dumps(hooks[event]).count(f"/{script}") == 1, (event, script)


def test_init_no_hook_wires_no_skyopt_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(entry, "_wire", lambda agent, project, no_hook: None)
    assert entry.main(["init", "--agent", "all", "--no-hook", "--path", str(tmp_path)]) == 0
    assert not (tmp_path / ".claude" / "settings.local.json").exists()


def test_init_never_replaces_a_real_skyopt_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(entry, "_wire", lambda agent, project, no_hook: None)
    (tmp_path / ".claude" / "skills" / "skyopt").mkdir(parents=True)
    with pytest.raises(SystemExit, match="not a skyopt link"):
        entry.main(["init", "--agent", "claude", "--path", str(tmp_path)])
