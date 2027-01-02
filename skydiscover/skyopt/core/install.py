"""What skydiscover init does for /skyopt in Claude Code: link the skill, wire its hooks."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

KIT = Path(__file__).absolute().parent.parent / "workflow"
SKILL = ".claude/skills/skyopt"
SETTINGS = ".claude/settings.local.json"
ROOT = "${CLAUDE_PLUGIN_ROOT}"


def link(project: Path) -> None:
    path = project / SKILL
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        raise SystemExit(f"skydiscover init: {path} exists and is not a skyopt link; move it aside")
    path.symlink_to(KIT, target_is_directory=True)


def pinned(command: str, project: Path) -> str:
    """The command pinned to the kit; an in-project kit goes via $CLAUDE_PROJECT_DIR first."""
    out = command.replace(ROOT, str(KIT))
    if not KIT.is_relative_to(project):
        return out
    head, tail = command.split("; ", 1)
    moved = head.replace(ROOT, f"$CLAUDE_PROJECT_DIR/{KIT.relative_to(project)}")
    return f'{moved}; [ -f "$p" ] || {out.split("; ", 1)[0]}; {tail}'


def hook(project: Path) -> None:
    """Merge the kit's guards into the project's settings, replacing each guard's earlier entry."""
    path = project / SETTINGS
    shipped = json.loads((KIT / "hooks" / "hooks.json").read_text())["hooks"]
    for entries in shipped.values():
        for entry in entries:
            for h in entry["hooks"]:
                h["command"] = pinned(h["command"], project)
    try:
        cfg = json.loads(path.read_text())
    except (OSError, ValueError):
        cfg = {}
    cfg = cfg if isinstance(cfg, dict) else {}
    for event, entries in shipped.items():
        mine = cfg.setdefault("hooks", {}).setdefault(event, [])
        for entry in entries:
            script = re.findall(r"hooks/(\w+\.py)", json.dumps(entry))[0]
            old = next((i for i, e in enumerate(mine) if script in json.dumps(e)), None)
            if old is None:
                mine.append(entry)
            else:
                mine[old] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    os.replace(tmp, path)


def wire(project: Path, no_hook: bool) -> None:
    link(project)
    if not no_hook:
        hook(project)
