"""The result folder outputs/skyopt/<slug>_<timestamp>/: result.json, best/, and its diffs."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from . import ledger, snapshot


def destination(meta: dict) -> Path:
    """<project>/outputs/skyopt/<slug>_<run start>: a rerun of finalize rewrites the same folder."""
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(meta["start"]))
    return Path(meta["project"]) / "outputs" / "skyopt" / f"{meta['slug']}_{stamp}"


def publish(
    run: Path, meta: dict, cfg: dict, final: dict, reported: dict | None, pick: dict | None
) -> Path:
    """Write the result folder: result.json, best/ with its diffs, and the run's logs; return it."""
    dest = destination(meta)
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    ledger.write_json(dest / "result.json", {"task": meta["task"], "run": str(run), **final})
    seed = run / "trusted" / snapshot.SEED_TREE
    if reported:
        tree = reported["path"]
        snapshot.copy(tree, dest / "best", cfg)  # state only: no task data, no yardstick
        shutil.rmtree(dest / "best" / snapshot.YARDSTICK, ignore_errors=True)
        (dest / "patch.diff").write_text(snapshot.diff(seed, tree, cfg))
        for name, under in (cfg.get("diffs") or {}).items():  # e.g. one per repository
            (dest / name).write_text(snapshot.diff(seed, tree, cfg, under))
    if pick and pick["path"] != (reported or {}).get("path"):  # FLOOR or VOID: to debug the run
        (dest / "candidate.diff").write_text(snapshot.diff(seed, pick["path"], cfg))
    files = {
        "ledger.jsonl": run / "trusted" / "ledger.jsonl",
        "decisions.md": run / "decisions.md",
        "learnings.md": run / "learnings.md",
    }
    notes = sorted((run / "workers").glob("*/notes.md"))
    files.update({f"notes/{p.parent.name}.md": p for p in notes})
    for name, src in files.items():
        if src.is_file() and not src.is_symlink():
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest / name)
    return dest


def public(c: dict | None) -> dict | None:
    """A record for result.json, without its path and input signatures."""
    return c and {k: v for k, v in c.items() if k not in ("path", "sigs")}
