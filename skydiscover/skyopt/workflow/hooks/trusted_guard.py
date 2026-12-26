#!/usr/bin/env python3
"""PreToolUse guard: agents may not write a run's trusted record, task, hook wiring, or package."""

from __future__ import annotations

import glob
import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))  # loop_guard.py, beside this file
from loop_guard import finalized

EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
WRITERS = {"cp", "mv", "rm", "tee", "truncate", "install", "ln", "rsync", "unlink", "shred"}
WRITERS |= {"touch", "mkdir", "rmdir", "chmod", "chown", "patch"}
COPIERS = {"cp", "mv", "install", "ln", "rsync"}  # the last operand is the destination
XARGS_WRITERS = WRITERS | {"dd", "git", "sed"}  # may write the paths xargs feeds
FIND_EXECS = {"-exec", "-execdir", "-ok", "-okdir"}
INTO = re.compile(r"--target-directory(?:=(.+))?|-[A-Za-z]*t(.*)")  # cp/mv/install/ln -t DIR
SED_SCRIPT = re.compile(r"-[^-]*[ef]|--expression|--file")  # its next word is sed's script
GIT_WRITES = {"checkout", "restore", "apply", "reset", "stash", "clean"}
GIT_STASH_READS = {"list", "show"}
LEADERS = {"sudo", "env", "command", "nohup", "exec", "time", "timeout", "nice", "setsid", "stdbuf"}
LEADERS |= {"taskset", "numactl"}
LEADERS |= {"if", "then", "elif", "else", "while", "until", "do", "!", "{"}
LEADER_ARG = re.compile(r"-.*|[\d.,-]+[smhd]?|0x[\da-fA-F]+")  # a leader's flag, duration, or CPUs
# This hook's own package; each live run's run.json also names the package that grades it.
PACKAGE = Path(__file__).resolve().parents[2]
WIRING = (".claude/settings.json", ".claude/settings.local.json")
USER_WIRING = "~/.claude/settings.json"
SHELL = re.compile(r"(ba|da|z|k|fi)?sh")
INTERPRETER = re.compile(r"python[\d.]*|perl|ruby|node")
INLINE_FLAG = re.compile(r"-\w*[ceEp]|--eval|--print")
PATHISH = re.compile(r"[^\s'\"`;&|<>(){},=]+")
NAMES_TRUSTED = re.compile(r"\btrusted\b|\brun\.json\b|\btask_state\b")
ASSIGN = re.compile(r"([A-Za-z_]\w*)=(.*)", re.S)
VAR = re.compile(r"\$\{?([A-Za-z_]\w*)\}?")
SUBST = re.compile(r"\b([A-Za-z_]\w*)=\"?\$\(([^()]*)\)")  # NAME=$(cmd)
BACKTICK = re.compile(r"`([^`]*)`")
# A compound command, like a ( ) or { } group, is one stage of a pipeline.
OPENS = {"{", "for", "while", "until", "if", "case", "select"}
CLOSES = {"}", "done", "fi", "esac"}
# A heredoc body becomes one word: never parsed as commands, still read as code.
HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_]\w*)\1([^\n]*)\n(.*?)^\s*\2\s*$", re.S | re.M)
WORDCHARS = "$#%@:,+^!{}[]~-./*?="


def inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def meta(run: Path) -> dict:
    try:
        data = json.loads((run / "run.json").read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def project(run: Path) -> Path:
    recorded = meta(run).get("project")
    if recorded:
        return Path(str(recorded))
    return run.parent.parent if run.parent.name == ".skydiscover" else run


def task_dir(run: Path) -> Path | None:
    task = meta(run).get("task")
    if not task:
        return None
    path = Path(str(task)).expanduser()
    return (path if path.is_absolute() else project(run) / path).resolve()


def find_runs(cwd: Path, targets: list[Path]) -> dict[Path, Path | None]:
    bases = {cwd, *targets}
    found: list[str] = []
    for a in {a for base in bases for a in [base, *base.parents]}:
        found += glob.glob(os.path.join(glob.escape(str(a)), "run.json"))
        found += glob.glob(os.path.join(glob.escape(str(a)), ".skydiscover", "*", "run.json"))
    for base in bases:
        found += glob.glob(os.path.join(glob.escape(str(base)), "*", "run.json"))
    # a run.json without trusted/ beside it is the user's own
    dirs = {Path(f).parent for f in found if Path(f).with_name("trusted").is_dir()}
    runs = {d.resolve() for d in dirs} | {d for d in dirs if d.is_symlink()}  # guard a link too
    return {run: task_dir(run) for run in runs}


def running(run: Path) -> bool:
    return not finalized(run)


def any_running(runs: dict[Path, Path | None]) -> bool:
    return any(map(running, runs))


def wiring(runs: dict[Path, Path | None]) -> list[Path]:
    homes = {project(run) for run in runs if running(run)}
    paths = [h / w for h in homes for w in WIRING]
    user = [Path(os.path.expanduser(USER_WIRING))] if homes else []
    return [p.resolve() for p in paths + user]


def reason(
    target: Path,
    runs: dict[Path, Path | None],
    packages: list[Path],
    wired: list[Path],
    whole: bool = True,
) -> str:
    """Why target is off limits, or ''; whole=False ignores what target only contains."""
    for run in runs:
        if whole and running(run) and inside(run, target):
            return f"{target} holds the run {run.name} and its trusted record"
        if any(inside(target, run / n) for n in ("trusted", "run.json", "task_state")):
            return f"{target} is part of the trusted record of run {run.name}"
    if any(inside(target, run) for run in runs):
        return ""  # the rest of a run is the agents' workspace
    for run, task in runs.items():
        if task and running(run) and (inside(target, task) or (whole and inside(task, target))):
            return f"{target} is in the task directory of run {run.name}"
    live = ", ".join(sorted({run.name for run in runs if running(run)}))
    if any(inside(target, w) or (whole and inside(w, target)) for w in wired):
        return f"{target} loads the SkyOpt guards for live run {live}"
    if any(
        inside(target, p) or (whole and inside(p, target) and any_running(runs)) for p in packages
    ):
        graded = f"live run {live}" if live else "the runs"
        return f"{target} is part of the SkyOpt package that grades {graded}"
    return ""


def subst(word: str, env: dict[str, str]) -> str:
    return VAR.sub(lambda m: env.get(m.group(1), os.environ.get(m.group(1), m.group(0))), word)


def assigns(seg: list[str], env: dict[str, str]) -> bool:
    """Record a bare NAME=value (or export NAME=value) segment in env; True when it is one."""
    words = seg[1:] if seg[:1] == ["export"] else seg
    pairs = [ASSIGN.fullmatch(w) for w in words]
    if not words or not all(pairs):
        return False
    for m in filter(None, pairs):
        value = subst(m.group(2), env)
        env.pop(m.group(1), None)
        if "$" not in value:
            env[m.group(1)] = value
    return True


def expand(word: str, cwd: Path) -> list[Path]:
    word = os.path.expandvars(os.path.expanduser(word))
    matches = glob.glob(str(cwd / word)) if any(c in word for c in "*?[") else []
    return [Path(m).resolve() for m in matches] or [(cwd / word).resolve()]


def unresolved_trusted(word: str) -> bool:
    word = os.path.expandvars(word)
    parts = Path(word).parts
    return "$" in word and ("trusted" in parts or parts[-1:] == ("run.json",))


def segments(command: str) -> list[tuple[list[str], bool]] | None:
    """Split a command line into (words, fed by the pipeline before it); None when it won't lex."""
    command = HEREDOC.sub(lambda m: f"<< {shlex.quote(m.group(4))}{m.group(3)}", command)
    command = BACKTICK.sub(r"$(\1)", command)  # so NAME=`cmd` reads as unknown, not empty
    lex = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()")
    lex.whitespace = " \t\r"  # a newline separates commands: it stays a token
    lex.commenters = ""
    lex.wordchars += WORDCHARS
    try:
        toks = list(lex)
    except ValueError:
        return None
    out: list[tuple[list[str], bool]] = []
    words: list[str] = []
    piped, depth = False, 0
    for tok in toks:
        if tok in ("\n", "`") or (tok and set(tok) <= set(";&|()")):
            if words:
                out.append((words, piped))
                depth = max(0, depth + (words[0] in OPENS) - (words[0] in CLOSES))
                words, piped = [], True
            depth = max(0, depth - tok.count(")"))
            if not depth and tok.strip("()") not in ("", "|", "|&"):  # a list ends the pipeline
                piped = False
            depth += tok.count("(")
        else:
            words.append(tok)
    return out + [(words, piped)] if words else out


def parse(seg: list[str]) -> tuple[list[str], list[str]]:
    """(the words less assignments, keywords, and wrappers; the redirect targets)."""
    words: list[str] = []
    targets: list[str] = []
    i = 0
    while i < len(seg):
        tok, nxt = seg[i], seg[i + 1] if i + 1 < len(seg) else ""
        if tok and set(tok) <= set("<>&|"):
            if ">" in tok and nxt and not (tok.endswith("&") and (nxt.isdigit() or nxt == "-")):
                targets.append(nxt)
            i += 2
            continue
        words.append(tok)
        i += 1
    while words and (re.match(r"^[A-Za-z_]\w*=", words[0]) or words[0] in LEADERS):
        if words.pop(0) in LEADERS:
            while words and LEADER_ARG.fullmatch(words[0]):
                words.pop(0)
    return words, targets


def operands_of(cmd: str, args: list[str]) -> list[str]:
    """The non-option words, with a cp, mv, install, or ln -t DIR moved last."""
    for i, a in enumerate(args if cmd in COPIERS - {"rsync"} else []):  # rsync's -t keeps times
        m = INTO.fullmatch(a)
        if m:
            attached = m.group(1) or m.group(2)
            into = attached or (args[i + 1] if i + 1 < len(args) else "")
            rest = args[:i] + args[i + (1 if attached else 2) :]
            return [r for r in rest if not r.startswith("-")] + [into]
    return [a for a in args if not a.startswith("-")]


def sed_files(args: list[str]) -> list[str]:
    """The files a sed -i edits: its operands less its script."""
    files: list[str] = []
    in_place = scripted = skip = False
    for a in args:
        if skip:
            skip = False
            continue
        short = a.startswith("-") and not a.startswith("--")
        in_place |= a.startswith("--in-place") or (short and "i" in a)
        if SED_SCRIPT.fullmatch(a):
            scripted = skip = True
        elif a.startswith(("--expression=", "--file=")):
            scripted = True
        elif not a.startswith("-"):
            files.append(a)
    return (files if scripted else files[1:]) if in_place else []


def work_tree(path: Path) -> Path:
    repos = (
        p for p in (path, *path.parents) if (p / ".git" / "HEAD").exists() or (p / ".git").is_file()
    )
    return next(repos, path)


def git_writes(args: list[str], cwd: Path) -> list[str]:
    base = cwd
    while args and args[0].startswith("-"):
        if args[0] == "-C" and len(args) > 1:
            base = expand(args[1], base)[0]
        args = args[2:] if args[0] in ("-C", "-c") else args[1:]
    sub, rest = (args[0], args[1:]) if args else ("", [])
    if sub not in GIT_WRITES or (sub == "stash" and rest[:1] and rest[0] in GIT_STASH_READS):
        return []
    if sub == "reset" and not {"--hard", "--merge", "--keep"} & set(rest):
        return []
    if "--" in rest:
        paths = rest[rest.index("--") + 1 :]
    else:  # an operand that names no file is a branch, a commit, or a patch
        paths = [a for a in rest if not a.startswith("-") and (base / a).exists()]
    if sub == "apply" or not paths:  # apply and clean stay under base; the rest span the tree
        return [str(base if sub in ("apply", "clean") else work_tree(base))]
    return [str(base / p) for p in paths]


def writes(seg: list[str], cwd: Path) -> list[str]:
    words, targets = parse(seg)
    if not words:
        return targets
    cmd, args = os.path.basename(words[0]), words[1:]
    if cmd == "dd":
        return targets + [a[3:] for a in args if a.startswith("of=")]
    if cmd == "git":
        return targets + git_writes(args, cwd)
    if cmd == "sed":
        return targets + sed_files(args)
    if cmd == "find":  # -delete, or -exec rm and the like, writes the paths it starts from
        execs = [args[i + 1] for i, a in enumerate(args[:-1]) if a in FIND_EXECS]
        if "-delete" in args or any(os.path.basename(e) in XARGS_WRITERS for e in execs):
            roots = []
            for a in args:
                if a.startswith(("-", "(", "!")):
                    break
                roots.append(a)
            return targets + roots
        return targets
    operands = operands_of(cmd, args)
    if cmd in COPIERS and len(operands) >= 2:
        dest = expand(operands[-1], cwd)[0]
        if dest.is_dir():
            targets += [str(dest / Path(src).name) for src in operands[:-1]]
        targets.append(operands[-1])
        if cmd == "mv":
            targets += operands[:-1]
        return targets
    return targets + (operands if cmd in WRITERS else [])


def inline(seg: list[str], env: dict[str, str]) -> tuple[str | None, str]:
    """(what a nested shell -c or eval runs, where unreadable code comes from: arg, stdin, '')."""
    words, _ = parse(seg)
    if words:
        head = subst(words[0], env).split()
        if len(head) != 1 or "$" in head[0]:  # a program the hook cannot name
            return None, "arg"
        words[0] = head[0]
    for i, word in enumerate(words):
        name, rest = os.path.basename(word), words[i + 1 :]
        operands = [a for a in rest if not a.startswith("-")]
        if name == "xargs":  # what it runs takes its operands from stdin
            ran = [os.path.basename(a) for a in rest]
            code = any(SHELL.fullmatch(r) or INTERPRETER.fullmatch(r) or "$" in r for r in ran)
            return None, "stdin" if code or XARGS_WRITERS & set(ran) else ""
        if name == "eval":
            return " ".join(rest), ""
        if SHELL.fullmatch(name):
            if operands and any(re.fullmatch(r"-\w*c\w*", a) for a in rest):
                return operands[0], ""
            return None, "" if operands else "stdin"
        if INTERPRETER.fullmatch(name):
            if any(INLINE_FLAG.fullmatch(a) for a in rest):
                return None, "arg"
            return None, "stdin" if not operands or "-" in rest else ""
    return None, ""


Code = List[Tuple[str, Path]]  # opaque code and the directory it runs in


def bash_targets(
    command: str, cwd: Path, env: dict[str, str] | None = None
) -> tuple[list[Path], str, Code]:
    """(paths the command writes, a reason when a word names trusted/ unexpandably, opaque code)."""
    segs = segments(command)
    if segs is None:
        return [], "", [(command, cwd)]
    env = {} if env is None else env
    defs = dict(SUBST.findall(command))
    paths: list[Path] = []
    opaque: Code = []
    pipe: list[str] = []  # this command's words and those piped into it
    for raw, piped in segs:
        if assigns(raw, env):
            continue
        seg = [subst(w, env) for w in raw]
        pipe = pipe + seg if piped else seg
        if seg[0] == "for" and seg[2:3] == ["in"]:
            defs[seg[1]] = " ".join(seg[3:])
            continue
        if seg[0] == "cd" and len(seg) > 1 and seg[1] != "-":
            cwd = expand(seg[1], cwd)[0]
            continue
        nested, code = inline(raw, env)  # raw: a nested shell expands its own variables
        if nested is not None:
            sub, why, more = bash_targets(nested, cwd, env)
            if why:
                return [], why, []
            paths, opaque = paths + sub, opaque + more
        code = code or inline(seg, env)[1]
        if code:  # stdin code comes down the pipe; inline code is this command
            opaque.append((" ".join(pipe if code == "stdin" else seg), cwd))
        for word in writes(seg, cwd):
            if unresolved_trusted(word):
                return [], f"{word} names a run's trusted record", []
            if "$" in word:  # a target it cannot expand: scan its $(...) source, else everything
                opaque += [(defs.get(v, command), cwd) for v in VAR.findall(word) or [""]]
            paths += expand(word, cwd)
    return paths, "", opaque


def named(code: str, cwd: Path) -> list[Path]:
    return [cwd] + [p for word in PATHISH.findall(code) if "/" in word for p in expand(word, cwd)]


def decide(payload: dict) -> tuple[bool, str]:
    """(block?, one-line reason)."""
    tool = payload.get("tool_name")
    tool_input = payload.get("tool_input") or {}
    cwd = Path(payload.get("cwd") or os.getcwd()).resolve()
    opaque: Code = []
    if tool in EDIT_TOOLS:
        raw = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
        if not raw:
            return False, ""
        targets = [(cwd / Path(raw).expanduser()).resolve()]
    elif tool == "Bash":
        command = tool_input.get("command") or ""
        targets, why, opaque = bash_targets(command, cwd)
        if why:
            return True, f"trusted-guard: {why}; only the SkyOpt scripts write it."
    else:
        return False, ""
    loose = [p for code, at in opaque for p in named(code, at)]
    runs = find_runs(cwd, targets + loose)
    # SkyDiscover's own checkout may edit its package, but not while one of its runs is live.
    packages = [] if inside(cwd, PACKAGE.parents[1]) and not any_running(runs) else [PACKAGE]
    packages += [
        Path(str(meta(r)["package"])).resolve()
        for r in runs
        if running(r) and meta(r).get("package")
    ]
    wired = wiring(runs)
    why = next(filter(None, (reason(t, runs, packages, wired) for t in targets)), "")
    if why:
        return True, (
            f"trusted-guard: {why}; agents may not change it. Write in your workers/<id>/ "
            "directory and record results with the SkyOpt scripts (grade.py, finalize.py)."
        )
    why = next(filter(None, (reason(t, runs, packages, wired, whole=False) for t in loose)), "")
    if not why and runs and any(NAMES_TRUSTED.search(code) for code, _ in opaque):
        why = "the command names a run's trusted record"
    if why:
        return True, (
            f"trusted-guard: {why}, and code the hook cannot parse (python -c, a heredoc, an open "
            "quote, xargs into a writer) names it or runs in it, so it counts as a write; run "
            "such code from outside it, and read the record with cat or jq, or pipe it in "
            "(cat <file> | python3 -c ...)."
        )
    return False, ""


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            return 0
    except Exception:
        return 0
    try:
        block, msg = decide(payload)
    except Exception:
        return 0  # a bug in the guard must never block a tool call
    if block:
        sys.stderr.write(msg + "\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
