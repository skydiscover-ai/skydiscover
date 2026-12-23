"""The yardstick instrument: `run`, the files it uses, and its reading of a state."""

from __future__ import annotations

import ast
import contextlib
import os
import re
import tempfile
from pathlib import Path

from . import snapshot, stats
from .proc import child, tail

CODE_EXTS = tuple(
    ".py .sh .bash .c .cc .cpp .cu .cuh .h .hpp .inl .inc .hip .cl .ptx .s .asm .rs .go .js .ts "
    ".jl .r .pl .rb .lua .mk .cmake".split()
)
BUILD_NAMES = ("Makefile", "makefile", "GNUmakefile", "CMakeLists.txt")
BUILD_EXTS = (".mk", ".cmake")
PROSE_EXTS = (".md", ".rst", ".log")  # prose and logs never configure a measurement
WORD = "A-Za-z0-9_"  # a name ends where none of these follows
TIMEOUT = 180  # seconds per reading: a yardstick is fast by design
STDERR_TAIL = 300  # bytes of stderr a failed reading keeps: their last line names the crash
NO_RUN = "no yardstick/run"
# A reading: run's last `score=<float>`, its `case=<name> value=<float>` lines; `ok=false` voids it
FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
SCORE = re.compile(rf"\bscore=({FLOAT})")
OK = re.compile(r"\bok=(true|false)", re.I)
CASE = re.compile(rf"\bcase=(\S+)\s+value=({FLOAT})")


def ext(name: str) -> str:
    return os.path.splitext(name)[1].lower()


def is_code(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return rel == "run" or name in BUILD_NAMES or ext(name) in CODE_EXTS


def mentioned(name: str, text: str) -> bool:
    """`name` as a whole token: bench.py in ./bench.py, never in workbench.py or bench.pyc."""
    return re.search(f"(?<![{WORD}])" + re.escape(name) + f"(?![{WORD}])", text) is not None


def dir_mentioned(path: str, text: str) -> bool:
    """A directory named whole (`-m pkg`, `cd pkg`), not as a file's prefix or an attribute."""
    pattern = f"(?<![{WORD}.])" + re.escape(path) + f"/?(?![{WORD}./])"
    return re.search(pattern, text) is not None


def only_written(name: str, text: str) -> bool:
    """Every line naming data file `name` writes it: an output such as last.json, not a config."""
    n = re.escape(name)
    path_write = n + r"[\"']?\s*\)*\s*\.(?:write_(?:text|bytes)\(|open\(\s*[\"'][wa])"
    redirect = r"(?:>>?|\btee(?:\s+-a)?)\s*[\"']?[^\s\"']*" + n
    mode = r",\s*(?:mode\s*=\s*)?[\"'][wa][bt]?\+?[\"']"

    def writes(line: str) -> bool:
        opens = re.findall(r"open\(((?:[^()]|\([^()]*\))*)\)", line)
        if re.search(path_write, line) or re.search(redirect, line):
            return True
        return any(mentioned(name, a) and re.search(mode, a) for a in opens)

    lines = [line for line in text.splitlines() if mentioned(name, line)]
    return bool(lines) and all(map(writes, lines))


def imports(rel: str, text: str) -> set[str]:
    """The dotted modules a yardstick .py imports, from the yardstick root and from its own dir."""
    out: set[str] = set()
    pkg = rel.split("/")[:-1]
    with contextlib.suppress(SyntaxError, ValueError, RecursionError):
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                out |= {m for a in node.names for m in (a.name, ".".join([*pkg, a.name]))}
            elif isinstance(node, ast.ImportFrom) and node.level - 1 <= len(pkg):
                bases = [pkg[: len(pkg) - node.level + 1]] if node.level else [[], pkg]
                for base in bases:
                    target = [*base, *(node.module.split(".") if node.module else [])]
                    out |= {".".join(target)} | {".".join([*target, a.name]) for a in node.names}
    return {m for m in out if m}


def uses(cur: str, text: str, mods: set[str], globbed: set[str], cand: str) -> bool:
    """Whether code file `cur` (its text, imports, and globbed extensions) uses file `cand`."""
    parts, code = cand.split("/"), is_code(cand)
    name = parts[-1]
    named = ("." in name or len(parts) > 1) and mentioned(cand, text)
    bare = "." in name and mentioned(name, text)  # a file named without its directory
    if (named or bare) and (code or not only_written(name, text)):
        return True
    if ext(name)[1:] in globbed:
        return True
    if code and cand.endswith(".py") and mentioned(cand[:-3].replace("/", "."), text):
        return True
    if code and any(dir_mentioned("/".join(parts[:i]), text) for i in range(1, len(parts))):
        return True
    if name == "__init__.py" and len(parts) > 1 and cur.startswith("/".join(parts[:-1]) + "/"):
        return True
    dotted = cand[:-3].replace("/", ".").removesuffix(".__init__")
    return cand.endswith(".py") and any(m == dotted or m.startswith(dotted + ".") for m in mods)


def files(ydir: Path) -> list[str]:
    """`run`, build files, and what included code uses, transitively; hidden paths are scratch."""
    tree = [r for r in snapshot.walk(ydir, []) if ext(r) not in PROSE_EXTS and "/." not in "/" + r]
    if "run" not in tree:
        return []
    builds = [r for r in tree if r.rsplit("/", 1)[-1] in BUILD_NAMES or ext(r) in BUILD_EXTS]
    seen, queue = {"run", *builds}, ["run", *builds]
    while queue:
        cur = queue.pop(0)
        if not is_code(cur):
            continue  # data is a leaf
        try:
            text = (ydir / cur).read_bytes().decode("utf-8", "ignore")
        except OSError:
            continue
        mods = imports(cur, text) if cur.endswith(".py") else set()
        globbed = {e.lower() for e in re.findall(r"[*%]\.([A-Za-z]\w*)", text)}
        for cand in tree:
            if cand not in seen and uses(cur, text, mods, globbed, cand):
                seen.add(cand)
                queue.append(cand)
    return sorted(seen)


def digest(root: Path) -> str | None:
    """The id of root's yardstick instrument; None without yardstick/run."""
    ydir = root / snapshot.YARDSTICK
    return snapshot.digest(ydir, files(ydir)) if ydir.is_dir() else None


def read(root: Path, env: dict, cpus) -> tuple[dict | None, str]:
    """Run yardstick/run as a grade runs: ({score, per_case, instrument}, "") or (None, why)."""
    inst = digest(root)
    if not inst:
        return None, NO_RUN
    argv = ["bash", f"{snapshot.YARDSTICK}/run"]
    with tempfile.TemporaryFile() as err:
        with child(argv, root, env, cpus, TIMEOUT, stderr=err.fileno()) as (out, rc):
            lines = out.read().decode(errors="replace").splitlines() if rc is not None else []
        last = tail(err, STDERR_TAIL).strip().splitlines()[-1:]
    score, ok, cases = None, True, []
    for line in lines:
        if m := SCORE.search(line):
            score = float(m[1])
        if m := OK.search(line):
            ok = m[1].lower() == "true"
        if (m := CASE.search(line)) and stats.finite(v := float(m[2])):
            cases.append({"case": m[1], "value": v})
    if ok and stats.finite(score):
        return {"score": score, "per_case": cases, "instrument": inst}, ""
    if rc is None:
        return None, f"timed out after {TIMEOUT} s"
    why = f"printed ok=false (exit {rc})" if not ok else f"printed no score=<float> (exit {rc})"
    return None, f"{why}: {last[0]}" if last else why
