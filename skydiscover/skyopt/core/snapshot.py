"""Frozen states in trusted/snap/<hash>/: a filtered, capped copy, its hash, and its seed diff."""

from __future__ import annotations

import base64
import contextlib
import difflib
import filecmp
import fnmatch
import hashlib
import os
import re
import shutil
import stat
import string
import uuid
import zlib
from pathlib import Path
from typing import Iterator

from .proc import alive

MAX_BYTES = 2 * 1024**3  # default cap on what one snapshot may copy into trusted/
BUDGET_K = 10  # all retained snapshots may total this many single-snapshot byte caps
# Never part of a state: version control, virtualenvs, caches; build trees only at the top level.
SKIP_DIRS = frozenset(
    {".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache"}
    | {".mypy_cache", ".ruff_cache", ".tox", ".cache", ".ccache", ".skydiscover"}
)
TOP_BUILD_DIRS = frozenset({"build", "_build", "dist"})
SKIP_DIR_GLOBS = ("cmake-build-*", "*.egg-info")
# Build outputs and patch leftovers: never copied, hashed, or diffed unless a keep glob names them.
BUILT = tuple(".pyc .pyo .pyd .o .obj .so .a .dll .dylib .class .orig .rej .bak".split())
# The writer's yardstick is frozen for its reading but never graded or hashed: rebuilding it is free.
YARDSTICK = "yardstick"
SEED_TREE = "seed_tree"  # trusted/seed_tree: the task's seed, frozen by start.py
CHUNK = 1 << 20


def policy(cfg: dict) -> tuple[int, list[str], list[str]]:
    """(byte cap, ignore globs, keep globs) from CONFIG `snapshot`; keep overrides every exclude."""
    snap = cfg.get("snapshot") or {}
    ignore, keep = ([str(g) for g in snap.get(k) or []] for k in ("ignore", "keep"))
    return int(snap.get("max_bytes") or MAX_BYTES), ignore, keep


def _matches(rel: str, globs: list[str]) -> bool:
    name = os.path.basename(rel)
    for g in globs:
        if g.startswith("/"):  # anchored to the tree's root
            if fnmatch.fnmatch(rel, g[1:]):
                return True
        elif fnmatch.fnmatch(name, g) or fnmatch.fnmatch(rel, g):
            return True
    return False


def _skipped(rel: str, is_dir: bool, ignore: list[str], keep: list[str]) -> bool:
    if _matches(rel, keep):
        return False
    if _matches(rel, ignore):
        return True
    name = os.path.basename(rel)
    if is_dir:
        top = "/" not in rel and name in TOP_BUILD_DIRS
        return top or name in SKIP_DIRS or any(fnmatch.fnmatch(name, g) for g in SKIP_DIR_GLOBS)
    return name.endswith(BUILT)


def _reaches(rel: str, globs: list[str]) -> bool:
    """Whether a glob may name a path below dir rel: a bare name anywhere, a path by its lead."""
    leads = [re.split(r"[*?[]", g.removeprefix("/"))[0] if "/" in g else "" for g in globs]
    return any(lead.startswith(rel + "/") or (rel + "/").startswith(lead) for lead in leads)


def walk(root: Path, ignore: list[str], keep: list[str] | None = None) -> list[str]:
    """The paths under root a copy takes; below a skipped dir, only those a keep glob names."""
    out, keep, only = [], keep or [], set()  # only: the skipped dirs walked for their keep matches
    for d, dirs, files in os.walk(root):
        rel = os.path.relpath(d, root)
        rules = (["*"] if rel in only else ignore, keep)  # in such a dir, keep globs alone decide
        links = [n for n in dirs if os.path.islink(os.path.join(d, n))]  # kept as links
        cut = {n for n in dirs if n not in links and _skipped(_join(rel, n), True, *rules)}
        only |= {_join(rel, n) for n in cut if _reaches(_join(rel, n), keep)}
        dirs[:] = [n for n in dirs if n not in links and (n not in cut or _join(rel, n) in only)]
        out += [_join(rel, n) for n in files + links if not _skipped(_join(rel, n), False, *rules)]
    return sorted(out)


def state(rels: list[str]) -> list[str]:
    """The paths of a state: all but the yardstick's."""
    return [r for r in rels if not r.startswith(YARDSTICK + "/")]


def _join(rel: str, name: str) -> str:
    return name if rel == "." else f"{rel}/{name}"


def _link_target(link: Path, root: str) -> str:
    """The link's target: relative while it stays in root, absolute when it leaves."""
    target = os.readlink(link)
    here = os.path.dirname(os.path.abspath(link))
    resolved = os.path.normpath(os.path.join(here, target))
    inside = os.path.commonpath([resolved, root]) == root
    if os.path.isabs(target):
        return os.path.relpath(resolved, here) if inside else target
    return target if inside else resolved


def copy(src: Path, dst: Path, cfg: dict, yardstick: bool = False) -> int:
    """Copy src's state files, and its yardstick if asked, into dst within the byte cap."""
    cap, ignore, keep = policy(cfg)
    total, root, rels = 0, os.path.abspath(src), walk(src, ignore, keep)
    for rel in rels if yardstick else state(rels):
        s, d = src / rel, dst / rel
        with contextlib.suppress(FileNotFoundError):  # the writer may delete files mid-copy
            st = os.lstat(s)
            d.parent.mkdir(parents=True, exist_ok=True)
            # In-tree links stay relative; out-of-tree links (weights, data) are made absolute.
            if stat.S_ISLNK(st.st_mode):
                os.symlink(_link_target(s, root), d)
            elif stat.S_ISREG(st.st_mode):  # FIFOs and devices are skipped: a FIFO blocks a copy
                total += st.st_size
                if total > cap:
                    shutil.rmtree(dst, ignore_errors=True)
                    fix = "add task CONFIG snapshot.ignore globs or raise snapshot.max_bytes"
                    raise SystemExit(f"error: {src} holds over {cap} bytes of state; {fix}")
                shutil.copy2(s, d)
    return total


def digest(root: Path, rels: list[str]) -> str | None:
    """16-hex sha256 of these paths under root, or None if none is a file or a link."""
    h, n = hashlib.sha256(b"skyopt-snap-v2\0"), 0
    for rel in rels:
        p, key = root / rel, rel.encode()
        if p.is_symlink():  # its target; one leaving the tree (made absolute) adds its file's stat
            target = os.readlink(p)
            st = p.stat() if os.path.isabs(target) and p.is_file() else None
            stamp = f"{st.st_size} {st.st_mtime_ns}" if st else ""
            h.update(b"L\0" + key + b"\0" + f"{target}\0{stamp}\0".encode())
        elif p.is_file():  # type, path, length and exec-bit framing keep the boundaries unambiguous
            st = p.stat()
            mode = b"x" if st.st_mode & 0o111 else b"-"
            h.update(b"F\0" + key + b"\0" + str(st.st_size).encode() + mode + b"\0")
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(CHUNK), b""):
                    h.update(chunk)
        else:
            continue
        n += 1
    return h.hexdigest()[:16] if n else None


def content_hash(root: Path, keep: list[str] | None = None) -> str:
    """The hash of a tree's state paths, the yardstick aside ('empty' if none)."""
    return digest(root, state(walk(root, [], keep))) or "empty"


def grade_copy(trusted: Path, worker: str) -> Path:
    """A grade copy's dir, trusted/tmp/<worker>.<pid>.<uuid>: status counts it, sweep reaps it."""
    return trusted / "tmp" / f"{worker}.{os.getpid()}.{uuid.uuid4().hex}"


def freeze(work: Path, trusted: Path, cfg: dict, worker: str) -> tuple[str, Path, int]:
    """Copy work and its yardstick into a grade copy's state/ and hash it: (hash, state/, bytes)."""
    if work.is_symlink():
        raise SystemExit(f"error: refusing to grade a symlinked workspace: {work}")
    tmp = grade_copy(trusted, worker) / "state"
    tmp.mkdir(parents=True)
    size = copy(work, tmp, cfg, yardstick=True)
    h = content_hash(tmp, policy(cfg)[2])
    (tmp.parent / "hash").write_text(h)  # retention keeps the state while its grade runs
    return h, tmp, size


def cache(trusted: Path, lane: str | None) -> Path:
    """A device lane's build cache, trusted/cache/<lane>: it outlives the lane's grades."""
    path = trusted / "cache" / (lane or "all").replace("/", "_")
    path.mkdir(parents=True, exist_ok=True)
    return path


def copies(trusted: Path) -> list[tuple[Path, str, bool]]:
    """(dir, worker, grader alive) for each grade copy under trusted/tmp."""
    out = []
    for d in (trusted / "tmp").glob("*.*.*"):
        worker, pid, _ = d.name.rsplit(".", 2)
        if pid.isdigit():
            out.append((d, worker, alive(int(pid))))
    return out


def inflight(trusted: Path) -> set[str]:
    """The state hashes live graders are grading now, from their grade copies' hash files."""
    out: set[str] = set()
    for d, _, running in copies(trusted):
        if running:
            with contextlib.suppress(OSError, ValueError):
                out.add((d / "hash").read_text())
    return out


def sweep(trusted: Path) -> None:
    for d, _, running in copies(trusted):
        if not running:
            shutil.rmtree(d, ignore_errors=True)


def store(tmp: Path, trusted: Path, h: str, move: bool = False) -> Path:
    """Keep tmp as trusted/snap/<h> unless that exists; `move` gives tmp up, else copies it."""
    dest = trusted / "snap" / h
    if dest.exists():
        if move:
            shutil.rmtree(tmp, ignore_errors=True)
        return dest
    stage = trusted / "snap" / f".{h}.{uuid.uuid4().hex}"
    stage.parent.mkdir(parents=True, exist_ok=True)
    if move:
        os.replace(tmp, stage)
    else:
        shutil.copytree(tmp, stage, symlinks=True)
    try:
        os.rename(stage, dest)
    except OSError:  # a parallel grade published the same state first
        shutil.rmtree(stage, ignore_errors=True)
    return dest


def find(trusted: Path, ref: str) -> Path:
    """A retained snapshot by full hash or a unique prefix of 6+ hex characters."""
    ok = len(ref) >= 6 and all(c in "0123456789abcdef" for c in ref)
    hits = [p for p in (trusted / "snap").glob(f"{ref}*") if p.is_dir()] if ok else []
    if len(hits) != 1:
        why = "is ambiguous" if hits else "is not a retained state"
        raise SystemExit(f"error: snapshot {ref!r} {why} (see trusted/snap/)")
    return hits[0]


def retained(trusted: Path, h: str) -> Path | None:
    """trusted/snap/<h> while retention keeps it, else None."""
    path = trusted / "snap" / h
    return path if path.is_dir() else None


HEAD = 8192  # bytes read to tell a binary file (a NUL byte) from text
B85_ROW = 52  # deflated bytes one line of a git binary patch carries
B85_LEN = string.ascii_uppercase + string.ascii_lowercase  # a line's lead: its byte count, 1..52
NULL_BLOB = "0" * 40  # git's object id of an absent file


def lines(path: Path) -> list[str] | None:
    """A text file's lines, [] when absent, None for a link or a binary file."""
    if path.is_symlink():  # a link (weights, data) is kept by target, never read through
        return None
    if not path.is_file():
        return []
    with open(path, "rb") as f:
        if b"\0" in f.read(HEAD):
            return None
    try:
        with open(path, newline="\n") as f:  # lines end at "\n" alone, as git's do
            return f.readlines()
    except UnicodeDecodeError:
        return None


def _mode(path: Path) -> str | None:
    """A regular file's git mode, or None when the path is absent or a link."""
    if path.is_symlink() or not path.is_file():
        return None
    return "100755" if path.stat().st_mode & 0o111 else "100644"


def same(a: Path, b: Path) -> bool:
    """Whether two paths hold the same: links by target, regular files by mode and content."""
    if a.is_symlink() or b.is_symlink():
        return a.is_symlink() and b.is_symlink() and os.readlink(a) == os.readlink(b)
    return _mode(a) is not None and _mode(a) == _mode(b) and filecmp.cmp(a, b, shallow=False)


def changes(
    seed: Path, tree: Path, cfg: dict
) -> Iterator[tuple[str, list[str] | None, list[str] | None]]:
    """(name, seed lines, state lines) for each state path that differs, the yardstick aside."""
    _, ignore, keep = policy(cfg)
    for name in sorted(set(state(walk(seed, ignore, keep))) | set(state(walk(tree, ignore, keep)))):
        if not same(seed / name, tree / name):
            yield name, lines(seed / name), lines(tree / name)


def diff(seed: Path, tree: Path, cfg: dict, under: str = "") -> str:
    """The state's git diff from the seed, the yardstick and links aside; `under` keeps one dir."""
    prefix = f"{under.strip('/')}/" if under else ""
    out: list[str] = []
    for name, la, lb in changes(seed, tree, cfg):
        a, b = seed / name, tree / name
        ma, mb = _mode(a), _mode(b)
        if not name.startswith(prefix) or a.is_symlink() or b.is_symlink() or not (ma or mb):
            continue
        rel = name[len(prefix) :]
        out.append(f"diff --git a/{rel} b/{rel}\n{_modes(ma, mb)}")
        if la is None or lb is None:
            out.append(_binary(a, b))
            continue
        fa, fb = (f"a/{rel}" if ma else "/dev/null"), (f"b/{rel}" if mb else "/dev/null")
        for line in difflib.unified_diff(la, lb, fa, fb):
            out.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(out)


def _modes(ma: str | None, mb: str | None) -> str:
    """The extended header lines of a file added, deleted, or with its exec bit changed."""
    if not ma:
        return f"new file mode {mb}\n"
    if not mb:
        return f"deleted file mode {ma}\n"
    return f"old mode {ma}\nnew mode {mb}\n" if ma != mb else ""


def _blob(path: Path) -> tuple[bytes, str]:
    """A file's bytes and git object id; b"" and NULL_BLOB when it is absent."""
    if not _mode(path):
        return b"", NULL_BLOB
    data = path.read_bytes()
    return data, hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _literal(data: bytes) -> str:
    """One `literal` hunk of a git binary patch: the data deflated, in base85 lines."""
    z = zlib.compress(data)
    rows = (z[i : i + B85_ROW] for i in range(0, len(z), B85_ROW))
    body = "".join(
        B85_LEN[len(r) - 1] + base64.b85encode(r, pad=True).decode() + "\n" for r in rows
    )
    return f"literal {len(data)}\n{body}\n"


def _binary(a: Path, b: Path) -> str:
    """The index line and git binary patch that turn a into b, either of them absent."""
    (old, ia), (new, ib) = _blob(a), _blob(b)
    return f"index {ia}..{ib}\nGIT binary patch\n{_literal(new)}{_literal(old)}"


def spans(seed: Path, tree: Path, cfg: dict) -> dict[str, list[tuple[int, int]] | None]:
    """File -> the seed line spans [i1, i2) the state changed; None for a link or binary file."""
    out: dict[str, list[tuple[int, int]] | None] = {}
    for name, la, lb in changes(seed, tree, cfg):
        if la is None or lb is None:
            out[name] = None
            continue
        ops = difflib.SequenceMatcher(None, la, lb).get_opcodes()
        edits = [(i1, i2) for op, i1, i2, _, _ in ops if op != "equal"]
        if edits:
            out[name] = edits
    return out


def changed(seed: Path, tree: Path, cfg: dict) -> int:
    """The lines the state adds or removes against the seed tree."""
    heads = ("--- a/", "+++ b/", "--- /dev/null", "+++ /dev/null")
    out = diff(seed, tree, cfg).splitlines()
    return sum(1 for line in out if line[:1] in "+-" and not line.startswith(heads))
