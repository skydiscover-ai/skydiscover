"""States: what a grade sees is what its hash covers and its diff rebuilds."""

import os
import subprocess

import pytest

from skydiscover.skyopt.core import ledger, snapshot

TREE = ("src/k.c", "src/j.c", "build/lib.so", "build/sub/m.c", "build/sub/m.so", ".venv/x.so")
SEEN = "sorted(os.path.relpath(os.path.join(d, f), ws) for d, _, fs in os.walk(ws) for f in fs)"


def test_a_grade_sees_exactly_the_state_it_hashes(run, put, graded, adapt, tmp_path):
    adapt(run, 'return {"combined_score"', f'return {{"seen": {SEEN}, "combined_score"')
    work, outside = put(run, "w01", 2.0), tmp_path / "weights.bin"
    outside.write_text("weights")
    (work / "src" / "weights.bin").symlink_to(outside)
    (work / "src" / "k.so").write_text("a stale build")
    (work / "yardstick").mkdir()
    (work / "yardstick" / "run").write_text("echo score=2\n")
    assert graded(run, "w01")["yardstick"] == 2.0  # its reading copy holds the yardstick
    assert ledger.rows(run)[-1]["detail"]["seen"] == ["src/score.txt", "src/weights.bin"]
    edits = (
        (lambda: (work / "src" / "k.so").write_text("rebuilt"), True),  # never graded: no state
        (lambda: (work / "yardstick" / "run").write_text("echo score=3\n"), True),  # read alone
        (lambda: os.utime(outside, ns=(1, 1)), False),  # what an out-of-tree link names: its mtime
        (lambda: (outside.write_text("more weights"), os.utime(outside, ns=(1, 1))), False),  # size
    )
    for i, (edit, cached) in enumerate(edits):
        edit()
        assert graded(run, "w01")["cached"] is cached, i


@pytest.mark.parametrize(
    "seed, state",
    [
        (b"a\r\nb\r\nc\r\n", b"a\r\nB\r\nc\r\n"),  # CRLF
        (b"a\r\nb\r", b"a\r\nc\r"),  # CRLF, and no newline at the end
        (b"x\n\x0cy\nz\n", b"x\n\x0cY\nz\n"),  # a form feed
        # what str.splitlines also breaks lines at
        ("p\u2028q\x85r\x1cs\x0bt\n".encode(), "p\u2028q\x85r\x1cS\x0bt\n".encode()),
        (b"one\rtwo\nthree\n", b"one\rTWO\nthree\n"),  # a lone CR
    ],
)
def test_patch_diff_splits_lines_only_where_git_does(tmp_path, seed, state):
    for name, data in (("seed", seed), ("tree", state)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "f.txt").write_bytes(data)
    patch = snapshot.diff(tmp_path / "seed", tmp_path / "tree", {})
    assert snapshot.changed(tmp_path / "seed", tmp_path / "tree", {}) == 2
    subprocess.run(["git", "apply", "-"], cwd=tmp_path / "seed", input=patch.encode(), check=True)
    assert (tmp_path / "seed" / "f.txt").read_bytes() == state


@pytest.mark.parametrize(
    "keep, ignore, want",
    [
        ([], [], ["src/j.c", "src/k.c"]),
        (["/build/lib.so"], [], ["build/lib.so", "src/j.c", "src/k.c"]),
        (["*.so"], [], [".venv/x.so", "build/lib.so", "build/sub/m.so", "src/j.c", "src/k.c"]),
        (["/build/sub"], [], ["build/sub/m.c", "src/j.c", "src/k.c"]),  # walked as state
        (["/src/k.c"], ["/src"], ["src/k.c"]),
    ],
)
def test_keep_globs_reach_below_skipped_dirs(tmp_path, keep, ignore, want):
    work = tmp_path / "work"
    for rel in TREE:
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text(rel)
    assert snapshot.walk(work, ignore, keep) == want
    snapshot.copy(work, tmp_path / "copy", {"snapshot": {"keep": keep, "ignore": ignore}})
    assert snapshot.walk(tmp_path / "copy", [], keep) == want  # its hash covers all it holds
