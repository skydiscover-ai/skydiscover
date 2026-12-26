# hotloop

Make four C kernels execute fewer instructions without changing a bit of their output. The score is
the geometric mean of frozen / candidate instruction counts under callgrind, so it is exact and
needs no GPU. [`SPEC.md`](SPEC.md) explains the score, the correctness checks, and the frozen files.

This is the demo the [SkyOpt](../../skydiscover/skyopt/README.md) quickstart runs. In Claude Code:

```
/skyopt benchmarks/hotloop with 2 writers and a control for 30 minutes
```

It needs `cc`, `make`, and `valgrind`.

| File | What it is |
|---|---|
| `initial_program.c` | The starting kernels, and the frozen base every score is measured against |
| `evaluator.py` | The grader. `/skyopt` gives it a workspace; it also grades one kernel file |
| `config.yaml` | The goal |
| `_private/` | The frozen driver, header, Makefile, and golden checksums |
