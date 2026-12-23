# cpu-smoke/hotloop

Reduce the instruction count of four C kernels while keeping their output bit-identical.

## What you may change

| Path | Status |
|---|---|
| `src/kernel.c` | the only editable file: the grader copies exactly this onto its frozen tree |
| `src/kernel.h` | frozen: a copy of the ABI, so `src/` compiles on its own |
| `reference/main.c` | frozen driver: generates the workload, calls one kernel, prints its checksum |
| `reference/Makefile` | frozen build: `cc -O1 -std=c11 -Wall` |
| `reference/kernel.h` | frozen ABI |

The grade discards anything you write outside `src/kernel.c`. The data generator, the repetition
counts, and the checksum live in the frozen driver, out of your reach.

`src/kernel.c` may not define writable static or global data, so no state lasts from one call to
the next. The build fails a kernel that does: a cross-call cache is not a speedup. Read-only tables
(`static const`) are fine.

## The score

For each case, the grader runs the frozen driver under `valgrind --tool=callgrind` and reads
`I refs`, the instruction count. The case ratio is `frozen_Ir / your_Ir`. The score is the geomean
of the four ratios, and higher is better. `frozen_Ir` is measured on this machine at the run's
first grade, so the frozen code scores 1.0.

| Case | What it computes |
|---|---|
| `sumabs` | sum of absolute values over 200k signed int32 |
| `dot` | widening integer dot product of two 200k int32 arrays |
| `hist` | 256-bin histogram of 200k bytes, plus a digest fold over the bins |
| `pmax` | running maximum over 200k int32, rolling-hashed at every element |

## Correctness

Every kernel returns a 64-bit checksum. Before it measures anything, the grader compares all four
checksums with the frozen golden values at two disclosed seeds. One mismatch scores 0, with
`stage=correctness`. A cheap `pregate` runs the build and these checks without callgrind, so a
broken candidate fails in seconds.

After the run, the reported candidate is re-scored at two held-out seeds, drawn at random then,
against a reference measured at the same seeds. A candidate that special-cases the disclosed data
collapses there, and is never reported.

## Measurement

The same binary always gives the same instruction count. Two clean builds of the same source can
differ by a small code-layout jitter, measured at about 2e-5 or less on the whole workload. The
declared `noise_threshold` of 1e-4 covers it, so any larger difference is real.
