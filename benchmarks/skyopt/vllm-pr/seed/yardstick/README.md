# The yardstick

`run` swaps this workspace's edits into a persistent vLLM engine that stays up between submits.
Run it from `work/` as `bash yardstick/run`. It reads the workload with your edits between two
readings of the seed, so drift cancels, and prints candidate over seed for each case
(`prefill_<tokens>` or `decode_c<users>`), then their geometric mean:

```
case=decode_c1 value=RATIO
score=GEOMEAN ok=true
```

A submit checks the NLL of fixed text and the greedy decode against the workload's limits, as a
grade does. Only a grade runs the KV-cache probe. When `ok=false`, a line above the score says
why: `refused:` for a gate it failed (the NLL, the greedy decode, or the share of greedy outputs
that match the seed's), `error:` for an edit no swap reaches or a submit that failed, or the
**no effect** line (below). A change under about 1% needs repeated submits.

## What only a grade measures

The yardstick measures code the engine runs while serving. A choice the engine makes once at
startup does not change on a live engine: an attention backend, a platform or server-argument
default, a config read at load. The persistent engine also runs without torch.compile, so an edit
can speed it up and leave production unchanged. Only a grade gives the real speed.

Python edits swap in, and so do tuned-config files and new modules. A submit gives these edits
`ok=false` and an `error:` line that says why, and only a grade measures them:

- a non-Python source, such as C++ or CUDA;
- a changed class header (bases or decorators), or a new decorated class;
- a changed or removed statement that does more than bind names, at the top level or in a class
  body;
- a field of a class that a decorator, metaclass, or NamedTuple base builds, such as an Enum member
  or a dataclass default;
- a removed file;
- code that runs outside the model's workers: the API server, the engine core, and the scheduler;
- any edit while the engine runs speculative decoding with a draft model.

## What a submit says about reach

- **no effect**: none of the functions your edit changed ran during the swap or the reading, and
  the edit sets no values and writes no files, so `ok=false`. Either the code runs only at
  startup, which only a grade measures, or the workload never reaches it.
- **not watched**: the edit sets values (a constant, a dict, a class attribute, a default), or it
  only writes files, such as a tuned-config table. No check sees the engine read them, and one read
  only at startup reads as no change. `ok` stays true, so grade such an edit instead of dropping it.
- **reach unknown**: the yardstick cannot tell whether your edit ran, for example because the
  engine's Python is older than 3.12. A reading of no change may then be a startup-only edit, so
  grade it.

## The fast engine

`run fast` submits to a fast engine that serves only the model's first layers. It exists only when
an operator started one; otherwise it says that none runs for this task. It reads faster, and it
also lists the kernels whose GPU time your edit changed most. Screen ideas on it, confirm the
promising ones on `run`, which serves the full model, and grade milestones. Its decode readings
with many users can misrank MoE kernel edits: a shortened model writes other text, so it routes
tokens to other experts.

## Sharing the engines

Other writers submit to the same engines, and each engine runs one submit at a time.
`bash yardstick/status` prints one line per engine: the submit it runs, how many wait, how long a
submit holds it, and about how long a submit sent now would wait. When either engine would do, send
the submit to the one that returns sooner, so that the writers' submits spread over both.
