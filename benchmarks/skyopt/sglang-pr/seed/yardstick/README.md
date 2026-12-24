# The yardstick

`run` swaps this workspace's edits into a persistent SGLang server that stays up between submits.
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

## aiter edits

Before it queues for the server, `run` rebuilds each aiter module that your csrc edits reach, with
aiter's own build, and swaps it in. The first build of a module takes longest; later edits rebuild
only what they changed, and edits built before come from a cache. For each rebuilt module, a
submit prints how often its kernels launched in a short prefill and decode. It prints "no effect"
when none of them launched: the server runs other kernels at these shapes. Python edits of aiter
swap in as SGLang's do.

## What only a grade measures

The yardstick measures code the server runs while serving. A choice the server makes once at
startup does not change on a live server: an attention backend, a platform or server-argument
default, a config read at load.

Python edits swap in. At tensor-parallel size 1, so do SGLang's tuned-config files and new
modules. A submit gives these edits `ok=false` and an `error:` line that says why, and only a
grade measures them:

- a non-Python source, apart from aiter's csrc;
- a changed class header (bases or decorators), or a new decorated class;
- a changed or removed statement that does more than bind names, at the top level or in a class
  body;
- a field of a class that a decorator, metaclass, or NamedTuple base builds, such as an Enum member
  or a dataclass default;
- a removed file;
- code that runs outside the model's workers: the API server and the tokenizer and detokenizer
  managers;
- above tensor-parallel size 1, an edit that writes files into the live tree: a tuned-config file,
  a new module, or a module the server has not imported yet;
- aiter's config files, which aiter reads once per process;
- a csrc edit of a module the server did not load through aiter's JIT, such as a ctypes module or
  one this model does not run, or of `module_aiter_core`;
- any edit while the server runs speculative decoding with a draft worker.

## What a submit says about reach

- **no effect**: none of the functions your edit changed ran during the swap or the reading, and
  the edit sets no values and writes no files, so `ok=false`. Either the code runs only at
  startup, which only a grade measures, or the workload never reaches it.
- **not watched**: the edit sets values (a constant, a dict, a class attribute, a default), or it
  only writes files, such as a tuned-config table. No check sees the engine read them, and one read
  only at startup reads as no change. `ok` stays true, so grade such an edit instead of dropping it.
- **reach unknown**: the yardstick cannot tell whether your edit ran, for example because the
  server's Python is older than 3.12, or the kernel probe failed. A reading of no change may then
  be a startup-only edit, so grade it.

## The fast server

`run fast` submits to a fast server that serves only the model's first layers. It exists only when
an operator started one; otherwise it says that none runs for this task. It reads faster, and it
also lists the kernels whose GPU time your edit changed most. Screen ideas on it, confirm the
promising ones on `run`, which serves the full model, and grade milestones. Its decode readings
with many users can misrank MoE kernel edits: a shortened model writes other text, so it routes
tokens to other experts.

## Sharing the servers

Other writers submit to the same servers, and each server runs one submit at a time.
`bash yardstick/status` prints one line per server: the submit it runs, how many wait, how long a
submit holds it, and about how long a submit sent now would wait. When either server would do,
send the submit to the one that returns sooner, so that the writers' submits spread over both.
