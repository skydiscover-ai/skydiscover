# Upstreaming a Result

Read this when a run's result should merge into an upstream project or a fork of it. A change
merges most easily when it was built and measured on the code it merges into. A run that starts
from an older release can spend days on problems the branch has since solved. Paths that start with
`references/` or `roles/` are under `<kit>`. When `references/codebases/<project>.md` exists for
the project, its rules hold too.

## Start from the target branch

- Ask the user where the result goes: the upstream's main branch, a branch of a fork, or both. Log
  the branch's commit in decisions.md, with the commit of each library it builds against for the
  hot ops.
- Seed the task from a checkout of the target branch when that branch runs in the task's
  environment. The task's README says how its seed is made and how its benchmark publishes the
  deployment. Every departure from either is recorded in notes.md, with its reason.
- If the branch needs compiled pieces newer than the environment ships, run it in the image its
  developers use, and record which.
- The published deployment is what the benchmark measured; the branch is what the reviewers merge
  into. When the two differ a lot, run on the branch and measure the published deployment once
  beside it, so both numbers are on record.

## Survey before writers pick targets

Writers do not browse (`references/research.md`), so the lead surveys for them.

- From a first profile, list the files, kernels, and ops the run is likely to touch.
- For the upstream and each library it calls for the hot ops, clone it at the commit the branch
  builds against under `~/.skydiscover/knowledge/`, once the user approves (SKILL.md, Step 1),
  and fetch its main beside it.
- Read the target branch's recent commits on those files, and the open pull requests in each of
  those repositories that touch them:

  ```bash
  git log --since=<seed date> --oneline -- <path>
  gh pr list --repo <owner>/<repo> --state open --search "<function, kernel, or op name>"
  git fetch origin pull/<n>/head:pr-<n>
  ```

- Write `<run>/research/upstream.md` in the shape `references/research.md` gives (Hand it over):
  what exists and what is in flight, with links. For each hot op, list each library's kernels and
  open pull requests, and the shapes, dtypes, and hardware each one covers.
- Name it and the clones in each writer's brief. A writer whose target is already done upstream can
  build on that version or pick another target.

## A long run

- Every day or so, check the target branch and its open pull requests again for the regions
  writers hold, and brief a writer whose target moved upstream.
- A run's seed cannot change once it starts (SKILL.md, Rule 1). When the branch has moved far,
  finalize the run, rebase its result onto the new head (Delivering, below), and start the next run
  from that.

## Delivering

finalize publishes one diff against the seed (`references/artifacts.md`, The result). Reviewers
read one optimization at a time: what it changes, where it is called, and how it is tested.

- Rebase onto the target branch's latest head. Port a change to code that upstream moved, split,
  or renamed rather than restore the old layout, and keep upstream's helper over your own copy.
- For each optimization, look in the branch for the same idea or a close one: the names it adds,
  the files it touches, and their recent history. Leave out what the branch already has. When the
  branch has a similar implementation, describe both and let the reviewer choose.
- A commit holds one optimization and what it needs to work: the kernel, its call sites, its
  switch, its tuning file, and its test. A reviewer can apply, test, and revert it on its own.
- Order the commits so that each builds and passes its tests on top of the ones before it, grouped
  by subsystem. A hunk that two optimizations share goes into the first commit that needs it.
- Moves and renames go in commits of their own.
- Runtime settings, such as server flags and environment variables, belong to the deployment, not
  to the code: list them apart.
- A kernel commit carries a correctness test against the path it replaces, and a microbenchmark at
  the deployment's shapes. Any other commit carries the end-to-end command that exercises it and
  the correctness check it passed.
- When the better fix lives in a library the code calls, such as a tuned config or a kernel
  variant, deliver it as its own pull request there. A task that edits both trees names them in
  `CONFIG["diffs"]` (`references/task.md`), and finalize publishes one diff per tree.
- Beyond the deslop pass (`roles/deslop.md`), remove what the run added for itself: launch
  wrappers, audit logs, probes, and switches that turn the whole run's work on or off, with the
  code that depends on them.
- Put a table in the pull request description: each optimization, its commit or why it was left
  out, and its test.

This is advice, never a gate. The ledger stays the only truth: when this guide disagrees with what
you measured, follow the measurement and say why in notes.md.
