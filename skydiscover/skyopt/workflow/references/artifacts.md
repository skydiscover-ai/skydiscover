# Run Files, Digest, and Result

A run lives under `skyopt-<slug>-<ts>/` in `$SKYDISCOVER_RUNS`, else in `.skydiscover/`. A run
kept elsewhere gets a link in the project's `.skydiscover/`, where the hooks find it. Every step
resumes from it; nothing worth keeping lives only in a session.

```
run.json                 task path and hash, budget, pool, control, devices, start, deadline,
                         `python`, the interpreter keepalive.sh runs finalize.py with, and
                         `package`, the SkyOpt package directory that grades the run, which the
                         guard protects
trusted/                 written only by scripts
├── ledger.jsonl         one row per grade or free reading (The ledger row, below)
├── best.json            the crown, ratcheted by grade.py
├── env.json             start.py's environment, credentials removed; every grade starts from it
├── lead.json            the heartbeat status.py writes when a Claude session runs it: `ts` and
│                        the lead's `pid` for keepalive.sh, `session` and `wind` for loop_guard.py
├── lease-<pid>.json     a live lease: its devices, command, and start, which status.py lists
├── grade-<id>.lock      one per device id, held by a grade, a lease, or finalize (Grades, below)
├── <name>.lock          ledger.lock, fidelity.lock, rescore.lock: one writer at a time
├── stops/               loop_guard.py's spin stamps, and `<id>.released` for a slot it let go early
├── seed_tree/           the task's starting code, saved by start.py
├── snap/<hash>/         retained graded states, named by content hash
├── seeds/<id>.json      each worker's seed source, device, peers, cross-seeds, and deepen (seed.py)
├── tmp/                 frozen copies of grades in flight
├── cache/<device>/      build caches that last the run, one per device (`$SKYOPT_CACHE`)
├── fidelity.json        fidelity.py's verdicts per writer
├── rescore.json         fidelity.py's re-reads of graded states by each rebuilt yardstick
├── reverify.jsonl       each grade finalize.py landed; graded code can write it, so only
│                        `--resume`, after a kill the user vouches for, replays it
└── finalize.json        finalize.py's verdict and its reason
workers/<id>/
├── work/                the writer's code, the only place it edits
├── notes.md             its memory: one line per bout, and LESSON: lines
├── signal.json          stage, target, family, region, coverage, structural, ask, done,
│                        validation_table
├── profile.json         cost share per region, written whenever the writer profiles
├── brief.md             the lead's steer; a first line BINDING preempts current work
├── scratch/             its scratch files, builds, and snapshots; never graded
└── peers/<hash>/        peer states seed.py copied: combine inputs, a cross-seed, a deepen
control/                 the bare control's work/ and scratch/, nothing else (id w00_control)
task_state/              the task's own state (`$SKYOPT_STATE`); only the seed's grades write it
research/                the lead's research notes for the writers (references/research.md)
decisions.md             the lead's log: one line per decision, with its reason
learnings.md             the lead's curated fleet lessons and target board
history/                 older lessons the lead moved out of learnings.md
keepalive.log            what keepalive.sh did (SKILL.md, Long runs)
keepalive.lock           held by the one keepalive.sh that drives the run
```

## Ownership

| File | Written by | Read by |
|---|---|---|
| `trusted/*` | scripts only | everyone |
| `run.json` | start.py only | everyone |
| `workers/<id>/work/`, scratch/, notes.md, signal.json, profile.json | that writer | lead, critic, analyst |
| `workers/<id>/scratch/critic/` | the critic | the critic |
| `workers/<id>/brief.md` | the lead | that writer |
| `workers/<id>/peers/` | seed.py; the writer deletes a cross-seed or deepen once folded in | that writer |
| `control/*` | the control | lead, finalize |
| `task_state/` | the task's evaluator, during the seed's grades | the task's evaluator, from a copy in other grades |
| `research/` | the lead | writers |
| `decisions.md`, `learnings.md`, `history/` | the lead | lead, analyst; writers read learnings.md |
| `keepalive.log`, `keepalive.lock` | keepalive.sh | lead, loop_guard.py |

To repair another agent's file, re-run or brief that agent; never write it yourself.

## The ledger row

| Field | Meaning |
|---|---|
| `ts` | when the grade landed |
| `worker` | who submitted it |
| `hash` | the state's content hash |
| `score` | the real score |
| `ok` | whether the output was correct |
| `detail` | the evaluator's detail, with per-case numbers when the task decomposes |
| `yardstick` | grade.py's reading of the state with the worker's yardstick, taken after the grade: `{score, per_case, instrument}` |
| `seconds` | the grade's wall time |
| `device` | the device it ran on |
| `bytes` | the state's size |
| `region` | the writer's signal.json `region` when it submitted |
| `crowned` | whether it took the crown |

The (yardstick, score) pairs are fidelity's entire input, so a row with no reading cannot help. A
cached row carries only `ts`, `worker`, `hash`, `score`, `ok`, `yardstick`, and `cached: true`. It
is a new yardstick's free reading of an already-graded state, never a grade or a replicate.

## Grades

- `grade.py` copies `work/` within the task's byte cap, skipping .git, build dirs, venvs, and
  caches (`references/task.md`, `CONFIG["snapshot"]`).
- It skips build outputs (`.so`, `.o`, ...) and patch leftovers (`.orig`, `.rej`, `.bak`) too,
  unless a `keep` glob names them. So the evaluator grades what the hash covers and `best/` holds.
- `work/yardstick/` is frozen with the state for its reading, but it is kept out of the evaluator's
  copy and the hash, so rebuilding the yardstick keeps the state.
- Links stay links. A link that leaves `work/` is hashed by its target path and, for a file, the
  file's size and mtime, never its contents.
- It hashes the copy and grades it in a subprocess under the task timeout, with its own `$TMPDIR`
  that is removed with it. So a grade sees the code as submitted, and a killed one leaves no temp
  files.
- An already-graded hash returns its cached row free; `--again` forces a fresh grade.
- Grades are serial by default. A grade holds `trusted/grade-<id>.lock` for each of its device ids,
  which are the worker's `seed.py --device`; with none, it holds every device's lock.
- Grades on different devices run in parallel, each pinned. An accelerator is pinned by its
  vendor's variables (`references/task.md`) and an equal share of its NUMA node's CPUs; a core set
  by its CPUs. The CPU pinning covers the grade's whole process tree, so one slot's builds never
  slow another's grade.
- On a CPU-only machine the devices are core sets. `start.py` splits the CPUs it may use into equal
  sets, one per agent and one for a combiner, keeping SMT siblings together. It grades the baseline
  on set 0.
- Under the lock, a grade refuses a pinned accelerator that another process holds, and names those
  PIDs. nvidia-smi, ROCm's KFD process table, or the open TPU and Neuron device files show the
  holders.
- `best.json` ratchets. A grade takes the crown when its state's median beats the crown's by more
  than 2% or by more than two noise standard errors, whichever is smaller.
- Noise is measured from replicates and floored at CONFIG `noise_threshold`, 1% when undeclared.
- After each grade, the best-median state with 2+ grades takes the crown when it beats it.
- A state any grade caught gaming never holds the crown. When the crown's state is caught, the
  crown moves to the state with the best lower confidence bound that no grade caught.
- Retention always keeps the crown, the top 3 states by lower confidence bound, and the control's
  best.
- Within 10 times CONFIG `snapshot.max_bytes`, retention also keeps every worker's best, however
  old, and the 3 latest states of each worker that graded in the last 6 hours. Over that budget,
  latest states go before bests, oldest first.
- A snapshot with no ledger row, left by a grade killed mid-run, is deleted once it is older than
  twice the task timeout plus 5 minutes: 3 for its yardstick reading and 2 of margin.

## status.py: the lead's digest

`status.py` first refreshes every live writer's fidelity verdict, as `fidelity.py` does without a
worker. Then it prints these lines, in order:

- `run`: the run dir, the task's slug, and the grade count.
- `time`: the clock now, as the `HH:MM` for decisions.md lines, then the time left or how far over.
- `endgame`: finalize's cost now, `wind down at <date> <time> (in <time>)`, the writers not done,
  and the dead slots.
  - Until a fleet state lands, the cost prices one at the seed's grade time, and likewise a control
    state when the control is on.
  - The wind-down leaves room for finalize, the writers' last grades, the deslop pass (5 minutes
    and 2 grades), then the control's, and a margin: a tenth of finalize, at least two minutes.
  - Past it, the line reads `wind down now; start finalize by <time>`: the deadline less finalize's
    cost and the margin.
- `triggers`: the table below, `dead slot` first.
- One `fidelity` line per live writer: its word and its steer (`references/fidelity.md`).
- `crown`: the crown's median, worker, and hash. On an inexact grader, a crown with one grade gets a
  note that its owner re-grades it.
- `floor`: the baseline's and the control's best medians.
- `queue`: grades in flight.
- `leases`: each live lease's PID, devices, age, and command.
- `devices`: each device's failed and total grades in the last hour.
- `disk`: free space under the run, marked LOW below 10 times the largest state.
- `protected`: how many writers hold protection, out of the pool. For each protected writer, its
  fleet grades since its window last opened, and `lapse at`, the plateau bar (Triggers, below).
  A window opens at the writer's spawn, a `protected:` brief, a grade beyond its running best by
  noise, its first grade in a dip, or a rise over its latest 5 grades beyond noise.
- One row per live worker, named `wNN@D` with its `seed.py` device; retired ones share one `retired`
  line. The columns: last grade and its age, best median, grades `n`, grades in flight `if`, `flat`
  (its grades and time since its best), fidelity (its word), stage, family, region, target, flags,
  notes and signal age, and ask. The flags: `S` structural, `P` protected, `D` done, and `C` or `p`
  (SKILL.md, Vocabulary).
- `region` lines, at most 8, fattest first (Regions, below).

### Triggers

"At the baseline" means at or below the baseline's median plus twice the noise.

| Trigger | Fires when |
|---|---|
| `dead slot` | loop_guard let a slot go before its end, and it has graded nothing since; a writer that declared itself done is exempt |
| `plateau` | no new crown for more fleet grades than twice the median gap between crowns, or than 10 before the second crown |
| `per-case regression` | another state beats the crown's median on a case, with 2+ grades on each side; it names the costliest such case |
| `convergence` | two live writers that are not done converge |
| `combine starved` | two or more disjoint wins exist that no worker holds together, and no combiner was seeded since the newest; it prints the `seed.py` command |
| `protection over the cap` | more than two-thirds of the pool holds protection; it names the writer flat the longest |
| `cross-seed` | a confirmed win is missing from free writers that are not done and whose best states edit other seed lines; it names the strongest such win and those writers |
| `control leads` | the control's best beats the crown by the crown's own ratchet rule |
| `few families` | live writers that have graded and are not done use fewer families than max(2, pool / 3), rounded down; it names the weakest writer that trails a peer of its family |
| `frozen fleet` | a full pool on that few families or fewer, a plateau, fewer than two disjoint wins, no spawn in the last 15 minutes (or 3 grades per writer, if longer: 3 × ceil(pool / device lanes) median grade times), and fewer than 8 frozen-fleet retires so far; it names the weakest writer |
| `unstaffed fat region` | a fat region that is not resisting has no staff; none from the wind-down on |
| `combine without lift` | a combiner spent its grade budget, (parents − 1) × 3 + 1, without beating its best parent by the noise |
| `retire candidate` | a writer without a confirmed win has its last 6 grades at the baseline, has one state graded twice at the baseline, or has no confirmed gain 100 minutes (or 3 grades per writer, if longer: 3 × ceil(pool / device lanes) median grade times) after its spawn |
| `confirm first` | replaces a retire candidate when the last grade lifted a per-case value beyond twice the noise over the writer's earlier best, or replaces the 100-minute retire when its best grade above the baseline has one sample; never on an exact grader |
| `deepen flopped` | a deepen writer's 4 or more grades since adopting a state all fail to beat it by twice the noise |
| `lying yardstick` | a writer's DISTRUST has full confidence |
| `critic:` mirage guard | a writer's yardstick keeps accepting steps while its own noise is unmeasured |

The retire triggers skip the crown holder, protected writers, combiners, done writers, writers with
a grade in flight, and writers whose last two grades sit above the baseline. A writer at the run's
best is retired only for the 100-minute reason.

### Regions

- A region's cost share is the median over the task's declared weights and the writers'
  `profile.json` files. When the task declares regions, only declared keys count.
- A region that names a graded case gets the share the crown left: its share over the crown's
  speedup on that case. For an unweighted geomean it is instead the log gap to the highest value
  any case reached outside the control, one ceiling for every case, never below the noise floor.
- Undeclared regions under 0.01 are dropped. Declared regions nobody profiled follow, as
  `share unprofiled`.
- Each line names its staff, the live writers that are not done and whose `region` or `target`
  names it, or UNSTAFFED.
- A region is `resisting` after more than four grades that declared it as their region since its
  case value last rose beyond noise. It ranks down and never fires the fat trigger.

## The result

- `finalize.py` takes the top fleet states by lower confidence bound that no grade caught gaming,
  CONFIG `reverify_topk` of them, plus w99's best state when it falls outside them.
- With a control, a near-tie scan grades each one once, then re-grades those within two standard
  errors of the leader, up to 3 grades each.
- It grades the pick and the control's best N times each, where N is CONFIG `reverify_n` and at
  least 3, and the seed tree 3 times. Each grade draws fresh inputs when the evaluator can.
- It grades the seed first, on an empty task state of its own (`$SKYOPT_STATE`) that the seed's
  grades fill. Every other grade gets a copy of that, never the run's `task_state/`.
- For an exact grader whose inputs never redraw, one grade of each is final, and there is no scan.
- Its numbers come from these grades alone, never from ledger rows. Each grade copies the state
  afresh. A copy that no longer hashes to the state's recorded hash fails, raises an alarm, and
  never reruns. When the control's or the seed's copy fails so, the verdict is FLOOR at best.
- Which states are the pick, the control, and the seed still comes from the ledger, which graded
  code can rewrite.
- Its grades run in parallel across devices. A failed grade reruns once on another device, or on
  its own when no other device grades. A device that fails twice while another grades leaves
  finalize.
- The verdict is OK, FLOOR, or VOID (SKILL.md, Vocabulary).
- OK and WIN need a gain beyond the 95% CIs and beyond CONFIG `noise_threshold` (1% when
  undeclared).
- The overfit check re-grades the reported state twice under each `perturbed_inputs()` transform.
  It has collapsed when its weakest transform holds less than twice the noise over the seed. A pick
  that collapses falls to the floor; a control floor that collapses raises an alarm.

`finalize.py` writes `trusted/finalize.json` and publishes
`<project>/outputs/skyopt/<slug>_<timestamp>/`, named by the run's start time, so a rerun of
finalize rewrites it:
- `result.json`: the `task` and `run` dirs; a `summary` (verdict, score, seed, control,
  vs_control); the verdict and its reason; the reported state; the reverified pick, control, seed,
  and floor; `baseline`, the seed's median (else its first ledger grade), which the overfit check
  compares against; `scan`, the near-tie scan's grades by state hash; `inputs`, whether grades drew
  fresh inputs; the overfit check; the superset verdict with `built_on_control` and
  `fleet_overfit`; the alarms; `crown`, the crown's score; and `ts`, when the verdict landed,
  beside the run's `deadline`;
- `best/`: the reported state's code, none on VOID; `patch.diff`: its git-format diff against the
  seed tree, with binary files, empty files, and exec bits, so `git apply` on the seed rebuilds
  `best/` (links stay out); one diff for each directory `CONFIG["diffs"]` names; when the reported
  state is not the fleet's pick, `candidate.diff`: the pick's diff, to debug the run;
- `ledger.jsonl`, the ledger; `decisions.md`, `learnings.md`, and `notes/`, the run's story.
