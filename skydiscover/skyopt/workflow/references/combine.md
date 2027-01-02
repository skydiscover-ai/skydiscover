# Combine

Disjoint wins can stack. Only a merge that holds on the real grade proves they do.

## The lead: combine early

- Only a merge or a cross-seed can beat the best single writer.
- Fire a combiner on each `combine starved` trigger. Its wins edit different seed lines, so their
  gains can stack.
- Never wait for the endgame or a plateau. A mid-run merge shows whether wins stack while there is
  still time to fix a dropped one.
- Seat it with the command the trigger prints:
  `<python> -m skydiscover.skyopt.seed <run> <id> --from <strongest-hash> --peers <h1>,<h2>`. The
  base is the strongest state; the peers are the complementary wins. Then spawn a writer on it.
- Use ledger hashes, not worker ids from memory: the win you mean is a state, not a person.
- A combiner needs its own device. Use a free one, with up to two combiners above the pool; a CPU
  run keeps one core set free for this.
- With no free device, retire the weakest writer and give the combiner its device. Never retire the
  crown holder, a combine parent, a protected writer, or one mid-confirm.
- With no writer to retire, hand one parent's win to the other with `seed.py --peers` (SKILL.md,
  Seeding).
- Seat a fresh combiner for each new disjoint win: progressive merges beat one merge at the end.
- Take the strongest writer per distinct family as a parent, and never the same state twice.
- Refire one peer set at most twice. Skip a combine whose grade budget does not fit before the
  wind-down: one grade for the unfused base plus three per folded peer, (parents − 1) × 3 + 1.
- Prefer complementary work over stacking the top scorer, and keep approaches spread.
- Check that the merge beat each part on the real grade. For a dropped win, re-brief or redo.
- Control states may seed or peer a combine; the control itself is never briefed or touched.
- A combiner with nothing left to fold is a writer again: re-brief it onto open headroom, or wind it
  down.

## The combiner

You are a writer briefed to combine, and `peers/` holds 2+ wins.
- Merge; do not scout. Scout fresh only after the merge holds. Your target is "integrate peers
  X+Y+Z".
- Record the plan in notes.md before merging: `combine_plan: {"peers": [...], "wins": [{"peer",
  "file", "what"}], "yardstick": "how it watches every folded-in part"}`.
- You start from the strongest parent. Diff each peer against `<run>/trusted/seed_tree/`, the
  common origin: hunks your base already has are shared lineage, and the rest is that peer's win.
- Fold one peer at a time when grades are cheap enough: then a failed grade names the peer that
  broke the merge.
- Reconcile the files two peers touched so each gain survives. A mechanical union silently drops
  wins.
- Extend the yardstick to watch everything merged before you fold, not after a grade disappoints: a
  merge can speed one part while breaking another.
- Keep each folded idea only if it beats your starting score, and the merge only if it beats each
  parent: compare medians of three grades, or one grade on an exact grader.
- After the grade budget above with no lift over the best parent, say so in `ask` and stop.
- If a win will not fold, say so in notes.md and in `ask`. Never hide a dropped win: the grade
  shows it anyway.
