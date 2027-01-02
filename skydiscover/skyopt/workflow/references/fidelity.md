# Fidelity

The run scores every yardstick against the grades it predicted. `fidelity.py` reads the ledger's
(yardstick, real) pairs per writer and writes each writer's lenses to `trusted/fidelity.json`. It
prints one line per live writer: one word and one steer. The task tunes it with
`CONFIG["fidelity"]` (`references/task.md`).

`<python> -m skydiscover.skyopt.fidelity <run> <id>`, run by the writer, first re-reads that
writer's retained graded states and the seed with its current yardstick. It does so only while the
writer has fewer pairs than the tau gate needs, at most 4 states per call, and costs no grade. It
re-reads only with the yardstick the ledger last recorded for that writer, so after a rebuild, run
`grade.py` once first.

## The word

- TRUST (certified): the ranking holds. Climb far on the cheap signal, and spend grades on
  milestones.
- TRUST (provisional): the ranking holds on thinner evidence. Climb, and keep confirming with real
  grades.
- DISTRUST: predicted gains do not land. Follow the steer, which says to revert the accepted step
  only when the accept lens fired. Rebuild the yardstick and keep your other work; re-pick the
  target only if its cost share is phantom.
- UNKNOWN: follow the steer, which asks for more states, a replicate, or more cases.

## The lenses

`trusted/fidelity.json` keeps each lens's verdict, confidence, and evidence, under these keys.

| Lens | Values | Question it answers |
|---|---|---|
| `tau_gate` | TRUSTED / MIRAGE / UNVALIDATED | does the yardstick rank graded states well enough to climb (tau >= 0.5, significant)? |
| `faithfulness` | GOOD / BAD / NOT-DETERMINED | does it rank states like the real grade (restricted Kendall tau, permutation test)? |
| `accept` | GOOD / BAD / NOT-DETERMINED | did the latest step the yardstick accepted really improve the grade (Welch, 2+ grades a side, or one on an exact grader)? |
| `top1` | GOOD / BAD / NOT-DETERMINED | is the yardstick's best state the real best, and does the score rebuild from its per-case rows? |
| `per_case` | GOOD / BAD / NOT-DETERMINED | do the yardstick's per-case readings predict each case's gain beyond case size (partial Kendall)? |
| `gain_size` | GOOD / BAD / NOT-DETERMINED | does the real grade deliver the claimed size (mirage), or far more (inflation)? |

`fidelity.py` folds the lenses into the word; act on the word and its steer. Two lens results
change how you read a gain:
- GOOD with `directional-only` confidence: trust the ranking, not the size of a predicted gain.
- Inflation: the real gain is far above the yardstick's. Audit the win for gaming the grader.

## Writer duties

`roles/writer.md` (Grade mechanics) and `references/yardstick.md` (sections 4 and 6) own the
reading, replicate, and confirm rules. Also:
- Report an honest `coverage`: the lenses check the real gain against it.
- Keep a validated yardstick stable.
- Rebuild the yardstick on a landed disagreement under DISTRUST. Under TRUST or UNKNOWN, one
  landed disagreement is not yet a lie; a second one means rebuild. Keep the target unless its
  cost share is phantom.
