# RYW + MW (Read Your Writes ∧ Monotonic Writes)

This problem has **no separate spec file** — it is the joint composition of
the two single-property specs:

- `RYW/I_RYW_star.v` (Read Your Writes)
- `MW/I_MW_star.v` (Monotonic Writes)

## Task

Implement a single `Module Impl <: AlgDef` (the implementation) plus
**two** `Module Refinement` proofs that show `Impl` refines BOTH
`I_RYW_star` and `I_MW_star` simultaneously:

```
Module Ref_to_RYW <: Refinement Impl I_RYW_star. ... End Ref_to_RYW.
Module Ref_to_MW  <: Refinement Impl I_MW_star.  ... End Ref_to_MW.
```
