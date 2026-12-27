# Distributed Key-Value Store Specification Benchmark

Rocq specifications of the IDS suite benchmark. Chapar CC, the seventh specification in the paper, is the published Chapar specification (Lesani et al., POPL 2016) and is not included.

These are hand-written benchmark specifications for verified synthesis, revised from the versions in Appendix I of the paper. The guards of each specification define the guarantee it states; a proof is only as strong as its specification. They may contain mistakes; please report any issue.

```
KVStore.v          Framework: semantics, trace inclusion, AlgDef interface
RYW/I_RYW_star.v   Read Your Writes
MW/I_MW_star.v     Monotonic Writes (per key)
MR/I_MR_star.v     Monotonic Reads
CC/I_CC_star.v     Causal Consistency
LCC/I_LCC_star.v   Labeled Causal Consistency
RYW_MW/            Read Your Writes + Monotonic Writes (composition)
tests/             Checks on the read guards
```

## Build

```
make
```

Requires Coq 8.18 or later.

Assumption: identifiers are unique within a client program (Fig. 10). The framework does not check this.
