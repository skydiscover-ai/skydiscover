# Distributed Key-Value Store Specification Benchmark

Rocq specifications of the IDS suite benchmark. Chapar CC, the seventh specification in the paper, is the published [Chapar](https://github.com/rocq-community/chapar) specification (Lesani et al., POPL 2016) and is not included here.

These are hand-written benchmark specifications for verified synthesis; Appendix I of the paper gives them in mathematical form. The guards of each specification define the guarantee it states. Please report any issue on GitHub.

```
KVStore.v          Framework: semantics, trace inclusion, AlgDef interface
RYW/I_RYW_star.v   Read Your Writes (per key)
MW/I_MW_star.v     Monotonic Writes (per key)
MR/I_MR_star.v     Monotonic Reads (per key)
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
