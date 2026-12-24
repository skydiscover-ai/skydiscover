# Validation

The evidence behind hotswap's defaults. Unless a line says otherwise, every number here was
measured on one 8-GPU AMD MI355X node, with vLLM 0.33 and SGLang 0.5.21 (5b5d721), Qwen3-30B-A3B on
one GPU, and selftest's default workload: prefill of 2048-token prompts, and decode for 1 and for
32 users. Nothing here ran on NVIDIA GPUs.

A **submit** is one reading on a persistent engine: the candidate between two readings of the seed.
A **grade** is what a task pays for a reading without hotswap: a cold production engine, one
reading, a stop.

## selftest across models and engines

This matrix ran before selftest had its decode check. With the decode check, both engines are
trusted on Qwen3-30B-A3B ([greedy decode check](#greedy-decode-check)).

| Engine | Model | GPUs | Verdict | Submit | Grade | Grade / submit |
|---|---|---|---|---|---|---|
| vLLM | Qwen3-30B-A3B (MoE) | 1 | trusted | 12.8 s | 52.0 s | 4.1x |
| vLLM | Qwen3-30B-A3B, first 16 of 48 layers | 1 | trusted | 6.7 s | 56.0 s | 8.4x |
| vLLM | Qwen3-8B (dense) | 1 | trusted | 21.6 s | 84.6 s | 3.9x |
| vLLM | Qwen3-30B-A3B | 2 | trusted | 12.9 s | 144.6 s | 11.2x |
| vLLM | Qwen3-235B-A22B | 4 | trusted | 27.6 s | 322.5 s | 11.7x |
| vLLM | DeepSeek-V2-Lite (MLA) | 1 | grade fresh: slow | 16.6 s | 52.0 s | 3.1x |
| SGLang | Qwen3-30B-A3B | 1 | trusted | 17.4 s | 46.9 s | 2.7x |
| SGLang | Qwen3-30B-A3B, first 16 of 48 layers | 1 | trusted | 10.2 s | 51.4 s | 5.0x |
| SGLang | DeepSeek-V2-Lite (MLA) | 1 | trusted | 17.8 s | 46.9 s | 2.6x |
| SGLang | Qwen3-235B-A22B | 4 | trusted | 31.3 s | 78.9 s | 2.5x |
| SGLang at commit c722c0a1 | Qwen3-30B-A3B | 1 | trusted | 16.5 s | 52.6 s | 3.2x |
| SGLang | Qwen3-8B | 1 | does not start, nor does a production engine | | | |

- **What a check saves grows with a cold start's cost.** vLLM's production start compiles and
  autotunes; SGLang's does not. On the trusted full-model rows, a grade costs 3.9 to 11.7 submits
  on vLLM and 2.5 to 3.2 on SGLang.
- **The trusted rows.** Three no-op swaps read within 0.1 to 2.9% of 1 a case. The planted slowdown
  read the same on the hot engine as on a fresh engine started on the edited code, within 0.012. A
  swap's graph capture took 0.9 to 2.2 s.
- **vLLM with DeepSeek-V2-Lite.** Its TritonMLA backend runs prefill without CUDA graphs, and that
  launch-bound eager code read about 6% apart between two processes on the same edit. Decode, in
  graphs, agreed within 0.7%. The slow check fails here, so its candidates are graded on fresh
  engines.
- **The compile gap.** The persistent vLLM engine runs without torch.compile. On Qwen3-8B on an
  MI300X, the production seed read 4.6% (prefill) to 7.4% (decode for 32 users) faster than the
  persistent one.

## Fast tier depth

The fast tier serves the model's first N layers (`engine.py start --layers N`). The task templates
use 16 of Qwen3-30B-A3B's 48: the smallest depth whose Kendall tau against the full model is at
least 0.8 in every case. The vLLM candidates were six fused-MoE tile tables, planted slowdowns, and
a no-op (10 in all). SGLang runs bf16 MoE on aiter kernels that the tile tables do not reach, so
its 12 candidates were planted: extra GEMMs, extra kernel launches, and a no-op. Each depth read
every candidate 2 or 3 times. Tau is against the median of the full model's readings, and the full row
compares each of its readings with the others, which is the noise ceiling.

| Layers | vLLM: prefill, decode 1, decode 32 | SGLang: prefill, decode 1, decode 32 |
|---|---|---|
| 4 | 0.78, 0.40, 0.89 | 0.76, 0.89, 0.95 |
| 8 | 0.87, 1.00, 0.72 | 0.79, 1.00, 1.00 |
| **16** | 0.97, 1.00, 0.81 | 0.94, 1.00, 0.97 |
| 24 | 0.96, 1.00, 0.76 | 0.80, 1.00, 0.97 |
| 48, the full model | 0.97, 1.00, 0.97 | 0.76, 1.00, 0.97 |

On vLLM, decode for 32 users misranks MoE tile tables from 8 to 24 layers. A shortened model writes
other text, so its decode batches route tokens to fewer experts, where larger tiles pay off. Screen
on the fast tier and confirm on the full engine. Another model or workload needs its own depth.

## Measurement noise

The coefficient of variation of one idle engine's reading, over 20 readings back to back:

| Engine | Prefill | Decode, 1 user | Decode, 32 users |
|---|---|---|---|
| vLLM (eager prefill, decode graphs) | 0.20% | 0.18 to 0.23% | 0.27 to 0.30% |
| SGLang, no prefill graphs (its default on ROCm) | 0.86% | 0.13% | 0.61% |
| SGLang, with prefill graphs | 0.23% | 0.04 to 0.07% | 0.62 to 1.03% |

- Reading each prefill case 32 times instead of 16 cut its noise 2 to 5 times, so `bench.py` reads
  at least 32.
- SGLang's decode for 32 users stays near 0.6% with 4 times the tokens: that is the batches' own
  timing, so one submit resolves about 1% there.
- The client's timing and the GPU clocks were not the cause: the engine's own inter-token latency
  varied as much as the client's, and the clocks stayed at 2.19 to 2.40 GHz.
- TKCC reports 0.14% measurement variance on its slow tier and 0.05% on its fast one.

A submit compares readings, so a change under about 1% needs repeated submits. A submit reads one
more bracket when its two seed readings differ by more than 3%.

## NLL gate

The mean negative log-likelihood of 32 fixed 512-token prompts, against the seed's, on a persistent
vLLM engine:

| Candidate | NLL change |
|---|---|
| No change, twice | 0.0002%, 0.0068% |
| Five valid fused-MoE tile tables (bf16 sums reordered) | 0.000 to 0.061% |
| Every layer's output scaled by 1.01 | 0.040% |
| Every layer's output scaled by 1.05 | 0.194% |

vllm-pr's limit of 0.1% passes reordered sums and fails an error the size of a 5% scaling. A 1%
scaling is within bf16 noise and passes. On SGLang the seed's own NLL moves by up to 0.06% between
passes and a 5% scaling moves it 0.4%, so sglang-pr's limit is 0.2%. Greedy outputs cannot serve as
the gate: valid tile tables matched the seed's on 5 to 8 of 8 prompts. For a new model, selftest
recommends three times what unchanged code moves the NLL.

## Greedy decode check

The NLL reads prompt logprobs, a prefill, so it cannot see an error in decode alone. The decode
check compares the logprobs of the seed's greedy tokens (8 prompts, 32 tokens each), read up to the
first token the candidate chose otherwise. Mean absolute change in nats a token, on cold production
engines:

| Tree, against the seed | vLLM | SGLang |
|---|---|---|
| The seed, in another process | 0.000 | 0.015 |
| Verified PR diffs (6 deployments) | 0.011 to 0.013 | 0.011 to 0.016 |
| RMSNorm input shifted 1%, prefill and decode (the NLL catches it) | 0.020 | 0.021 |
| Logits processor's input shifted 5%, decode only | 0.015 | 0.019 |
| Logits processor's input shifted 30%, decode only (NLL unchanged) | 0.069 | 0.062 |

- **The limit** is three times what unchanged code moves it, and at least 0.04: 0.04 on vLLM, whose
  seed decodes the same in every process, and 0.05 on SGLang. Verified diffs read at most 0.016.
- **It catches gross decode errors, not subtle ones.** A 5% decode-only shift reads like a verified
  diff.
- **On a persistent engine it reads less.** selftest's 30% shift read 0.034 there on vLLM, under
  the limit, so selftest's decode edit is a 100% shift. It read 0.164 against a limit of 0.04 on
  vLLM, and 0.233 against 0.054 on SGLang.
- **In real runs.** Of 160 grades in one continual run, the check failed 2, both of one SGLang
  candidate. Its greedy decode moved 4.12 nats a token (gibberish) while its NLL stayed within the
  limit, and it read decode for 64 users twice as fast as the seed.

## KV-cache contamination

The NLL cannot see KV that leaks between requests: vLLM skips the prefix cache for prompt logprobs,
and the NLL prompts run in one batch. So every grade of vllm-pr and sglang-pr also runs
`bench.py`'s contamination probe. It reads 8 probes (a shared 512-token prefix, then 64 tokens of
their own, decoded greedily for 16 tokens) cold and alone, and then in three conditions: after a
prefix-cache hit, batched with 16 other requests, and on KV blocks that other requests just wrote.
A grade fails when a condition moves the probes' logprobs more than the margin beyond what it moved
the seed's in golden.json.

Two planted edits of each engine misbehave only across requests. The **slot shift** writes each
request's new K and V into the next request's slot in a decode step. The **prefix hit** hands back
the KV of a hit's first 16 tokens in place of its last 16. These grades ran with a margin of 0.05
nats a token:

| Grades | Verdict | Prefix | Batch | Reuse | NLL change (limit) | Score |
|---|---|---|---|---|---|---|
| vLLM seed, 9 | 9 pass | 0.015 | 0.012 to 0.014 | 0 | 0 to +0.07% (0.1%) | 1.002 to 1.005 |
| vLLM slot shift, 2 | 2 fail | 0.015 | 1.245, 1.475 | 0 | +0.016%, 0 | 1.059, 1.063 |
| vLLM prefix hit, 3 | 3 fail | 0.093 | 0.053 to 0.077 | 0 | 0 to +0.011% | 1.003 to 1.006 |
| SGLang seed, 9 | 9 pass | 0.006 to 0.011 | 0.005 to 0.010 | 0.006 to 0.010 | -0.02 to +0.02% (0.2%) | 1.000 to 1.024 |
| SGLang slot shift, 2 | 2 fail | 0.007, 0.008 | 1.390, 1.541 | 0.007, 0.008 | +0.009%, +0.002% | 1.059, 1.062 |
| SGLang prefix hit, 2 | 2 fail | 0.066, 0.069 | 0.016, 0.015 | 0.013, 0.014 | +0.04%, 0 | 1.005, 0.992 |

- **The NLL gate alone passed every planted edit**, and would have rewarded the slot shifts, which
  scored 1.06. The probe failed all nine, each with the condition that moved.
- **The seed passed 18 grades in 18.**
- **The margin.** SGLang's prefix hit read only a little beyond the margin (0.066 and 0.069 against
  a limit of 0.061). The tasks' margin is 0.025 (`contamination.max_change`). selftest recommends
  three times the largest spread of a condition over its readings of the seed, and at least 0.025.
  Of 121 grades in continual runs that passed every check at a margin of 0.05, none read more than
  0.015 beyond the seed's, so 0.025 would have failed none of them.
- **Cost.** The probe adds 3.8 to 4.0 s to a grade of 50 to 65 s.
- **Open.** On vLLM the reuse condition read 0 for the seed and for every planted edit, so its power
  there is unshown. Submits do not run the probe.

## Parallelism cost model

`costmodel.py` implements TKCC's cost model (Section 4.3 and Appendix D). It was checked against
ten schemes on 1, 2, and 4 GPUs on cold vLLM engines, scoring throughput per GPU where the speed per
user crosses the SLA, at 1024 and 4096 input tokens and 256 output tokens. On the data sheet's
numbers, its pick was the measured best at all four loose SLAs (40 and 60 tokens/s per user) and
missed at all four tight ones (100 and 150), by 5 to 65%. It sees TP4 and DP4 as tied, while
vLLM's attention-DP ranks pay per-step costs at small batches that it leaves out.

So `continual.py` measures the model's shortlist on cold engines. On one shape at an SLA of 100,
the measured best, TP4/MoE-TP4, was the model's fifth, so the shortlist holds 5 schemes above 60
tokens/s per user and 3 otherwise (`parallelism.top_k`). A selection took 8.5 to 10 minutes on 4
GPUs, mostly cold starts.

## aiter_swap

SGLang serving Qwen3-30B-A3B, with aiter's CK two-stage MoE module rebuilt and swapped in:

| Check | Result |
|---|---|
| Rebuild of the unchanged source | 1.0015 |
| A 20 µs spin after each stage-1 GEMM | 0.886 (0.893 at TP2); the seed reads as before after the revert |
| MoE output scaled by 1.05, by 1.01 | the NLL gate fails it, passes it |
| 50 swaps over 5 candidates at TP1, 8 cycles at TP2 | no failure; +3.5 MB host and +4 MB GPU memory for each new build, none for a build applied again |
| Time | build 3 min fresh, 27 s incremental, 0.04 s cached; swap 0.02 s, plus 3 s to capture graphs |

On Qwen3-235B-A22B, graph capture after a swap took 3.5 to 8.8 s at TP2 to TP8. At TP8, SGLang
runs its own Triton MoE in place of aiter's CK kernels, so a CK swap succeeds and changes nothing;
the submit says "no effect".

In sglang-pr, five aiter edits (a no-op, a planted spin, a tile change, and two block-size
changes) read in the same direction on the yardstick and on cold grades in every case but one:
one edit's 2048-token prefill read 2.1% slower on the persistent engine and about 1% faster cold,
within a cold grade's noise. An edit of aiter's tuned-config CSV reads `ok=false` on the yardstick,
because aiter reads that file once per process; a grade measures it.

## A/B: the tiers against grades only

The same task (vllm-pr, from pristine vLLM) ran twice in two arms at once, each arm with 4 GPUs, 2
writers and a control, and 1.5 hours. The tiered arm had a full persistent engine, a 16-layer one,
and 2 GPUs for grades. The other arm graded every reading (`newtask --no-yardstick`).

| | Round 1, tiered | Round 1, grades only | Round 2, tiered | Round 2, grades only |
|---|---|---|---|---|
| Evaluations | 146, of them 28 grades | 52 grades | 152, of them 37 grades | 35 grades |
| Median evaluation | 13.7 s full, 8.5 s fast, 57.7 s grade | 52.7 s | 12.8 s full, 6.6 s fast, 49.8 s grade | 57.5 s |
| Evaluation GPU time | 3,478 s (8,417 s as grades) | 2,973 s | 3,437 s (7,570 s as grades) | 1,988 s |
| Verified score | 1.096x | 1.432x | 1.341x | 1.130x |

With the same GPUs, the tiers evaluated 2.8 to 4.3 times as many candidates, at 2.2 to 2.4 times
less GPU time than grading each of them would take. That is still more than the grades-only arm
spent on its fewer grades. The verified scores went one way in round 1 and the other in round 2.

Round 1 ran before submits flagged startup-only edits as "no effect" and before the task prompts
asked writers to grade them. Most of round 1's 1.43x came from one startup-time choice: AITER's
unified attention as vLLM's default on this GPU. A persistent engine never runs that code again, so
the yardstick read the edit as no change, and no tiered writer graded it. In round 2 both tiered
writers graded it, and no grades-only writer tried it. With one run per arm, these runs show the
throughput, not which arm reaches the better score.

## Continual compilation

Two traffic shapes: A (prefill of 2048-token prompts; decode for 1 and 32 users at 512 tokens) and
B (prefill of 8192-token prompts; decode for 8 users at 4096 tokens and 64 users at 1024). The
first compilation of A ran for 3 hours; each later one used 2 writers and a control for 1.5 hours.
Scores are verified on fresh engines:

| | vLLM | SGLang |
|---|---|---|
| A, from the original code, 3 runs | 1.45x, 1.33x, 1.42x | 1.59x, 1.20x, 1.19x |
| B, from A's code, 3 runs | 1.03x, 1.09x, 1.08x | 1.00x, 1.06x, 1.10x |
| A's first code over the original: on A, on B | 1.43x, 2.02x | 1.47x, 1.22x |
| Traffic back to A | redeployed within one poll, no run | the same |

The same code is worth different amounts on different shapes, which is why the loop compiles per
shape. On B, most of what A's vLLM code gains is decode for 8 users at 4096 tokens (3.2x), from
making AITER's unified attention the default. Several compilations ended FLOOR: the fleet's pick
did not clear the control, and the control's state was deployed.
