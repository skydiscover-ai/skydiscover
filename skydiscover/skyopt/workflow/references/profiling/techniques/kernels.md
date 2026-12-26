---
name: kernels
description: >-
  Kernel techniques across GPU, TPU and Trainium: substrate per op class, code-generation paths,
  best-known recipes, megakernels on every vendor, launch overhead, low-precision formats,
  comm/compute overlap. Read before writing or replacing a kernel.
---
# Kernel techniques

Choosing substrate, technique, format and measurement; profiler commands and per-chip levers are in
hardware/<backend>.md.

## Pick the substrate

Run the best-known kernel for your op class first: it is your yardstick.

| Backend | GEMM | Attention | MoE | Norm, reduction | Comm overlap |
|---|---|---|---|---|---|
| Hopper sm_90 | cuBLASLt, CuTe DSL, DeepGEMM | FA3 | DeepGEMM grouped, DeepEP | QuACK, Liger | NCCL symmetric, Flux |
| Blackwell sm_100/103 | cuBLASLt, CuTe DSL, Gluon, TK 2.0 | FA4, FlashMLA | DeepGEMM Mega MoE | QuACK | DeepEP, `symm_mem` |
| RTX sm_120 | `mma.sync` block-scale, TileLang | FA4 sm120 | FlashInfer | QuACK | - |
| AMD MI300/MI355 | hipBLASLt, AITER (tuned CSV), HipKittens, Gluon | AITER (FlyDSL, ASM, CK-Tile), HipKittens | AITER fused MoE, CK-Tile, MORI | HipKittens | RCCL zero-CU |
| TPU | Pallas | tokamax | tokamax | Pallas | collective matmul |
| Trainium | NKI | NKI Library | NKI Library | NKI | `nki.collectives` |

- NVIDIA extras: nvMatmulHeuristics ranks CUTLASS configs; `torch.nn.functional.scaled_mm` and
  cuBLASLt block scaling for FP8/FP4; FlashInfer for serving attention and fused MoE.

| DSL | Runs on | Pick when |
|---|---|---|
| CuTe DSL (CUTLASS 4.8) | NVIDIA to Rubin | peak tensor cores from Python; beta, pin the version |
| Triton 3.8 | NVIDIA, AMD | quickest tile kernel |
| Gluon | NVIDIA, AMD | Triton plateaued: own layouts, async copies, warp specialization |
| Helion 1.5 | NVIDIA, AMD | PyTorch semantics; autotune ~10 min per shape |
| TileLang 0.1.15 | CUDA, ROCm, Metal, CPU, Ascend | one source, many backends |
| ThunderKittens 2.0, HipKittens | Hopper-Rubin; CDNA3-4 | C++ tiles; avoid TK on Ampere |
| FlyDSL 0.4 | AMD gfx942, gfx950, gfx1250 | CuTe-style layout algebra from Python; AITER's GEMM and MoE kernels need it |
| CK, CK-Tile | AMD | C++ tile templates (Problem + Pipeline + Epilogue); tile_engine sweeps instances per shape |
| cuTile | Blackwell, Ampere/Ada | not Hopper; driver r580+ |
| Pallas | TPU; Hopper/Blackwell (Mosaic GPU) | JAX stacks |
| NKI | Trainium, Inferentia | instruction-level control |

- Triton 3.8 ships a Triton-to-Gluon translator (AMD, Hopper) for stuck kernels; its FpSan proves a
  variant computes the same floating-point expression.

Read what each path emits before tuning it:

| Path | Dump the generated code |
|---|---|
| CUDA C++ | `-lineinfo`, `--resource-usage`, `-Xptxas -warn-spills`; SASS and live registers: hardware/nvidia-gpu.md |
| CuTe DSL | `CUTE_DSL_KEEP=ptx,sass` (or `all`; `CUTE_DSL_DUMP_DIR`), `CUTE_DSL_PRINT_IR=1`; `CUTE_DSL_COMPILER_OPT='warnings{nvvm},remarks{nvvm}'` flags mbarrier and tcgen05 misuse, `remarks{ptx}` spills |
| Triton, Gluon | `TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR=d` (every stage, PTX or AMDGCN); edit one stage, rerun with `TRITON_KERNEL_OVERRIDE=1 TRITON_OVERRIDE_DIR=d TRITON_ALWAYS_COMPILE=1`; `kern.warmup(*args, grid=g)` returns `.asm`, `.n_regs`, `.n_spills`; AMD MIR: `TRITON_DUMP_MIR`, `TRITON_SWAP_MIR` |
| HIP | `hipcc --save-temps -g` (`.s` with `.vgpr_spill_count`); `llvm-objdump --offloading` (roc-obj is deprecated); `GPU_DUMP_CODE_OBJECT=1` |
| FlyDSL, CK-Tile | `FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=d` (`22_final_isa.s`); tile_engine builds one `.so` per config |
| Pallas | TPU `pallas_call(debug=True)`, `--xla_mosaic_dump_to`; Mosaic GPU `MOSAIC_GPU_DUMP_TO=<existing dir>` (PTX, ptxas spills, SASS) |

- Triton main stopped fusing mul+add into FMA by default on 2026-09-23 (after 3.8.0):
  `enable_fp_fusion=True` or `TRITON_DEFAULT_FP_FUSION=1` restores it.
  `TRITON_INSTRUMENTATION_MODE=consan` checks shared- and tensor-memory races. JAX 0.11.0 deprecated
  the Pallas Triton backend.

## Best-known technique by op class

GEMM

- Waves = tiles / SMs (B200 148). Under 1 or 1.0-1.5: stream-K (CUTLASS example 74 on SM100) or a
  persistent kernel with CLC (below).
- Hopper: ping-pong when the tensor pipe idles during epilogues; cooperative when registers cap tile
  size. WGMMA: M multiple of 64, N multiple of 8 up to 256; FP8 needs K-major A and B.
- Blackwell: start at M=128, N >= 128 (MMA shapes, TMEM and cluster limits: hardware/nvidia-gpu.md).
  Double accumulation in TMEM: ~+100 TFLOP/s on large BF16.
- Implicit orderings: TMA write + mbarrier complete-tx, then `try_wait` in the thread issuing
  `tcgen05.mma`, is already ordered; adding `tcgen05.fence::after_thread_sync` +
  `fence.proxy.async.shared::cta` cost 20-30 TFLOPs. `tcgen05.cp` then `tcgen05.mma` from one thread
  is pipelined; merging them gave ~10% on NVFP4.
- Shared memory (Mosaic GPU): (8, 64) tiling plus a 128-byte swizzle avoids bank conflicts.
- AMD: no producer waves; 8-wave ping-pong or 4-wave interleave, XCD-aware tile order
  (hardware/amd-gpu.md).

Attention

- Hopper (FA3): warp-specialized TMA/MMA, ping-pong matmul and softmax, block FP8 with Hadamard.
  Bar: 75% of H100 peak (740 TFLOPs FP16). Time FA3 with CUDA 12.8+.
- Blackwell: FA4 (`flash-attn-4[cu13]`) has GQA packing, paged KV, block sparsity, split-KV and MLA.
- FlashMLA (MLA, token-sparse) is SM100/103 only since 2026-09-30; Hopper pins commit ba89a34. B200
  bars: dense 1460 fwd / 1000 bwd TFLOPs, sparse 1350 prefill / 1024 decode.
- Serving: FlashInfer (cascade attention for shared prefixes, POD-Attention for mixed batches);
  pre-install its cubins before timing.
- AMD: flash-attn defaults to CK; HipKittens wins 1.2-2.4x on d=64 attention, GQA backward and
  memory-bound kernels (and reaches 1605 TF on MI355X BF16 GEMM).
  - AITER `flash_attn_func`: FlyDSL, then ASM `fmha_v3` (bf16, head dims 128 or 192/128, no bias,
    dropout or sliding window, seqlen_q > 128), else CK-Tile (decode, other head dims, soft cap,
    sinks). Bars (bf16, b4, 64/8 heads, s 8192, d 128): forward MI300X 592, MI355X 1320 TFLOPs;
    backward 512, 1124.

MoE

- Grouped GEMM (DeepGEMM) groups on M only: contiguous layout (segments aligned to
  `get_mk_alignment_for_contiguous_layout()`) for prefill; masked layout for CUDA-graph decode.
- Decode: weight-major beats token-major. MonoMoE puts tokens on N and splits CTAs over expert
  weights: up to 1.54x over vLLM's Triton grouped GEMM (H200).
- Fused dispatch + GEMMs + combine (DeepGEMM Mega MoE, SM100): 1.6-2.0x at batch 1, 1.6x at large
  batch; TRT-LLM backends `MEGAMOE_DEEPGEMM`, `MEGAMOE_CUTEDSL`.
- Schedule statically for batch-1 MoE; dynamic on-GPU scheduling pays only for routed MoE at >= 128
  tokens.
- Give each expert GEMM >= 2 waves of tiles per communication minibatch.
- Pull dispatch beat push under expert imbalance (up to +29% NVLink use); count link bytes with ncu.
- AMD: AITER fused MoE picks ASM 1-stage or CK 2-stage per shape (`gemm_moe_tune.py`; tune at
  power-of-two token counts). CK-Tile fused MoE runs sort, both group GEMMs and top-k weighting in
  one kernel (1.5-2x vLLM's Triton MoE); use BF16, since fp16 gate+up accumulators overflow.

Normalization and elementwise

- QuACK recipe: coalesced 128-bit loads (8 BF16), then reduce registers -> warp -> block (smem) ->
  cluster (DSMEM). Bar: ~90% of HBM peak (3.01 of 3.35 TB/s on H100) for reduction dims > 4k.
- At ~2/3 of peak: count loads and stores per element (torch.compile softmax: 2 loads + 1 store) and
  look for spill `LDL` in SASS.
- Fuse linear + loss in chunks; never materialize [tokens, vocab] logits (Liger
  FusedLinearCrossEntropy).

Reductions and scans

- Reduce at the fastest tier holding the data (H100 TB/s: registers >100, smem 20-30, L2 5-10, HBM
  3.35).
- Top-k and sampling: FlashInfer sorting-free Top-K/Top-P; TileLang's DeepSeek V3.2 top-k (~1.9x).
- Linear-attention and delta-rule scans: TileLang LinearAttention; tokamax gated deltanet.
- References: float64, reduced along the contiguous axis (NumPy pairwise-sums only there).

## Monokernels and megakernels

One persistent kernel runs a layer or whole forward pass as an on-GPU interpreter: prebuilt per-SM
instruction queues, global-memory counters for dependencies, warp roles for load, compute and store.

What exists (fixed shapes, decode first):

- NVIDIA: Hazy Megakernels (MegaKittens `@megakittens.compile()`, mk-v2 branches, B200/B300, static
  shapes); Mirage MPK; MegaTritonKernel (Triton-distributed); vLLM K3
  `decode_backend: latency_specialized` (GB300 layer 130 → 69 us); SGLang's sgl-nvidia-mega plugin
  (`--enable-nvidia-megakernel`); FlashInfer MonoMoE (sm_90a, batch <= 8) and MegaMoE (SM100a/103a).
- AMD: Fleet (MPK on MI350X, one scheduler per XCD; Qwen3-8B batch 1 6.82 vs 10.51 ms eager vLLM);
  vLLM `moe_backend="aiter_mega_moe"` (gfx950, DP+EP over MoRI) and, on main after 0.32.0,
  `KernelConfig.monokernel=True` (DeepSeek-V4.1, MI355X); Kog's MI300X monokernel. vLLM's
  specialized-decode RFC puts a model's monokernel in
  `vllm/models/<model>/<vendor>/specialized_decode/mono/`: GLM-5.2-MXFP4 at TP8 on MI350X cuts a
  graphed decode step from ~2,459 kernels to ~210 (75 monokernels, one per MoE layer): 2.31x per
  token at batch 1, 2.85x with FP8 attention, 1.51x at batch 8.
- TPU: Inferact tpu-megakernels (one grid-less `pallas_call` per decode step; Kimi K3 on 16 TPU v7
  709 vs 452 tok/s on 16 GB200, with speculation); tpu-inference fused EP MoE; RPA v3 with the KV
  write fused.

When they win

- Floor = weight bytes / HBM bandwidth; boundary cost = kernels x ~5 us (0.8 us per graphed B200
  launch). Large boundary share: megakernel. Small: cut bytes.
- Batch-1 decode, small models: Llama-1B at 78% of H100 bandwidth; MPK up to 1.7x, less on big
  models; agent-built ones reach 50-86% MBU. TPU v7: ~1.4-2x GB200 at batch 1-8 without speculation.
- Smaller GPUs: W8A16 megakernels beat graphed cuBLAS at batch 1 (L4, L40S, RTX 5090).
- MoE monokernels pay at <= 8 tokens per GPU (MonoMoE, H200: 32-36% of inter-token latency, 8% at
  32).

When they lose

- Build the CUDA graphs + PDL baseline first: Hazy's Llama-1B megakernel beat it by only 0.7% (H100)
  to 4.6% (H200).
- A100/H100: cross-SM sync outweighs short per-layer time (AutoMegaKernel trailed cuBLAS).
- Registers are fixed at the heaviest task's need (check `launch__registers_per_thread`); set them
  per warp role (Hazy: 104 consumer, 64 other; `setmaxnreg.{inc,dec}`). AMD cannot move registers:
  Fleet runs 1 wave per SIMD, and its lead over vLLM (hipBLASLt GEMMs) is 1.06x at batch 32, gone by
  64.
- Shapes: a 9th sequence in a batch of 8 cut MPK's bandwidth use ~44% (H100): test sizes just above
  powers of two. Routing skew slows fixed-placement MegaMoE 7.3-41%.
- Multi-node RDMA: a fence per tile drains proxy NIC pipelines, up to 10x slower; put all, then
  fence once per remote PE (Perseus, up to 10.3x).
- Dynamic shapes: bucket to powers of two, or use symbolic task graphs (ETC).
- AMD: XCD-unaware ports lose 1.27-1.30x at larger batch; put same-weight-tile workers on one XCD.
- TPU: the lead narrows with batch; tpu-inference `fused_ep_moe` lost to tuned GMM on
  Qwen3-Coder-480B FP8 (1.23 vs 1.61 req/s): A/B both.

Design rules

- Static per-SM queues for short instructions (dynamic ran dense TP layers at 0.82-0.89x). An atomic
  global queue pays only for ~100 us instructions: -1.9% at batch 1024, +14.2% at 8192.
- Pre-assign predictable tasks (GEMV, GEMM tiles); dispatch attention and experts dynamically.
- Load the next instruction's operands during the current store (gap 10.2 -> 3.4 us).
- Size each op's grid to a multiple of the worker SMs.
- Without launches, activation round-trips dominate (250 of ~600 us on B200). Cut them, tighten
  fences (loose ones cost >10%), keep data on its B200 die (10 TB/s link vs ~21 TB/s L2; device
  atomics ~250 ns near vs ~430 ns far).
- Spin only on co-resident CTAs: `cudaLaunchCooperativeKernel`, or `__launch_bounds__(N, 1)` with
  grid <= SMs. Hang check: rerun under `CUDA_DEVICE_MAX_CONNECTIONS=1 CUDA_LAUNCH_BLOCKING=1`.
- Build order: one launch, per-SM instruction stream, barrier-free counters (measure: in MPK's
  batch-1 body per-slot counters ran 11-17% slower than one grid barrier), smem page pool. Oracle:
  reference, tolerances, expected per-SM timeline shape.
- AMD cross-XCD: release needs `buffer_wbl2`, acquire `buffer_inv sc1` once an agent spans several
  L2s; count per XCD, then one GPU-scope atomic (Fleet: 25,200 → 1,830 signals). Polling
  NaN-initialized data beat counter barriers (Kog: 0.8-0.9 vs 7.6-7.9 us over 256 CUs).
- TPU: one `pallas_call` without a grid; `pl.run_scoped` per phase;
  `make_async_copy(...).start()`/`.wait()` streams the next layer's weights under MoE and
  communication.
- Audit SASS for loads the compiler hoisted above a spin-wait (vLLM's K3 megakernel shipped one).
- CuTe DSL Task Scheduling (CUTLASS 4.7+) rejects deadlocks and races at compile time.

How to profile one

- Stamp `%globaltimer` (ns, comparable across SMs) and `%smid` per event; `clock64` only for
  intervals within one SM (it wraps); AMD `wall_clock64()` and XCC_ID (hardware/amd-gpu.md). Buffer
  events in shared memory, flush at teardown, and compile the probe out of the graded build (~0.4%
  cost). IKET ranges (CuTe DSL) end at mbarrier waits, not TMA issue.
- `%globaltimer` ticks every 32 ns on B200: time short stages with `clock64`, calibrated to
  `%globaltimer` at block start and end. SM ids are not contiguous: size buffers by `%nsmid`.
- Triton 3.8.0 `tl.extra.hip.memrealtime()` waits on the wrong counter: inline `s_memrealtime`, then
  `s_waitcnt lgkmcnt(0)`.
- Tracers: Proton `backend="instrumentation"` (NVIDIA, AMD), FlashInfer `profiler.cuh`, Mosaic GPU
  `profile_space`; timelines: ncu `--section PmSampling`, rocprofv3 `--att`, TPU `jax.named_scope`
  markers.
- Per call-site position take the slowest CTA's span, never a median over CTAs; then min or median
  of >= 3 runs at the production grid. A cudaEvent around one task has ~8 us slop.
- Pass: busy fraction >= 0.85, tail spread <= 0.05, timeline within 25% of CUDA-event latency; >= 3
  decode steps (step 1 hang = persistent state re-initialized).
- A/B: >= 2 fresh launches per arm, palindrome order; ~1-1.5% is noise. Co-tenants inflate clock64
  timings unseen (20-140%): check the process list.
- Decode: time the slope (t(80) - t(16)) / 64; report MBU against the weight-bytes floor
  (hardware/nvidia-gpu.md).

## Persistent scheduling and launch overhead

- Launch cost: H100 2.1 us, 1.3 us graphed (graphs cut CPU cost, not the GPU gap); B200 3.8 us
  eager, 0.8 us graphed. Budget = launches x cost against step time.
- Ladder: CUDA graphs, PDL, persistent kernel, megakernel.
- PDL (CC 9.0+): primary calls `cudaTriggerProgrammaticLaunchCompletion()`; the secondary is
  launched with `cudaLaunchKernelEx` + `cudaLaunchAttributeProgrammaticStreamSerialization` and
  calls `cudaGridDependencySynchronize()` before reading. Overlap is not guaranteed: never spin on
  the other's flag.
- The wait (`griddepcontrol.wait`) means full completion of the prior grid: prefetch weights before
  it (CUTLASS example 63; build with `-DCUTLASS_ENABLE_GDC_FOR_SM90` or `_SM100`, run with
  `launch_with_pdl`). Per-head or per-chunk readiness needs in-kernel counters, so a persistent
  kernel. FlashInfer `enable_pdl` and DeepGEMM `set_pdl` are switches. In graphs, check programmatic
  edges survived capture.
- Static tile striding costs nothing but skews when other work holds SMs. Blackwell CLC
  (`clusterlaunchcontrol.try_cancel`) balances in hardware and yields to higher-priority work:
  launch the full grid, loop on try_cancel from one thread, never retry a failed cancel (undefined).
- Triton main (not 3.8.0) adds a `clc=True` launch option on SM100+: write a one-tile kernel, launch
  the full grid (NVFP4 8192²x512 with warp specialization: 1049 → 2146 TFLOP/s). Gluon, Blackwell
  FP16, K=512: non-persistent 616, persistent 829, pipelined 994, cuBLAS 1108 TFLOP/s; at K=4096
  non-persistent wins.

## Low precision

| Format | Element (max) | Block, scale | Bits/value |
|---|---|---|---|
| FP8 E4M3, E5M2 | 448 no Inf; 57344 | tensor or block, FP32 | 8 |
| DeepSeek FP8 | E4M3 | 1x128 act, 128x128 weight, FP32 | ~8 |
| MXFP8, MXFP6 | E4M3/E5M2; E2M3 7.5, E3M2 28 | 32, E8M0 | 8.25, 6.25 |
| MXFP4 | E2M1 (6) | 32, E8M0 | 4.25 |
| NVFP4 | E2M1 (6) | 16, E4M3 + FP32 tensor | 4.5 |

| Hardware | Gain over BF16 | Catch |
|---|---|---|
| H100 | FP8 2x | no MX; FP8 accumulates ~14 bits |
| B200 | MXFP8/6 2x; FP4 4x | FP4 rate needs `kind::mxf4`/`mxf4nvf4` (TN); `f8f6f4` = FP8 speed |
| B300 | FP4 6x | build `sm_100f` to run on B200 and B300 |
| RTX 50 | FP4 = 2x FP8 | no tcgen05: `mma.sync ... kind::mxf4nvf4.block_scale` |
| Rubin | faster FP8, FP4 | MMA_K 64 FP8, 128 FP4; UE5M3 scales |
| MI300X | FP8 = INT8 = 2x | FNUZ FP8 only (±240, NaN 0x80); no FP4/FP6 |
| MI355X | FP8 2x; MXFP6, MXFP4 4x | OCP FP8 only; FP8 x FP4 MFMA at FP8 rate |
| TPU | INT8 2x (v5e, v6e); FP8 2x (TPU7x) | FP8 = BF16 rate on v5p, v6e; Pallas TPU has no FP8 |
| Trn2 | FP8 2x | only with `perf_mode=double_row`, tiles [128, 2, ...] |
| Trn3 | MXFP8 ~3.75x | MXFP4 becomes MXFP8: saves bytes only |

Quantization

- Saturate every cast (`.satfinite`, `__NV_SATFINITE`) or clamp first: unsaturated E4M3 overflow is
  NaN. PyTorch <= 2.11 eager casts don't saturate.
- Round E8M0 scales up, as cuBLAS does (`cvt.rp.satfinite.ue8m0x2.f32`, torchao `RCEIL`). The OCP
  floor rule overflows and clips ~3% of MXFP4 values.
- E8M0 has no zero: give all-zero blocks 2^-127 (DeepGEMM floors amax at 1e-4).
- Tight tolerance: NVFP4 over MXFP4 (scale MSE 0.08 vs 0.72). FP4 outputs need a two-pass or stale
  amax.
- Prefer E4M3 to E5M2 under block scaling, gradients included; E2M3 to E3M2.
- Softmax P: static E4M3 scale 1/448; V per channel.
- Outliers: a Hadamard rotation (FA3 FP8 RMSE 9.1e-3 vs 2.4e-2); blocks <= 256 stay memory-bound.
- Keep the output head, embedding, norms, gating and ~15% of final linears in BF16. Stochastic
  rounding is for gradients (`cvt.rs`: sm_100a/103a/107a).

Layouts

- cuBLASLt Blackwell: `VEC32_UE8M0` (FP8), `VEC16_UE4M3` (FP4), tiled 128x4 layout; row-major is
  silently wrong. Scales dequantize (amax / max); a quantize scale is off by scale². FP4 is always
  TN.
- DeepGEMM: SM90 FP32 scales, NT only; SM100 packed UE8M0. Fuse the FP8 cast and transpose upstream.
- `tl.dot_scaled`: scales [M, K/32] and [N, K/32]; without native MX it runs as BF16, an emulation.
- FP4 under `mxf8f6f4` is padded (TMA `.b4x16_p64`); under `mxf4`/`mxf4nvf4` two per byte.
- Never transpose a quantized MX or NVFP4 tensor: quantize X and X^T from BF16. `float4_e2m1fn_x2`
  transposes bytes, not nibbles.

Accumulation and tolerance

- Hopper FP8 (~2% error at K=4096): promote to FP32 every 128 K with two consumer warpgroups; Triton
  `max_num_imprecise_acc=128`; cuBLASLt `CUBLASLT_MATMUL_DESC_FAST_ACCUM=0`.
- FP8 `mma.sync` accumulates in ~FP22: add each block into a separate FP32 buffer.
- FP32-grade results: cuBLAS BF16x9 (`CUBLAS_EMULATE_SINGLE_PRECISION=1`, CC 10.0/10.3); Triton
  `tf32x3`/`bf16x3` (default tf32 truncates); JAX `precision='highest'`.
- cuBLAS results vary with shape: set `CUBLASLT_MATMUL_DESC_BATCH_INVARIANCE_FLAGS` and
  `NVIDIA_TF32_OVERRIDE=0` before blaming yours.
- `assert_close` defaults are (0, 0) for float8 and rtol 1.6e-2 for BF16: pass explicit tolerances.
- Pre-grade gate: DeepGEMM `calc_diff` = 1 - 2·sum(xy)/sum(x²+y²) in fp64, < 0.001 FP8xFP8, 0.01
  with one FP4, 0.02 FP4xFP4; stress input N(0,1) + N(0,100)·Bernoulli(0.001).

## Communication and compute overlap

- Prove overlap on one nsys timeline: link throughput and SM activity high at once; measure GEMM
  slowdown during the collective. Link baselines (nccl-tests busbw): hardware/nvidia-gpu.md.
- NCCL symmetric windows (`ncclCommWindowRegister` + `ncclMemAlloc`): up to 9x lower small-message
  latency. Register buffers once, on every rank or none. Pin `NCCL_ALGO`, `NCCL_PROTO` for A/B runs.
- Small all-reduce on NVSwitch: `torch.ops.symm_mem.multimem_all_reduce_`; AG+GEMM:
  `fused_all_gather_matmul`; MoE dispatch: `all_to_all_vdev_2d`.
- Free SMs: rings take 16+ SMs, NVLink plus IB SHARP <= 6. Cap `NCCL_MAX_CTAS` when a GEMM starves.
- Zero-SM: copy-engine collectives (`NCCL_CTA_POLICY_ZERO` + symmetric window; AlltoAll, AllGather,
  Scatter, Gather in NVL domains); nsys shows `ce-coll` rows. AMD: RCCL zero-CU
  (hardware/amd-gpu.md).
- Fused GEMM + comm: Flux overlaps up to 96% (1.24x training, 1.66x prefill); async-TP gives ~20-30%
  forward on H100 NVSwitch, little on decode matmuls. Hand-write in Triton-distributed; baseline
  CUTLASS example 65.
- MoE EP: DeepEP V2.5 (NCCL GIN, NCCL >= 2.32.3): `async_with_compute_stream=True`,
  `defer_epilogue=True`, wait where the expert GEMM needs data; `num_sms` is the comm SM budget.
- EP bars: Comet 1.96x per layer; all-to-all 137 us (Triton-distributed) vs 182 us (DeepEP, no
  NVLink) on 32 H800. Send dispatch as MXFP8.
- Inside a persistent kernel, set the comm/compute SM split per layer and shape at runtime (Weave,
  mKernel); green contexts don't give exact splits.
- Device-initiated RDMA that stops scaling past ~4 CTAs is on the proxy path: use NVSHMEM IBGDA.
- TPU collective matmul (v5p, C/W_ici ≈ 2550): at B > 2550, matmul-then-AllReduce wins when D >
  5100; below, when D > 2B.
- XLA GPU: `--xla_gpu_enable_latency_hiding_scheduler=true` plus combine thresholds near gradient
  sizes.

## Sources

- CUTLASS (CuTe DSL, Blackwell docs, examples): https://github.com/NVIDIA/cutlass
- Triton (README knobs, Proton, Gluon): https://github.com/triton-lang/triton
- FlashAttention (FA3, FA4): https://github.com/Dao-AILab/flash-attention
- DeepGEMM: https://github.com/deepseek-ai/DeepGEMM
- FlashInfer: https://github.com/flashinfer-ai/flashinfer
- QuACK memory-bound kernels:
  https://github.com/Dao-AILab/quack/blob/main/media/2025-07-10-membound-sol.md
- Hazy Research megakernels: https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
- Mirage Persistent Kernel (MPK): https://arxiv.org/abs/2512.22219
- Fleet (AMD chiplet megakernel): https://arxiv.org/abs/2604.15379
- vLLM specialized-decode (MonoKernel) RFC: https://github.com/vllm-project/vllm/issues/60904
- HipKittens: https://arxiv.org/abs/2511.08083
- AITER: https://github.com/ROCm/aiter
- JAX Pallas: https://docs.jax.dev/en/latest/pallas/
- OCP MX v1.0: https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
- DeepEP: https://github.com/deepseek-ai/DeepEP
