# sglang-triage

Shows where an SGLang, vLLM or TensorRT-LLM server spends GPU time, and turns that into
`profile.json`.

The analyzer is SGLang's own `llm-torch-profiler-analysis` skill. For prefill and decode separately,
it prints three tables:

- the kernels that take the most GPU time, and the Python line that launched each;
- work that could overlap;
- known fusions that should apply but don't.

## Get the analyzer

The lead stages it once, before launch, and names its path in each writer's brief. Take it at
commit f82af9c, whose output format `triage_to_profile.py` reads:

```
K=~/.skydiscover/knowledge
REV=f82af9ca17c9a115fd9c1d168c4cc547d1933f93
git init -q $K/sglang && git -C $K/sglang fetch -q --depth 1 https://github.com/sgl-project/sglang "$REV"
mkdir -p $K/sglang-triage
git -C $K/sglang archive "$REV:.agents/skills/llm-torch-profiler-analysis" | tar -x -C $K/sglang-triage
```

Record `REV` in `<run>/research/sources.md`. `$K/sglang-triage/references/` holds the overlap and
fusion catalogs behind the last two tables.

On ROCm, apply the patch in this folder:

```
patch -d $K/sglang-triage/scripts -p1 < <kit>/references/profiling/tools/sglang-triage/rocm-kernel-names.patch
```

It adds ROCm kernel names (hipBLASLt `Cijk_*`, `wvSplitK`, rocBLAS, RCCL, quickreduce, MSCCL++, CK
tile, AITER fused MoE, MFMA) to the kernel families. Without it, upstream files those kernels under
"other", so GEMM and communication time go missing from the tables.

## Run

With your server running on your devices:

```
W=<run>/workers/<id>
T=~/.skydiscover/knowledge/sglang-triage
python3 $T/scripts/analyze_llm_torch_profile.py --framework sglang --url http://127.0.0.1:$PORT \
  --output-dir $W/scratch/prof --profile-workload both \
  --prefill-input-len $INPUT_LEN --prefill-output-len 1 \
  --decode-input-len 1 --decode-output-len $OUTPUT_LEN \
  | tee $W/scratch/triage.txt
```

- Set the four lengths to your task's slow scenario, for example 68000 in and 200 out for a
  long-input summarization task.
- `--framework` also takes `vllm` and `trtllm`.
- If you already have a trace, pass `--input <trace.json.gz>` instead of `--url`.

## Write profile.json

```
python3 <kit>/references/profiling/tools/sglang-triage/triage_to_profile.py $W/scratch/triage.txt \
  --map $W/scratch/regions.json -o $W/profile.json
```

`scratch/regions.json` maps your task's regions to regexes, for example
`{"attention": ["fmha", "attention"], "moe": ["moe"]}`. They are tried in order and
case-insensitively against `kernel | category | python location`, and the first region that
matches takes the row. A row no region matches, or every row without `--map`, goes under its
category, such as `gemm` or `moe`. `--stage all|prefill|decode` picks the stage (default `all`, the
stages combined by GPU time), and the rows the report hides under its 1% bar go under
`other (<1% rows)`.

The script reads only the exact table format of the analyzer at that commit; on anything else it
stops with an error instead of writing a partial profile.
