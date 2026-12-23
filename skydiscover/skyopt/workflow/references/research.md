# Research

Writers and the control do not browse during a run. What they know about new hardware, tools, and
techniques is what the run gives them, so the lead refreshes that knowledge before launch.

## When

- The task runs hardware, a runtime, or a library newer than the versions its
  `references/profiling/` reference names.
- Its operations have recent best-known techniques: a new kernel, compiler feature, format, or
  plan shape.
- The task writes or tunes kernels: offer the vendor's knowledge skill (below), which takes
  minutes to install.
- Before a long run of 12 hours or more: an hour of reading is cheap next to a day spent on a solved
  problem.
- The result goes upstream: `references/upstreaming.md` names the surveys to do before launch.

## Where to look

Start with official sources, and follow their links to release notes and manuals.

| Area | Start here |
|---|---|
| NVIDIA | docs.nvidia.com/cuda (programming guide, PTX ISA, per-arch tuning guides, binary utilities), docs.nvidia.com/nsight-compute, docs.nvidia.com/nsight-systems, github.com/NVIDIA/cutlass (CHANGELOG, media/docs), developer.nvidia.com/blog |
| AMD | rocm.docs.amd.com (release notes, component changelogs, GPU specs, per-arch counter pages, profiler docs), the CDNA3/CDNA4 ISA PDFs on amd.com, rocm.blogs.amd.com, github.com/ROCm (rocm-systems, rocm-libraries, aiter), github.com/AMD-AGI (GEAK, TraceLens, Hyperloom), gpuopen.com/learn/amd-lab-notes (profiler guides) |
| TPU | docs.cloud.google.com/tpu/docs, docs.jax.dev (Pallas TPU), openxla.org/xla (flags, HLO), openxla.org/xprof, jax-ml.github.io/scaling-book, github.com/vllm-project/tpu-inference |
| Trainium | awsdocs-neuron.readthedocs-hosted.com (NKI, Neuron Explorer), github.com/aws-neuron |
| CPU and Linux | man7.org (perf), github.com/intel/perfmon, Intel VTune docs, AMD uProf and EPYC tuning guides on docs.amd.com, developer.arm.com, github.com/aws/aws-graviton-getting-started, brendangregg.com |
| Inference engines | docs.vllm.ai, docs.sglang.io, the vLLM and SGLang guides on rocm.docs.amd.com, GitHub release notes |
| Runtimes, databases | the project's own docs and release notes |
| Recent techniques | export.arxiv.org/api/query, the official repositories of the libraries a reference names, vendor engineering blogs |

When web search is blocked, fetch directly:
- Start from the table's URLs and follow their links.
- Versions: `api.github.com/repos/<owner>/<repo>/releases/latest`, which is rate-limited without a
  token (`gh api` works when logged in), and `pypi.org/pypi/<package>/json`.
- Text: `raw.githubusercontent.com/<owner>/<repo>/<branch>/<path>`. A repo's file list:
  `api.github.com/repos/<owner>/<repo>/git/trees/<branch>?recursive=1`.
- Confirm a flag where it is defined: `xla/debug_options_flags.cc`, `vllm/envs.py`, `vllm/config/`,
  `python/sglang/srt/server_args.py`, or the tool's own `--help` or argparse.

Install knowledge skills before launch, and only what the user approved (SKILL.md, Step 1);
writers query them offline. Park sources and tools in `~/.skydiscover/knowledge/`, which runs
share, with tools in its venv (`python3 -m venv ~/.skydiscover/knowledge/venv`), never in the
environment grades run in. Link each skill into the project's `.claude/skills/`, from the project
root. Record each clone's commit (`git -C <dir> rev-parse HEAD`) and each installed package's
version in `<run>/research/sources.md`.

| Vendor | Skill (source) | Install |
|---|---|---|
| NVIDIA kernels | KernelWiki and ncu-report-skill (MIT HAN Lab's Kernel Design Agents); recommend for every NVIDIA kernel task | `git clone https://github.com/mit-han-lab/KernelWiki ~/.skydiscover/knowledge/KernelWiki`, then `ln -sfn ~/.skydiscover/knowledge/KernelWiki .claude/skills/KernelWiki`; the same for `ncu-report-skill` |
| NVIDIA cuTile | NVIDIA skills catalog, `tilegym-*` | `npx skills add nvidia/skills --skill <name> --agent claude-code` |
| AMD | amd/skills (`serving-llms-on-instinct`, `hyperloom-workload-optimizer`, `rocprofiler-pc-sampling`, `tracelens-analysis-orchestrator`, `magpie-kernel-evaluator`, `rocm-doctor`); AMDResearch/intellikit (Metrix, Linex, Kerncap); AMD-AGI/GEAK skills and `geakx`; AMD-AGI/TraceLens; AMD-AGI/Hyperloom's KernelForge docs and wiki | `references/profiling/hardware/amd-gpu.md`, Knowledge setup |
| TPU | XProf skills (JSON CLI over traces) | the knowledge venv's `pip install -U 'xprof>=2.24.0'`, then its `xprof-install-skills --target_dir <dir>` |
| Trainium | neuron-agentic-development (NKI writing, profiling, profile querying) | the knowledge venv's `pip install --upgrade neuron-agentic-development --extra-index-url https://pip.repos.neuron.amazonaws.com`, then its `deploy-neuron-agentic-development-to-claude` |
| AMD EPYC host | IntelliKit `uprof_mcp` (AMD uProf, x86) | `git clone --depth 1 https://github.com/AMDResearch/intellikit ~/.skydiscover/knowledge/AMDResearch-intellikit`, then `bash ~/.skydiscover/knowledge/AMDResearch-intellikit/install/tools/install.sh --tools uprof_mcp --pip-cmd ~/.skydiscover/knowledge/venv/bin/pip` |
| Serving (SGLang, vLLM, TensorRT-LLM) | SGLang's llm-torch-profiler-analysis, staged as sglang-triage | `references/profiling/tools/sglang-triage/README.md`, Get the analyzer |

## How

1. Name the task's hardware, runtime, main operations, and library versions.
2. For each, fetch the newest official page, and note its version and date.
3. Keep only what a writer can act on: an exact metric, flag, size, threshold, format, or
   technique, and when it wins.
4. Check every fact against the page that states it; drop what you cannot confirm.
5. Never fetch answers to the task itself: its leaderboard, published solutions, or prior runs.
   That holds for skills too. KernelWiki carries GPU MODE NVFP4 and FlashInfer MLSys 2026 contest
   material: when the task is one of those, skip it, or fence those pages off in the briefs.

## Hand it over

- Write one reference per topic into `<run>/research/<topic>.md`, shaped like the profiling
  references: a front-matter description of when to read it, the usual sections, and Sources with
  each page's version and URL, plus the date you read it. The kit is read-only, but run files are
  not.
- Name it in each writer's brief, so writers read it before profiling.
- Name each installed skill's path in each writer's brief. Its hardware reference, or else its
  `SKILL.md`, gives the query commands.
