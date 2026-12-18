# exp-edge-gpu-compute

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF Models](https://img.shields.io/badge/Hugging%20Face-Qwen3.5%20v4%20Weights-yellow)](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v4)
[![HF Dataset](https://img.shields.io/badge/Dataset-850%20Trajectories%20%2B%20Evals-green)](https://huggingface.co/datasets/MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2)

This repository is an experimental stack for running `0.8B` to `2B` language models (`522 MB` to `1.26 GB` in `Q4_K_M`) as local tool-using assistants on low-cost phones and `50 kbps` (`2G`) network links.

A `1 GB` model cannot store every current fact or run multi-digit arithmetic reliably in its weights. This stack moves TLS retrieval, HTML/MediaWiki parsing, and 64-bit fraction arithmetic into a small C11 daemon, then tests how much multi-step search and function calling can be post-trained into `Qwen3.5-0.8B` and `Qwen3.5-2B` without losing general instruction following.

## What is in this repository

The repository groups three connected experiments tested on a retail unrooted Realme 8i (`MediaTek Helio G96 MT6781`, `ARM Mali-G57 MC2 r0p1`, `6 GB` RAM) and an Apple Silicon laptop:

1. Direct `/dev/mali0` compute and `llama.cpp` runtime patches (`include/mali_raw.h`, `kernels/`, `patches/`). Talks directly to the Linux `mali_kbase 11.38` Job Manager ioctl interface on budget Mali GPUs without Vulkan or OpenCL, paired with `big.LITTLE` thread scheduling and `>RAM` UFS 2.1 Mixture-of-Experts weight streaming.
2. Small C11 tool daemon (`src/mgpu_phone_daemon.c`, `include/mgpu_raw_tools.h`, `include/mgpu_rechen.h`). Sits in front of `llama-server` (`:8081`), serves an offline single-file web UI (`:8080` on loopback), speaks native OpenAI `<tools>` (`web_search` and `calc`), fetches `<= 2.4 KB` Wikipedia/web snippets over BearSSL TLS 1.2 with certificate-chain, validity-date, and hostname verification against the system CA store (or an explicit `MGPU_CA_BUNDLE`), and evaluates `calc(expression)` or `<<expr = result>>` as exact reduced `int64 / uint64` fractions in under `1 us`.
3. `inkling-forge` post-training and evaluation (`forge/`, `bench/`). Two-stage masked LoRA SFT + on-policy GRPO pipeline with 50/50 WiSE-FT linear weight interpolation (`0.5 * W_base + 0.5 * W_ft`) on `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-2B`, checked with 13-gram and 8-gram decontamination (`0 / 3,774` held-out evaluation prompt overlaps).

```mermaid
flowchart LR
    subgraph Runtime["Local Runtime (C11 + llama.cpp)"]
        UI["Web UI (:8080)"] --> Daemon["mgpu-daemon (C11 + BearSSL)"]
        Daemon <-->|"OpenAI tools HTTP (:8081)"| Engine["llama-server (Mali / Metal / CUDA)"]
        Daemon -->|"<= 2.4 KB packets"| WikiWeb["Verified TLS 1.2 Search + Scraper"]
        Daemon -->|"calc() / <<expr>>"| FractionALU["64-Bit Rational Math"]
    end

    subgraph Training["inkling-forge v4 Post-Training"]
        Data["850 Verified Native-Tool Traces"] --> SFT["Masked LoRA SFT (r=32 / r=16)"]
        SFT --> GRPO["On-Policy GRPO RL (r=16 / r=8)"]
        GRPO --> WiSE["50/50 WiSE-FT Merge + Q4_K_M GGUF"]
    end

    WiSE --> Engine
```

## Released weights and logs (`Apache-2.0`)

| Artifact | Format / Size | Link |
| :--- | :--- | :--- |
| `Inkling-2-Distill-Qwen3.5-2B-v4` | `4.2 GB` `BF16` Safetensors + `peft_lora_adapter_full` | [`MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v4`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v4) |
| `Inkling-2-Distill-Qwen3.5-2B-v4-GGUF` | `1.26 GB` `Q4_K_M` GGUF (WiSE-FT `0.5` + full-LoRA `1.0`) | [`MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v4-GGUF`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v4-GGUF) |
| `Inkling-2-Distill-Qwen3.5-0.8B-v4` | `1.6 GB` `BF16` Safetensors + `peft_lora_adapter_full` | [`MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v4`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v4) |
| `Inkling-2-Distill-Qwen3.5-0.8B-v4-GGUF` | `522 MB` `Q4_K_M` GGUF (WiSE-FT `0.5` + full-LoRA `1.0`) | [`MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v4-GGUF`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v4-GGUF) |
| Training traces + per-item eval logs | `850` `v4` + `499` `v3` traces + `30,000+` JSONL predictions | [`datasets/MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2`](https://huggingface.co/datasets/MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2) |

Earlier `v3` and `v2` checkpoints remain available on Hugging Face for comparison (`MoAusaf/Inkling-2-Distill-Qwen3.5-{2B,0.8B}-v3*`).

## Post-training results (`v3` -> `v4` vs. stock `Qwen3.5` controls)

On a phone decoding at `10` to `15 tok/s`, a model that spends `3,000` `<think>` tokens takes several minutes to answer one question. To evaluate under realistic mobile latency caps (`<= 512` to `1,280` tokens per turn, `temperature = 0.0`), we test all `Q4_K_M` GGUFs against **both** stock `Qwen3.5` settings. The committed suite runs `llama-server` with `-np 16` on a CUDA pod and calls the C11 daemon's `/api/search` endpoint for retrieval and its `/api/calc` endpoint for exact rational `calc` calls; the multi-turn loop is orchestrated in Python (`forge/src/inkling_forge/bench_industry.py`), not the C `/api/agent` loop (see [Harness and artifact provenance](#harness-and-artifact-provenance)).

1. `Base (Default <think>)`: Stock `Qwen3.5` with default thinking left on. Under a 1K token cap it often runs out of tokens mid-thought.
2. `Base (No-Think, enable_thinking=False)`: Stock `Qwen3.5` with its built-in non-thinking template flag enabled under the same native `<tools>` (`web_search`, `calc`) evaluation loop. This is the fair iso-budget baseline.

### `2B` tier (`1.26 GB` `Q4_K_M`, `N = 1,514` items per run)

| Benchmark (`N`) | `2B Base` (Default `<think>`) | `2B Base` (`No-Think`, Fair Iso-Harness) | `2B-v3` | `2B-v4` (`<think>`) | `2B-v4` (`No-Think`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bamboogle** (`125`, Multi-hop SubEM / F1) | 20.00% / 5.7% | **24.00%** / 8.2% | 23.20% / **16.4%** | 19.20% / 12.6% | 20.00% / 9.8% |
| **Google FRAMES** (`150`, 2 to 4 hop SubEM / F1) | 10.67% / 1.3% | 13.33% / 10.1% | 8.00% / **13.0%** | **14.00%** / 9.1% | 10.00% / 6.4% |
| **BFCL v3 Live Simple** (`258`, Function AST) | 68.22% | 59.69% | 68.99% | **69.38%** | 55.43% |
| **BFCL v3 Irrelevance** (`240`, Tool abstention) | 80.00% | 90.83% | 74.17% | 74.58% | **91.25%** |
| **Google IFEval** (`541`, Prompt Strict / Inst Loose) | 1.29% / 1.0% | **64.88% / 77.6%** | 39.93% / 52.8% | 55.08% / 69.8% | 58.78% / 73.9% |
| **OpenAI GSM8K** (`200`, `calc` tool test) | 13.00% | 66.00% | 53.50% | 66.00% | **67.50%** |
| **6-benchmark unweighted mean** | 32.20% | **53.12%** | 44.63% | 49.71% | 50.49% |

### `0.8B` tier (`522 MB` `Q4_K_M`, `N = 1,514` items per run)

| Benchmark (`N`) | `0.8B Base` (Default `<think>`) | `0.8B Base` (`No-Think`, Fair Iso-Harness) | `0.8B-v3` | `0.8B-v4` (`<think>`) | `0.8B-v4` (`No-Think`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bamboogle** (`125`, Multi-hop SubEM / F1) | 0.00% / 0.0% | 12.80% / 5.3% | 10.40% / 8.6% | **19.20% / 12.5%** | 7.20% / 6.5% |
| **Google FRAMES** (`150`, 2 to 4 hop SubEM / F1) | 0.00% / 0.7% | **9.33%** / 7.9% | 6.00% / 7.4% | **9.33% / 9.6%** | 8.67% / 9.0% |
| **BFCL v3 Live Simple** (`258`, Function AST) | 56.59% | 35.66% | 51.94% | **60.08%** | 52.33% |
| **BFCL v3 Irrelevance** (`240`, Tool abstention) | 71.67% | **94.17%** | 63.75% | 63.33% | 85.83% |
| **Google IFEval** (`541`, Prompt Strict / Inst Loose) | 1.11% / 0.8% | **52.68% / 66.3%** | 16.82% / 30.5% | 39.74% / 54.7% | 47.32% / 63.8% |
| **OpenAI GSM8K** (`200`, `calc` tool test) | 0.00% | 36.50% | 23.50% | **47.50%** | 29.00% |
| **6-benchmark unweighted mean** | 21.56% | **40.19%** | 28.73% | 39.86% | 38.39% |

### Harness and artifact provenance

- **What the 1,514-item eval actually runs:** `bench_industry.py` drives `llama-server` over OpenAI chat completions and calls the C daemon for `/api/search` retrieval and `/api/calc` exact-rational `calc` calls (C `mgpu_rechen_eval_expr_str`; Python `Fraction` is only a fallback if the daemon is unreachable or rejects a syntax the C parser doesn't cover, e.g. modulo). The GSM8K `<<expr>>` bracket grader also passes its expression evaluation through `/api/calc` when the daemon is supplied. The C `/api/agent` loop is not exercised by this suite. Search responses are cached in `wiki_search_cache.json` (gitignored). The committed 2026-12-15/16 JSON scores were produced before the `/api/calc` switch (Python `Fraction`); the C path is covered by `tests/c/test_rechen.c` and was parity-checked against the Python evaluator. Parity audit: `bench/industry/RECHEN_PARITY.md` (`445/445` exact matches: 45 training expressions + 400 synthetic expressions).
- **Grader implementations:** IFEval runs the vendored official Google Research `instruction_following_eval` code (`forge/src/inkling_forge/official_ifeval/`, Apache-2.0), with deterministic `langdetect` seeding and one documented punctuation-letter fix; BFCL Live Simple runs the vendored official BFCL `ast_checker` (`forge/src/inkling_forge/official_bfcl/`, Apache-2.0) and exports result files in the official Qwen35FC raw-response format. See `bench/industry/GRADER_VALIDATION.md` for both validation reports (2,164 IFEval responses + 4,128 BFCL items). The committed JSON summaries and tables above were rescored on 2026-12-18 with these graders (`forge/scripts/rescore_industry_graders.py`, `bench/industry/grader_rescore_summary.json`): BFCL Live Simple and most IFEval splits changed (up to +3.87 / -0.93 pts respectively); BFCL Irrelevance was unchanged. Four runs (`v2` 2B/0.8B and default-thinking base 2B/0.8B) lack committed IFEval response logs, so their IFEval rows retain the old-verifier scores. No external `bfcl-eval` score file is committed; formal score runs are still needed for leaderboard submission.
- **Answer-repair scaffolding (applied identically to all models):** before QA/GSM8K grading, `_eval_and_fix_rational_brackets` recomputes and normalizes `<<expr = value>>` brackets; if a GSM8K answer omits `####`, the grader uses the last verified bracket value (or final number); the agent loop has forced-synthesis fallbacks. These are answer-repair steps, not raw model output.
- **Canonical numbers:** the tables above read the top-level `bench/industry/industry_*.json` files, which were rescored with the official graders on 2026-12-18 from the committed + HF-hosted submission logs (`bench/industry/grader_rescore_summary.json`); the raw `wave4_v4_all/` snapshots keep the original old-grader values. `forge/scripts/remote_wave4_run.sh` generates the `*_v4harness` baseline slugs (macros 51.69% / 39.53%), but its `fuse_peft_cpu.py` call uses the default `--wise-alpha 1.0` (Full-LoRA), not the `0.5` WiSE-FT merge used in the tables. The final WiSE-FT `0.5` think/No-Think outputs, the `_v4fixed` baseline files, the `*_fixed` / `*_fulllora` snapshots, and the first Full-LoRA snapshots are raw GPU-pod outputs whose exact generating commands are not in the repo (the pod's `/workspace` was not preserved). In particular, the `_v4fixed` JSONs (and the Full-LoRA `_fixed` snapshots) report `total_elapsed_s` far below the sum of their own per-split `elapsed_s` values, so they were not produced by the committed sequential `run_industry_benchmark_suite`; treat them as historical artifacts, not reproducible runs. See `bench/industry/PROVENANCE.md`.
- **No wall-clock row:** the two baseline files for the same models differ ~4–4.6x in wall time (`_v4harness` 696.1s / 550.8s vs `_v4fixed` 173.2s / 119.8s) against the same gitignored `wiki_search_cache.json`, so summary tables omit runtime; per-split timings and token counts remain in the JSON files for reference. A matched-cache protocol (warm cache, SHA-256 freeze, read-only timed repeats, median/min/max) is committed at `forge/scripts/run_pinned_wallclock.py` / `bench/industry/WALLCLOCK_PROTOCOL.md`; it needs a GPU run to populate numbers.
- **Main-table configuration:** every tier uses the WiSE-FT `0.5` checkpoint consistently. Full-LoRA (`1.0`) and scratch GPU-pod snapshots are kept for audit but are not mixed into the main tables.
- **Subsets:** `GSM8K` is the first `200` test items; `FRAMES` is a `150`-item stratified subset (`seed=42`); `BFCL v3` and `IFEval` are full splits.
- **Wave-5 status:** Wave-5 is experimental and **unreleased** (no v5 weights or dedicated v5 eval are published). Its IFEval target synthesizer now uses greedy-only pass-or-drop selection (no best-of-K sampling against the evaluation verifier), and `forge/scripts/remote_wave5_run.sh` refuses promotion without a dedicated evaluation gate.
- **Statistical uncertainty:** every score is a single greedy run (`temperature = 0.0`), not a multi-seed mean. 95% Wilson CIs, ±1 binomial SE, paired exact McNemar/bootstrap comparisons (v4 vs Base No-Think), and the 2B Base No-Think run-to-run spread (`3.36` macro pts across three committed runs) are in `bench/industry/STATISTICS.md`. Statistically clear v4 wins are the BFCL Live Simple gains (`p < 0.05` after exact paired tests); `2B FRAMES +0.67` is one item (`p = 1`) and BFCL Irrelevance `+0.42` is noise (`p = 1`).

### What we learned from `v3` -> `v4`

1. **Fixing the C11 runtime and speaking native `<tools>` lifted stock `Qwen3.5` before touching any weights.**
   In `v3`, the C11 daemon used a custom `<search>` XML tag, truncated MediaWiki responses larger than `245 KB` (such as *United States* or *World War II*) before `"search":[`, and split UTF-8 accented proper nouns (`Jürgen` -> `rgen`). Unifying `mgpu-daemon` on `Qwen3.5`'s native OpenAI `<tools>` format and adding `&exchars=65000&exlimit=1` + UTF-8 letter handling moved unmodified `Qwen3.5-2B-Base (No-Think)` from `12.80%` to `24.00%` on `Bamboogle` (`49.76%` -> `53.12%` macro, from `industry_qwen35_2b_base_nothink.json` and `industry_qwen35_2b_base_nothink_v4.json`).
2. **`v4` vs. stock `Qwen3.5 (No-Think)`** (ties are not counted as wins):
   - **`0.8B-v4 (<think>)` beats `0.8B-Base (No-Think)` on 3 of 6 benchmarks and ties 1:** `BFCL Live Simple` `+24.42 pts` (`35.66%` -> **`60.08%`**), `GSM8K` `+11.00 pts` (`36.50%` -> **`47.50%`**), `Bamboogle` `+6.40 pts` (`12.80%` -> **`19.20%`**, F1 `5.3%` -> `12.5%`), and `FRAMES` ties at `9.33%` (F1 `9.6%` vs `7.9%`). It loses `IFEval` prompt-strict (`52.68%` -> `39.74%`) and `BFCL Irrelevance` (`94.17%` -> `63.33%`). Macro: `39.86%` (`<think>`) / `38.39%` (`No-Think`) vs `40.19%` base (macro rises `+11.13 pts` from `v3`'s `28.73%`).
   - **`2B-v4 (<think>)` beats `2B-Base (No-Think)` on 2 of 6 benchmarks and ties 1:** `BFCL Live Simple` `+9.69 pts` (`59.69%` -> **`69.38%`**, paired `p=0.002`), `FRAMES` `+0.67 pts` (`13.33%` -> **`14.00%`**, 1 item, `p=1`, not significant), `GSM8K` ties at `66.00%`; it loses `Bamboogle` (`24.00%` -> `19.20%`), `BFCL Irrelevance` (`90.83%` -> `74.58%`), and `IFEval` (`64.88%` -> `55.08%`). Macro: `49.71%` (`<think>`) / `50.49%` (`No-Think`) vs `53.12%` base (from `v3`'s `44.63%`: `+5.08` / `+5.86`).
   - **`v3` -> `v4` deltas:** `2B` macro `44.63%` -> `49.71%` (`<think>`, `+5.08`) or `50.49%` (`No-Think`, `+5.86`); `0.8B` macro `28.73%` -> `39.86%` (`<think>`, `+11.13`) or `38.39%` (`No-Think`, `+9.66`). On `BFCL Live Simple`, `2B-v4` reaches `69.38%` vs `v3`'s `68.99%` (`+0.39`), and `0.8B-v4` reaches `60.08%` vs `v3`'s `51.94%` (`+8.14`). `BFCL Irrelevance` goes from `v3`'s `74.17%` (`2B`) / `63.75%` (`0.8B`) to `74.58%` / `91.25%` (`2B`) and `63.33%` / `85.83%` (`0.8B`) for `<think>` / `No-Think`.
3. **Remaining trade-off (`IFEval` formatting vs. specialist tool adaptation):**
   Even with lower rank (`r=32+16` on `2B`, `r=16+8` excluding Gated DeltaNet recurrent projections on `0.8B`), `180` strict-verified `IFEval`-style replay traces, and `50/50` WiSE-FT interpolation, adapting a `0.8B` or `2B` model on `850` tool trajectories still costs `6.10 pts` on `2B` `IFEval` (`v4 No-Think` `58.78%` vs `Base No-Think` `64.88%`; `v4 <think>` `55.08%`, `-9.80 pts`) and `5.36` to `12.94 pts` on `0.8B` `IFEval` (`Base No-Think` `52.68%` vs `v4 No-Think` `47.32%` and `v4 <think>` `39.74%`). If your workload is pure constrained copywriting without tool calls, stock `Qwen3.5` with `enable_thinking=False` remains the better choice; if you need `522 MB` to `1.26 GB` schema function calling and multi-hop search, `v4` improves tool execution (`BFCL Live Simple`, `GSM8K`, `Bamboogle` on `0.8B`) at the cost of instruction-following and abstention on `No-Think`.

## Hardware benchmarks on unrooted Realme 8i (`Mali-G57 MC2`)

### `/dev/mali0` Job Manager compute (`include/mali_raw.h`, `kernels/valhall_kernels.h`)

**Read this first:** the direct `/dev/mali0` work is a driver, latency, and co-execution experiment, **not a demonstrated inference speedup**. The repo's own measurements are not all like-for-like, so read the basis for each number:

| Measurement | Result | Basis / source |
| :--- | :--- | :--- |
| Same-workload `Q8_0` GEMV (`4096x1024`) | CPU `1x Cortex-A76` `15.82 GOPS` (`0.530 ms`) vs Mali `5.33 GOPS` (`1.573 ms`) — CPU ~3x faster, both `0.00e+00` error | `bench/realme8i_4way_benchmark.txt` (`bench/mali_bench.c`, reproducible on device with `make bench-android`) |
| CPU raw INT8 roofline (`SDOT`, registers only) | `131 GOPS` on one Cortex-A76 | `bench/realme8i_silicon_report.txt` (`src/mgpu_probe.c`); peak ceiling, not a memory-backed kernel |
| Mali `4x16` tiled `Q8_0` GEMM (`1536x256x896`) | `24.86 GOPS`, bit-exact vs. FP32 reference | single scratch micro-run logged in `bench/llama_mgpu_qwen25_05b.txt`; `bench/q8_gemm_bench.c` (`make gemm-bench-android`) now provides a matched CPU 4x4 NEON SDOT vs. Mali 4x16 GEMM harness for the same shape/data (run on device; no result committed yet because no phone was attached) |
| End-to-end `llama.cpp` `Qwen2.5-0.5B-Q8_0` at 8 threads | prefill `pp256` `160.84 -> 177.61 tok/s` (`+10.4%`), decode `tg64` `22.60 -> 24.52 tok/s` (`+8.5%`) | `bench/llama_mgpu_qwen25_05b.txt`; from the big.LITTLE CPU work-stealing path — `MGPU_MALI_SPLIT` defaults to `0`, which disables Mali GPU offload to avoid SoC TDP throttling (`include/mgpu_llama_hetero.h`) |

On the one workload with a like-for-like committed CPU/GPU comparison (GEMV), the Mali path is ~3x slower than one A76 core. The `4x16` GEMM is ~4.7x faster than the GPU's own 1D GEMV, but its `24.86 GOPS` is still below the A76's `131 GOPS` roofline (no matched CPU GEMM run is committed), and the shipped default keeps Mali offload disabled during inference. The Mali wins are latency and memory management, not throughput:

*Hardware scope:* `mali_raw.h` targets ARM Mali's **Job Manager (`JM`)** `mali_kbase` kernel UAPI used on Bifrost and 1st/2nd-generation Valhall GPUs (`Mali-G52`, `G57`, `G77`, `G78`). Newer flagship Mali GPUs (`Mali-G710` and later) use the Command Stream Frontend (`CSF`) UAPI and are not supported by `mali_raw.h` (`llama.cpp` CPU/Vulkan/Metal/CUDA paths still run across platforms). All phone numbers here are single self-reported on-device logs, not repeated runs; the on-device bench builds with `make bench-android` (Android NDK/Vulkan headers) and deploys/runs via `scripts/run_bench.sh`.

- Cold driver initialization: **`1.57 ms`** (`mali_raw.h`) vs. `202.40 ms` (Vulkan 1.1) and `194.12 ms` (OpenCL 3.0).
- 100-kernel chained hardware job graph (`next_job`): **`0.70 ms`** (`7.0 us/kernel`) vs. `1.86 ms` (Vulkan) and `3.05 ms` (OpenCL).
- Zero-copy Unified Virtual Memory (`cpu_ptr == gpu_va`): allocates past `3 GB`, bypassing the phone's `256 MB` Vulkan `maxStorageBufferRange` limit.
- Hand-assembled 100-instruction Valhall v9 `4x16` warp-tiled `Q8_0` GEMM (`IDP.v4s8` + `CLPER` subgroup shuffles, `1536 x 256 x 896`): **`24.86 GOPS`** with `0.000e+00` bit-exact error against reference INT8 dot products in the scratch micro-run logged above.

### `big.LITTLE` + UFS 2.1 Flash-MoE `llama.cpp` patches (`patches/llama_cpp_mgpu.patch`)

- In-RAM dense (`Qwen2.5-0.5B-Q8_0`, `644 MB` on `2x Cortex-A76 + 6x Cortex-A55`): prefill `pp256` **`160.84 -> 177.61 tok/s`** (`+10.4%`), decode `tg64` **`22.02 -> 24.25 tok/s`** (`+10.1%`).
- `>RAM` Mixture-of-Experts (`OLMoE-1B-7B-0924-Q4_K_M`, `4.02 GB` model streamed from UFS 2.1 flash in `3.45 GB` free RAM via `POSIX_MADV_WILLNEED` burst prefetch + LFU-Clock `MADV_DONTNEED` cold-expert eviction): cold decode **`5.8 -> 8.5 tok/s`** (`+46.6%`, zero Android `lmkd` OOM kills).

## Repository layout

```text
exp-edge-gpu-compute/
├── include/
│   ├── mali_raw.h             # Direct /dev/mali0 Job Manager (JM) compute driver
│   ├── mgpu_flash_moe.h       # UFS 2.1 LFU-Clock >RAM MoE expert streamer
│   ├── mgpu_llama_hetero.h    # ARMv8.2 big.LITTLE thread work-split scheduler
│   ├── mgpu_raw_tools.h       # C11 BearSSL TLS 1.2 search, UTF-8 MediaWiki parser & OpenAI tools client
│   └── mgpu_rechen.h          # Exact 64-bit GCD-reduced fraction calculator
├── kernels/
│   └── valhall_kernels.h      # Raw 64-bit Valhall v9 IDP.v4s8 & 4x16 tiled Q8_0 GEMM
├── src/
│   └── mgpu_phone_daemon.c    # C11 local agent daemon & offline web UI (:8080, loopback)
├── app/webui/                 # Zero-CDN single-file web UI
├── patches/                   # llama.cpp big.LITTLE + Flash-MoE patch
├── scripts/                   # Build & ADB phone deployment scripts
├── forge/                     # Python post-training, 13-gram/8-gram audit & benchmark harness
└── bench/                     # Realme 8i silicon logs & Wave-2/3/4 evaluation JSONs
```

## Building and running locally

A fresh clone only tracks source; `build/`, `third_party/`, and `models/` are gitignored. Build steps:

### 1. Build the C11 daemon and run tests
```bash
# Fetches BearSSL 0.6 into third_party/ (sha256-pinned) and builds libbearssl.a
make bearssl

# Builds build/mgpu-daemon-mac on macOS (or build/mgpu-daemon-linux on Linux)
make daemon

# C unit tests (mgpu_rechen + parsers) and forge Python tests (if forge/.venv exists)
make test
```
For Android (requires NDK r27c):
```bash
make daemon-android ANDROID_NDK_HOME="$PWD/tools/android-ndk-r27c"
make bench-android  ANDROID_NDK_HOME="$PWD/tools/android-ndk-r27c"
```
The daemon binds to `127.0.0.1:8080` and verifies HTTPS certificates/hostnames against the OS CA store (`/etc/ssl/certs/ca-certificates.crt`, `/etc/ssl/cert.pem`, or Android's `/apex/com.android.conscrypt/cacerts` / `/system/etc/security/cacerts`); set `MGPU_CA_BUNDLE=/path/to/ca-bundle.pem` to use an explicit PEM bundle. Certificate validation failures abort the request.

### 2. Build or fetch `llama-server` (host)
```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
cmake -S third_party/llama.cpp -B build/llama-host \
  -DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/llama-host -j --target llama-server
```
For the Android `big.LITTLE`/Flash-MoE build, apply `patches/llama_cpp_mgpu.patch` to `third_party/llama.cpp` and cross-compile with the NDK (see `scripts/`).

### 3. Unit tests and telemetry dashboard (`forge/`)
```bash
cd forge
uv venv --python 3.12 && uv pip install -e ".[cuda]"
# IFEval uses vendored official Google Research code + NLTK Punkt data
.venv/bin/python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# Run unit tests (13-gram audit, segment-delta token loss masking, LoRA merge math, BFCL & IFEval graders)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v

# Start local telemetry & benchmark UI on http://127.0.0.1:8787
.venv/bin/inkling-forge dashboard --repo-root .. --port 8787
```

### 4. Local C11 `mgpu-daemon` + `llama-server` (`:8080`)
```bash
HF_HUB_DISABLE_XET=1 huggingface-cli download \
  MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v4-GGUF \
  inkling-2-distill-qwen3.5-2b-v4-q4_k_m.gguf \
  --local-dir models

ln -sf inkling-2-distill-qwen3.5-2b-v4-q4_k_m.gguf models/inkling-2-distill-qwen3.5-2b-q4_k_m.gguf

MGPU_DATA_DIR="$PWD/models" \
MGPU_WEBUI_DIR="$PWD/app/webui" \
MGPU_SERVER_BIN="$PWD/build/llama-host/bin/llama-server" \
./build/mgpu-daemon-mac 8080
```

### 5. Reproducing the 6-benchmark evaluation
```bash
# Distilled v4 model (<think> enabled)
HF_HUB_DISABLE_XET=1 inkling-forge bench-industry \
  --label "Inkling-2-Distill-Qwen3.5-2B-v4" \
  --slug "inkling_2b_v4" \
  --frames-n 150 \
  --out-json bench/industry/industry_inkling_2b_v4.json

# Fair iso-harness stock base control (enable_thinking=False)
HF_HUB_DISABLE_XET=1 inkling-forge bench-industry \
  --label "Qwen3.5-2B-Base (No-Think)" \
  --slug "qwen35_2b_base_nothink_v4" \
  --no-think \
  --frames-n 150 \
  --out-json bench/industry/industry_qwen35_2b_base_nothink_v4.json
```
The benchmark harness caches search results in `wiki_search_cache.json` (gitignored). Delete that file before timed comparisons; wall-clock rows are intentionally omitted from the summary tables because the original runs mixed cold and warm caches.

### 6. Pushing `v4` GGUFs and `mgpu-daemon` to an Android phone over ADB
```bash
./scripts/push_v4_to_phone.sh
```
Hosted search API keys (`SERPER_API_KEY`, `FIRECRAWL_API_KEY`) are opt-in: nothing is copied from `~/.env` or other repos by default. Only if you explicitly want hosted mode, export keys in your shell and run `MGPU_ENABLE_HOSTED=1 MGPU_PUSH_HOSTED_KEYS=1 ./scripts/start_phone_app.sh` (the daemon ignores hosted mode unless `MGPU_ENABLE_HOSTED=1`).

## License and attribution

Released under the **Apache License 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Base models are [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) and [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) (`Apache-2.0`). Training data sources are strictly permissive: teacher trajectories from Thinking Machines Lab's [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`Apache-2.0`), multi-hop decompositions adapted from `MuSiQue` (`CC-BY-4.0`), function-calling schemas adapted from `APIGen` (`CC-BY-4.0`), verifiable formatting prompts adapted from `Tulu-3` (`ODC-BY`), and math/dialogue prompts from `GSM8K`, `UltraChat` (`MIT`), and `OASST2` (`Apache-2.0`).
