# exp-edge-gpu-compute

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF Models](https://img.shields.io/badge/Hugging%20Face-Qwen3.5%20Distill%20Weights-yellow)](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3)
[![HF Dataset](https://img.shields.io/badge/Dataset-499%20Trajectories%20%2B%20Evals-green)](https://huggingface.co/datasets/MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2)

This repository is an experimental stack for running small `0.8B` to `2B` language models (`522 MB` to `1.26 GB` in `Q4_K_M`) as local tool-using assistants on cheap phones and constrained `50 kbps` (`2G`) network links.

Instead of treating a `1 GB` model like an encyclopedia that has to know every fact or do multi-digit arithmetic in its weights, this project pushes retrieval, HTML stripping, and exact 64-bit fraction math into a `224 KB` C11 daemon, and explores how much multi-step search and function calling you can distill into `Qwen3.5-0.8B` and `Qwen3.5-2B`.

## What is in this repository

The repo groups three connected experiments that were built together on a retail unrooted Realme 8i (`MediaTek Helio G96 MT6781`, `ARM Mali-G57 MC2 r0p1`, `6 GB` RAM) and an Apple Silicon laptop:

1. Direct `/dev/mali0` compute and `llama.cpp` runtime patches (`include/mali_raw.h`, `kernels/`, `patches/`). Talks directly to the Linux `mali_kbase 11.38` Job Manager ioctl interface on budget Mali GPUs without Vulkan or OpenCL, alongside `big.LITTLE` thread scheduling and `>RAM` UFS 2.1 Mixture-of-Experts weight streaming.
2. Small C11 tool daemon (`src/mgpu_phone_daemon.c`, `include/mgpu_raw_tools.h`, `include/mgpu_rechen.h`). Sits in front of `llama-server` (`:8081`), serves a zero-dependency offline web UI (`:8080`), fetches compressed `<= 2.4 KB` Wikipedia/web snippets over BearSSL TLS 1.2, and evaluates `<<expr = result>>` arithmetic as exact reduced `int64 / uint64` fractions in under `1 us`.
3. `inkling-forge` post-training and evaluation (`forge/`, `bench/`). Two-stage LoRA SFT + on-policy GRPO pipeline distilling tool routing and multi-hop search trajectories from Thinking Machines Lab's `Inkling-2-Mini` (`+ DSpark`) onto `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-2B`, audited with 13-gram decontamination (`0 / 2,655` test overlaps).

```mermaid
flowchart LR
    subgraph Runtime["Local Runtime (~224 KB C11 + llama.cpp)"]
        UI["Web UI (:8080)"] --> Daemon["mgpu-daemon (C11 + BearSSL)"]
        Daemon <-->|"OpenAI HTTP (:8081)"| Engine["llama-server (Mali / Metal / CUDA)"]
        Daemon -->|"<= 2.4 KB packets"| WikiWeb["TLS 1.2 Search + Scraper"]
        Daemon -->|"<<expr = val>>"| FractionALU["64-Bit Rational Math"]
    end

    subgraph Training["inkling-forge Post-Training"]
        Teacher["Inkling-2-Mini + DSpark"] -->|"499 verified traces"| SFT["Masked LoRA SFT (r=64)"]
        SFT --> GRPO["On-Policy GRPO (r=32)"]
        GRPO --> Weights["BF16 Safetensors + Q4_K_M GGUF"]
    end

    Weights --> Engine
```

## Released weights and logs (`Apache-2.0`)

| Artifact | Format / Size | Link |
| :--- | :--- | :--- |
| `Inkling-2-Distill-Qwen3.5-2B-v3` | `4.2 GB` `BF16` Safetensors | [`MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3) |
| `Inkling-2-Distill-Qwen3.5-2B-v3-GGUF` | `1.26 GB` `Q4_K_M` GGUF + LoRA adapter | [`MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3-GGUF`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3-GGUF) |
| `Inkling-2-Distill-Qwen3.5-0.8B-v3` | `1.6 GB` `BF16` Safetensors | [`MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v3`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v3) |
| `Inkling-2-Distill-Qwen3.5-0.8B-v3-GGUF` | `522 MB` `Q4_K_M` GGUF + LoRA adapter | [`MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v3-GGUF`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v3-GGUF) |
| Training traces + `12,112` eval predictions | `499` verified trajectories + JSONL logs | [`datasets/MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2`](https://huggingface.co/datasets/MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2) |

## Post-training results: what improved and what regressed

On a slow phone decoding at `10` to `15 tok/s`, a model that spends `3,000` `<think>` tokens takes three to five minutes to answer a single prompt. To test edge latency budgets fairly (`<= 512` to `1,280` tokens per turn, `temperature = 0.0`, identical 16-slot `RTX PRO 4500` harness), we compare our distilled `Q4_K_M` models against **two** unmodified `Qwen3.5` base controls:

1. `Base (Default <think>)`: Stock `Qwen3.5` with default thinking enabled under the mobile token cap. It frequently runs out of tokens mid-thought before printing a final answer.
2. `Base (No-Think, enable_thinking=False)`: Stock `Qwen3.5` with its built-in non-thinking template flag enabled. This is the fair iso-budget baseline because it answers directly inside `~75` to `380` tokens without getting truncated.

### `2B` tier (`1.26 GB` `Q4_K_M`, `N = 1,514` items per run)

| Benchmark (`N`) | `2B Base` (Default `<think>`, 1K cap) | `2B Base` (`No-Think`, Fair Iso-Budget) | `Inkling-2-Distill-2B-v2` | `Inkling-2-Distill-2B-v3` | `2B-v3` vs. Fair `No-Think` Base |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bamboogle** (`125`, Multi-hop search SubEM / F1) | 20.00% / 5.7% | 12.80% / 6.7% | 23.20% / 15.5% | **23.20% / 16.4%** | **+10.40 pts** (`+9.7` F1) |
| **Google FRAMES** (`150`, 2 to 4 hop Wiki SubEM / F1) | 10.67% / 1.3% | **8.67%** / 7.0% | 8.00% / 8.9% | 8.00% / **13.0%** | `-0.67 pts` (**`+6.0` F1**) |
| **BFCL v3 Live Simple** (`258`, Function AST) | **65.50%** | 56.59% | 37.60% | **65.12%** | **+8.53 pts** |
| **BFCL v3 Irrelevance** (`240`, Tool abstention) | 80.00% | **90.42%** | 82.92% | 74.17% | `-16.25 pts` |
| **Google IFEval** (`541`, Prompt Strict / Inst Loose) | 1.29% / 1.0% | **64.70% / 77.7%** | 36.60% / 51.2% | 40.85% / 53.2% | `-23.85 pts` |
| **OpenAI GSM8K** (`200`, Math test) | 13.00% | **64.00%** | 57.50% | 53.50% | `-10.50 pts` |
| **6-benchmark unweighted mean** | 31.74% | **49.53%** | 40.97% | 44.14% | `-5.39 pts` |
| **Suite GPU wall-clock time** (`1,514` items) | `712.4s` | **`447.3s`** | `908.5s` | `759.9s` | `+312.6s` (concise `<think>` + extra search hops) |

### `0.8B` tier (`522 MB` `Q4_K_M`, `N = 1,514` items per run)

| Benchmark (`N`) | `0.8B Base` (Default `<think>`, 1K cap) | `0.8B Base` (`No-Think`, Fair Iso-Budget) | `Inkling-2-Distill-0.8B-v2` | `Inkling-2-Distill-0.8B-v3` | `0.8B-v3` vs. Fair `No-Think` Base |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bamboogle** (`125`, Multi-hop search SubEM / F1) | 0.00% / 0.0% | 7.20% / 5.3% | **12.80%** / 7.9% | **10.40% / 8.6%** | **+3.20 pts** (`+3.3` F1) |
| **Google FRAMES** (`150`, 2 to 4 hop Wiki SubEM / F1) | 0.00% / 0.7% | **6.00% / 8.9%** | 3.33% / 4.2% | **6.00%** / 7.4% | `0.00 pts` |
| **BFCL v3 Live Simple** (`258`, Function AST) | **53.88%** | 34.11% | 21.32% | **50.00%** | **+15.89 pts** |
| **BFCL v3 Irrelevance** (`240`, Tool abstention) | 71.67% | **94.58%** | 71.67% | 63.75% | `-30.83 pts` |
| **Google IFEval** (`541`, Prompt Strict / Inst Loose) | 1.11% / 0.8% | **51.94% / 66.0%** | 21.44% / 33.7% | 16.82% / 30.3% | `-35.12 pts` |
| **OpenAI GSM8K** (`200`, Math test) | 0.00% | **36.50%** | 25.50% | 23.50% | `-13.00 pts` |
| **6-benchmark unweighted mean** | 21.11% | **38.39%** | 26.01% | 28.41% | `-9.98 pts` |
| **Suite GPU wall-clock time** (`1,514` items) | `666.2s` | **`481.9s`** | `734.2s` | `650.0s` | `+168.1s` |

### Key takeaways from the numbers

1. **Where short `<think>` distillation genuinely beats `No-Think` Base:**
   - **Multi-hop search (`Bamboogle` and `FRAMES` F1):** Turning thinking off on stock `Qwen3.5-2B` makes it answer fast (`447s`), but it averages only `0.46` search hops on `Bamboogle` (`12.80%` SubEM, `6.67%` F1). `2B-v3` averages `1.15` hops and reaches **`23.20%` SubEM (`16.44%` F1)** on `Bamboogle` (`+10.40 pts`) and **`13.01%` F1** on `FRAMES` (vs. `7.03%`).
   - **Schema function calling (`BFCL Live Simple`):** Turning thinking off drops stock `Qwen3.5` from `65.50%` to `56.59%` (`2B`) and `53.88%` to `34.11%` (`0.8B`). `v3` keeps `<think>` short (`~150` to `250` tokens) and recovers **`65.12%`** (`+8.53 pts` over `No-Think` on `2B`) and **`50.00%`** (`+15.89 pts` over `No-Think` on `0.8B`).
2. **Where our 499-example fine-tune regressed (and why):**
   - Compared to `Default <think>` under a 1K cap (`1.29%` `IFEval`, `13.00%` `GSM8K`), `v3` looks like a `+39 pt` jump, because `Default <think>` gets cut off mid-sentence. Compared to the fair **`No-Think`** baseline (`64.70%` `IFEval`, `64.00%` `GSM8K`, `90.42%` `BFCL Irrelevance`), `v3` lost `10` to `24` points on non-search tasks.
   - Root cause: we adapted all 186 linear matrices at `lr = 2.8e-4` for 2 epochs on only `499` trajectories (`339` custom `<search>`/abstention traces + `160` `APIGen` tool traces) with `<think>` forced on every turn and zero `IFEval`-style formatting replay.
   - Inspection of `FRAMES` failure logs also showed multi-hop query stuffing: on 3-hop questions, the `2B` model often packs keywords from multiple hops into one query, which fails against MediaWiki `srsearch`'s strict boolean `AND` matching.

## Hardware benchmarks on unrooted Realme 8i (`Mali-G57 MC2`)

### `/dev/mali0` Job Manager compute (`include/mali_raw.h`, `kernels/valhall_kernels.h`)

*Hardware scope:* `mali_raw.h` targets ARM Mali's **Job Manager (`JM`)** `mali_kbase` kernel UAPI used on Bifrost and 1st/2nd-generation Valhall GPUs (`Mali-G52`, `G57`, `G77`, `G78`), which still power a large share of budget Android devices. Newer flagship Mali GPUs (`Mali-G710` and later) replaced Job Manager with the Command Stream Frontend (`CSF`) UAPI and are not supported by `mali_raw.h` (`llama.cpp` CPU/Vulkan/Metal/CUDA paths still run everywhere).

- Cold driver initialization: **`1.57 ms`** (`mali_raw.h`) vs. `202.40 ms` (Vulkan 1.1) and `194.12 ms` (OpenCL 3.0).
- 100-kernel chained hardware job graph (`next_job`): **`0.70 ms`** (`7.0 us/kernel`) vs. `1.86 ms` (Vulkan) and `3.05 ms` (OpenCL).
- Zero-copy Unified Virtual Memory (`cpu_ptr == gpu_va`): allocates past `3 GB`, bypassing the phone's `256 MB` Vulkan `maxStorageBufferRange` limit.
- Hand-assembled 100-instruction Valhall v9 `4x16` warp-tiled `Q8_0` GEMM (`IDP.v4s8` + `CLPER` subgroup shuffles, `1536 x 256 x 896`): **`24.86 GOPS`** with `0.000e+00` bit-exact error against reference INT8 dot products.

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
│   ├── mgpu_raw_tools.h       # C11 BearSSL TLS 1.2 search, Infobox parser & HTML stripper
│   └── mgpu_rechen.h          # Exact 64-bit GCD-reduced fraction calculator
├── kernels/
│   └── valhall_kernels.h      # Raw 64-bit Valhall v9 IDP.v4s8 & 4x16 tiled Q8_0 GEMM
├── src/
│   └── mgpu_phone_daemon.c    # 224 KB C11 local agent daemon & offline web UI (:8080)
├── app/webui/                 # Zero-CDN single-file web UI
├── patches/                   # llama.cpp big.LITTLE + Flash-MoE patch
├── scripts/                   # Build & ADB phone deployment scripts
├── forge/                     # Python post-training, 13-gram audit & benchmark harness
└── bench/                     # Realme 8i silicon logs & 12,112-item evaluation JSONs
```

## Running locally

### 1. Unit tests and telemetry dashboard (`forge/`)
```bash
cd forge
uv venv --python 3.12 && uv pip install -e ".[cuda]"

# Run unit tests (13-gram audit, token loss masking, LoRA merge math, BFCL & IFEval graders)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v

# Start local telemetry & benchmark UI on http://127.0.0.1:8787
.venv/bin/inkling-forge dashboard --repo-root .. --port 8787
```

### 2. Local C11 `mgpu-daemon` + `llama-server` (`:8080`)
```bash
HF_HUB_DISABLE_XET=1 huggingface-cli download \
  MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3-GGUF \
  inkling-2-distill-qwen3.5-2b-v3-q4_k_m.gguf \
  --local-dir models

ln -sf inkling-2-distill-qwen3.5-2b-v3-q4_k_m.gguf models/inkling-2-distill-qwen3.5-2b-q4_k_m.gguf

MGPU_DATA_DIR="$PWD/models" \
MGPU_WEBUI_DIR="$PWD/app/webui" \
MGPU_SERVER_BIN="$PWD/build/llama-host/bin/llama-server" \
./build/mgpu-daemon-mac 8080
```

### 3. Reproducing the `No-Think` vs. distilled 6-benchmark evaluation
```bash
# Distilled model (concise <think> enabled)
HF_HUB_DISABLE_XET=1 inkling-forge bench-industry \
  --label "Inkling-2-Distill-Qwen3.5-2B-v3" \
  --slug "inkling_2b_v3" \
  --out-json bench/industry/industry_inkling_2b_v3.json

# Fair iso-budget stock base control (enable_thinking=False)
HF_HUB_DISABLE_XET=1 inkling-forge bench-industry \
  --label "Qwen3.5-2B-Base (No-Think)" \
  --slug "qwen35_2b_base_nothink" \
  --no-think \
  --out-json bench/industry/industry_qwen35_2b_base_nothink.json
```

### 4. Pushing `v3` GGUFs and `mgpu-daemon` to an Android phone over ADB
```bash
./scripts/push_v3_to_phone.sh
```

## License and attribution

Released under the **Apache License 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Base models are [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) and [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) (`Apache-2.0`), teacher trajectories were sampled from Thinking Machines Lab's [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`Apache-2.0`), and function-calling seed schemas were adapted from `APIGen` (`CC-BY-4.0`).
