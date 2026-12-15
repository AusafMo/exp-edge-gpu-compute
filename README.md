# `edge-gpu-compute` — Bare-Metal Edge GPU Runtime & `inkling-forge` v3 Agentic Distillation

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Inkling--2--Distill--Qwen3.5--v3-yellow)](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-499%20Verified%20Trajectories-green)](https://huggingface.co/datasets/MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2)
[![BFCL v4 PR](https://img.shields.io/badge/BFCL%20v4-ShishirPatil%2Fgorilla%231410-purple)](https://github.com/ShishirPatil/gorilla/pull/1410)

An end-to-end **bare-metal mobile/edge GPU compute stack, pure-C11 tool-orchestrating supervisor (`mgpu-daemon`), and zero-hardcoding multi-turn agentic distillation pipeline (`inkling-forge` v3)** designed to turn ultra-compact `0.8B–2B` edge models (`522 MB – 1.26 GB` `Q4_K_M`) into reliable multi-hop web synthesizers, enterprise JSON-Schema function callers, and exact-rational calculators on commodity phones and laptops — even over constrained `50 kbps` (`2G`) links.

---

## Public Release Weights & Artifacts (`Apache-2.0`)

| Artifact | Size / Format | Hugging Face Repository |
| :--- | :--- | :--- |
| **`Inkling-2-Distill-Qwen3.5-2B-v3`** | `4.2 GB` `BF16` Safetensors | [`MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3) |
| **`Inkling-2-Distill-Qwen3.5-2B-v3-GGUF`** | `1.26 GB` `Q4_K_M` GGUF + Rank-96 PEFT | [`MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3-GGUF`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3-GGUF) |
| **`Inkling-2-Distill-Qwen3.5-0.8B-v3`** | `1.6 GB` `BF16` Safetensors | [`MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v3`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v3) |
| **`Inkling-2-Distill-Qwen3.5-0.8B-v3-GGUF`** | `522 MB` `Q4_K_M` GGUF + Rank-96 PEFT | [`MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v3-GGUF`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v3-GGUF) |
| **Dual-Protocol Corpus & `9,084` Evals** | `499` Gold Trajectories + Predictions | [`datasets/MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2`](https://huggingface.co/datasets/MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2) |

---

## Official 6-Pillar Industry Benchmark Scorecard (`N = 1,514` Items / Model · `9,084` Total Evaluations)

Evaluated with **zero prompt-specific heuristics, zero keyword routers, and `0 / 2,655` (`0.00%`) 13-gram train/test overlap** across all held-out benchmarks (`temperature = 0.0`, `<= 2,400 B` 2G micro-packets via compiled C11 BearSSL `mgpu-daemon`):

| Official Industry Benchmark | `Qwen3.5-0.8B` Base | `0.8B-v2` | **`0.8B-v3` (`522 MB`)** | `Qwen3.5-2B` Base | `2B-v2` | **`2B-v3` (`1.26 GB`)** | `2B-v3` vs Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bamboogle** (`N=125` Full, Multi-Hop Search SubEM) | 0.00% | 12.80% | **10.40%** | 20.00% | 23.20% | **23.20%** (`16.44%` F1) | **+3.20 pts** |
| **Google FRAMES** (`N=150` Stratified, 2–4 Hop Wiki + Math) | 0.00% | 3.33% | **6.00%** | 10.67% | 8.00% | **8.00%** (`13.01%` F1) | `-2.67 pts` (`+11.72` F1) |
| **BFCL v3/v4 Irrelevance** (`N=240` Full, Tool Abstention) | 71.67% | 71.67% | **63.75%** | 80.00% | 82.92% | **74.17%** | `-5.83 pts` |
| **BFCL v3/v4 Live Simple** (`N=258` Full, Enterprise AST) | 53.88% | 21.32% | **50.00%** | 65.50% | 37.60% | **65.12%** | **`+27.52 pts` vs `v2`** |
| **Google IFEval** (`N=541` Full, Strict / Inst-Loose) | 1.11% | 21.44% | **16.82% (30.3%)** | 1.29% | 36.60% | **40.85% (53.2%)** | **+39.56 pts** |
| **OpenAI GSM8K** (`N=200` Test, `Rechen-Q64` Rational) | 0.00% | 25.50% | **23.50%** | 13.00% | 57.50% | **53.50%** | **+40.50 pts** |
| **6-Pillar Industry Macro Average (`N=1,514` / model)** | 21.11% | 26.01% | **28.41%** | 31.74% | 40.97% | **44.14%** | **+12.40 pts** |

---

## System Architecture

```mermaid
flowchart LR
    subgraph EdgeDevice["Phone / Laptop Edge Runtime (~224 KB Pure C11)"]
        UI["MGPU Web Console (:8080)"] --> Daemon["mgpu-daemon (C11 + BearSSL TLS 1.2)"]
        Daemon <-->|"OpenAI HTTP (:8081)"| Engine["llama-server (Valhall / Metal / CUDA)"]
        Daemon -->|"<= 2.4 KB Micro-Packets + Infobox"| WikiWeb["Direct TLS 1.2 Search & Scraper"]
        Daemon -->|"<<expr = p/q>> (<1 us)"| Rechen["Rechen-Q64 Exact 64-Bit Rational ALU"]
    end

    subgraph Forge["inkling-forge v3 Post-Training Pipeline"]
        Teacher["Inkling-2-Mini + DSpark Verifier"] -->|"499 AST & Multi-Hop Verified Traces"| SFT["Stage 1: All-Linear 24-Layer Masked SFT (r=64)"]
        SFT --> GRPO["Stage 2: Dual-Protocol On-Policy GRPO (r=32, 0 MB Ref KL)"]
        GRPO -->|"Block-Concat Rank-96 Fusion"| GGUF["BF16 Safetensors + Q4_K_M Edge GGUF"]
    end

    GGUF --> Engine
```

### 1. Bare-Metal ARM Mali Valhall Driver & Flash-MoE Engine (`include/`, `kernels/`, `patches/`)
- **Direct `/dev/mali0` Compute Driver (`include/mali_raw.h`, `kernels/valhall_kernels.h`):** Talks directly to `/dev/mali0` (`mali_kbase 11.38` Job Manager UAPI) on unrooted retail Android hardware (benchmarked on Realme 8i `MT6781`, `Mali-G57 MC2 r0p1`) with zero Vulkan/OpenCL overhead:
  - Cold init in **`1.57 ms`** (`129×` faster than Vulkan `202.4 ms`), `7.0 µs/kernel` chained hardware job graphs, true zero-copy `>3 GB` Unified Virtual Memory, and 100-instruction `4×16` 2D warp-tiled `Q8_0` Valhall GEMM at **`24.86 GOPS`** (`0.00e+00` bit-exact error).
- **Heterogeneous `big.LITTLE` + UFS 2.1 `>RAM` Flash-MoE (`include/mgpu_llama_hetero.h`, `include/mgpu_flash_moe.h`):**
  - `+10.4%` prefill and `+10.1%` decode speedup on in-RAM dense models; **`+46.6%` faster cold decode** (`5.8 → 8.5 tok/s`, zero `lmkd` kills) streaming `4.02 GB` `OLMoE-1B-7B-Q4_K_M` directly from UFS 2.1 flash on a 6 GB phone.

### 2. `224 KB` Pure-C11 Edge Supervisor & `Rechen-Q64` Rational ALU (`src/mgpu_phone_daemon.c`, `include/mgpu_raw_tools.h`, `include/mgpu_rechen.h`)
- **Zero-Dependency C11 + BearSSL TLS 1.2 Retrieval:** Executes parallel direct HTTPS queries (single-RTT Wikipedia `extracts` + Section-0 MediaWiki Infobox key-value extraction + optional `Serper`/`Firecrawl` hybrid mode) compressed into **`<= 2,400 B` micro-packets** sized for `50 kbps` (`2G`) cellular links.
- **`Rechen-Q64` Exact Rational Arithmetic (`include/mgpu_rechen.h`):** Evaluates `<<expr = result>>` in exact `int64 / uint64` reduced fractions (`GCD`-normalized, zero IEEE-754 float drift) in `<1 µs`.
- **Order-Invariant Loop Guard & Boundary Synthesis:** Prevents duplicate multi-hop query bags and forces a clean synthesis turn when the 3-hop budget concludes so raw `<search>` or `<think>` tags never leak to end users.

### 3. `inkling-forge` v3 — Zero-Hardcoding Dual-Protocol Post-Training (`forge/`)
- **13-Gram Decontamination (`forge/src/inkling_forge/decontaminate.py`):** Verified `0 / 2,655` 13-gram overlaps across `Bamboogle`, `Google FRAMES`, `BFCL Irrelevance`, `BFCL Live Simple`, `Google IFEval`, `GSM8K-test`, `SimpleQA`, and `MMLU-Pro`.
- **Stage 1 — Loss-Masked Multi-Turn & Tool-Schema SFT (`r=64, alpha=128`):** Adapts all **12 language-model linear projections (`186` matrices)** across all 24 `Qwen3.5` hybrid Gated DeltaNet + Full-Attention + SwiGLU layers while setting `labels = -100` on `<tools>...</tools>` and `<tool_response>...</tool_response>` so 0% of parameter capacity is wasted memorizing static retrieved snippets.
- **Stage 2 — Dual-Protocol On-Policy GRPO (`r=32`, `0 MB` Extra-VRAM Exact Reference KL):** Alternates live $G=4$ rollouts across `<tool_call>` AST accuracy, Hammer-2.1 irrelevance abstention, multi-hop `<search>` grounding, and conversational/physical-invariance abstention, fused losslessly as block-concatenated rank-96 PEFT adapters (`forge/scripts/fuse_peft_cpu.py`).

---

## Repository Layout

```text
edge-gpu-compute/
├── include/
│   ├── mali_raw.h             # Direct /dev/mali0 Valhall Job Manager UAPI driver
│   ├── mgpu_flash_moe.h       # UFS 2.1 LFU-Clock >RAM Flash-MoE streamer
│   ├── mgpu_llama_hetero.h    # ARMv8.2 big.LITTLE dynamic thread scheduler
│   ├── mgpu_raw_tools.h       # Pure-C11 BearSSL TLS 1.2 search, Infobox & HTML stripper
│   └── mgpu_rechen.h          # Exact 64-bit GCD-reduced rational arithmetic engine
├── kernels/
│   └── valhall_kernels.h      # Raw 64-bit Valhall v9 IDP.v4s8 & 4x16 tiled Q8_0 GEMM
├── src/
│   └── mgpu_phone_daemon.c    # 224 KB C11 multi-turn agent supervisor & Web UI server
├── app/webui/                 # Zero-CDN offline PWA console (:8080)
├── patches/                   # llama.cpp heterogeneous + Flash-MoE patchset
├── scripts/                   # macOS/Android build & 1-command ADB phone deployment
├── forge/                     # inkling-forge v3 Python package, Dockerfile & unit tests
└── bench/                     # Silicon reports & 9,084-item 6-pillar industry scorecards
```

---

## Quickstart

### 1. Run `inkling-forge` Mission Control & Industry Eval Suite (macOS / Linux)
```bash
cd forge
uv venv --python 3.12 && uv pip install -e ".[cuda]"

# Run unit tests (13-gram decontamination, Search-R1 & <tools> loss masking, rank-96 algebra, BFCL/IFEval graders)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v

# Launch real-time Mission Control UI on http://127.0.0.1:8787
.venv/bin/inkling-forge dashboard --repo-root .. --port 8787
```

### 2. Run Local C11 `mgpu-daemon` + `Inkling-2-Distill-Qwen3.5-2B-v3` (`:8080`)
```bash
# Download 1.26 GB v3 Q4_K_M GGUF into models/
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

### 3. Deploy `v3` Offline to a Connected Android Phone (`ADB`)
```bash
./scripts/push_v3_to_phone.sh
```

---

## License & Attribution

Released under the **Apache License 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Built on [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) and [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) (`Apache-2.0`) with teacher trajectories distilled from Thinking Machines Lab's [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`Apache-2.0`) and function-calling seed schemas adapted from `APIGen` (`CC-BY-4.0`).
