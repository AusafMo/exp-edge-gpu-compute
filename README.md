# exp-edge-gpu-compute

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Bare-metal mobile compute experiments on a stock, unrooted **Realme 8i** (`MediaTek Helio G96 MT6781`, `ARM Mali-G57 MC2 r0p1`, 6 GB RAM).

The primary question is a systems one: **how much useful on-device AI can you get from a cheap, abandoned Android phone by owning the driver/runtime path instead of shipping a bigger model?** That means direct `/dev/mali0` GPU access without Vulkan/OpenCL userspace blobs, `big.LITTLE` scheduling, `>RAM` UFS weight streaming, and a small C11 tool runtime. A `0.8B`–`2B` local orchestrator is the application that exercises those primitives; post-training is a secondary experiment.

**Current status, without spin:** the Mali driver works for direct compute, low-latency dispatch, chained jobs, and zero-copy large allocations. It is **not yet a demonstrated inference throughput win** — on the only like-for-like committed GEMV, one Cortex-A76 core is ~3× faster than the Mali GPU. GPU offload in the shipped `llama.cpp` path is therefore disabled by default (`MGPU_MALI_SPLIT=0`) to avoid SoC TDP throttling. The end-to-end inference gains below are from the `big.LITTLE` CPU path.

## What is in this repository

Three connected layers, tested on the Realme 8i and an Apple Silicon laptop:

1. **Direct `/dev/mali0` GPU compute** (`include/mali_raw.h`, `kernels/valhall_kernels.h`, `bench/`). Opens the Linux `mali_kbase` Job Manager ioctl interface directly and submits hand-assembled Valhall v9 machine code — no `libGLES_mali.so`, Vulkan, or OpenCL. Supports zero-copy unified memory, hardware job chains, and `IDP.v4s8` INT8 kernels. Also includes a matched CPU-vs-Mali `Q8_0` GEMM harness (`bench/q8_gemm_bench.c`) ready to run when a phone is attached.
2. **`llama.cpp` runtime patches** (`patches/llama_cpp_mgpu.patch`, `include/mgpu_llama_hetero.h`, `include/mgpu_flash_moe.h`). Adds dynamic `big.LITTLE` work stealing and a `>RAM` UFS 2.1 Flash-MoE expert streamer (`POSIX_MADV_WILLNEED` prefetch + LFU-Clock `MADV_DONTNEED` eviction), plus optional Valhall offload (`MGPU_MALI_SPLIT=1..100`).
3. **C11 local agent runtime** (`src/mgpu_phone_daemon.c`, `include/mgpu_raw_tools.h`, `include/mgpu_rechen.h`, `app/webui/`). A small loopback daemon that fronts `llama-server`, serves a single-file offline web UI, fetches compact `<= 2.4 KB` Wikipedia/web packets over BearSSL TLS 1.2 with CA-chain and hostname verification, and evaluates `calc(expression)` / `<<expr>>` as exact 64-bit fractions in under `1 µs`. The model is the orchestrator; facts, network I/O, and exact arithmetic stay in C.

The post-training harness (`forge/`) takes `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-2B` and experiments with making a tiny model better at using that tool runtime over a 2G link.

```mermaid
flowchart LR
    subgraph Device["Stock Realme 8i (unrooted)"]
        UI["Offline Web UI (:8080)"] --> Daemon["mgpu-daemon (C11 + BearSSL + Rechen)"]
        Daemon <-->|"OpenAI tools (:8081)"| Engine["llama-server (big.LITTLE / optional /dev/mali0)"]
        Daemon -->|"<= 2.4 KB TLS 1.2 packets"| Web["Wikipedia / web search"]
        Daemon -->|"exact rational math"| ALU["64-bit GCD-reduced fractions"]
        Engine -.->|"MGPU_MALI_SPLIT=1..100"| Mali["/dev/mali0 Valhall Job Manager"]
        Engine -->|">RAM MoE experts"| UFS["UFS 2.1 Flash-MoE streamer"]
    end

    subgraph Optional["Optional: inkling-forge post-training"]
        Traces["850 tool-use traces"] --> SFT["Masked LoRA SFT"]
        SFT --> GRPO["On-policy GRPO"]
        GRPO --> WiSE["50/50 WiSE-FT merge + Q4_K_M GGUF"]
    end

    WiSE -.-> Engine
```

## Hardware results on the Realme 8i

All phone numbers are self-reported single-device runs from `bench/`, not repeated multi-device measurements. The on-device benchmarks build with `make bench-android` / `make gemm-bench-android` and deploy via `scripts/run_bench.sh`.

### Direct `/dev/mali0` driver and dispatch

| Measurement | Result | Source |
| :--- | :--- | :--- |
| Cold driver init | **`1.57 ms`** direct vs `202.40 ms` Vulkan 1.1, `194.12 ms` OpenCL 3.0 | `bench/realme8i_4way_benchmark.txt` |
| 100-kernel chained job graph | **`0.70 ms`** (`7.0 µs/kernel`) vs `1.86 ms` Vulkan, `3.05 ms` OpenCL | `bench/realme8i_4way_benchmark.txt` |
| Unified memory | zero-copy `cpu_ptr == gpu_va`; allocations past `3 GB`, bypassing the phone's `256 MB` Vulkan `maxStorageBufferRange` cap | `include/mali_raw.h` |
| Same-workload `Q8_0` GEMV (`4096x1024`) | Mali **`5.33 GOPS`** (`1.573 ms`) vs one Cortex-A76 **`15.82 GOPS`** (`0.530 ms`); CPU ~3× faster, both `0.00e+00` error | `bench/realme8i_4way_benchmark.txt` |
| Hand-assembled Valhall v9 `4x16` tiled `Q8_0` GEMM (`1536x256x896`) | **`24.86 GOPS`**, bit-exact vs FP32 reference; single scratch micro-run, no matched CPU GEMM result committed | `bench/llama_mgpu_qwen25_05b.txt`; matched harness in `bench/q8_gemm_bench.c` |
| Full GPU prefill verification | 24 layers of `Qwen2.5-0.5B-Q8_0` at `MGPU_MALI_SPLIT=100`: 165 dispatches, 293,504 rows, `384 MiB` `/dev/mali0` slabs, coherent generation | `bench/llama_mgpu_qwen25_05b.txt` |

The `4x16` GEMM is ~4.7× faster than the GPU's own 1D GEMV, but its `24.86 GOPS` is still below the A76's `131 GOPS` register-only `SDOT` roofline, and no matched CPU GEMM run is committed yet. The Mali wins shown here are **latency, memory management, and driver-elimination**, not throughput.

**Hardware scope:** `mali_raw.h` targets ARM Mali's Job Manager (`mali_kbase`) UAPI used on Bifrost and 1st/2nd-generation Valhall GPUs (`Mali-G52`, `-G57`, `-G77`, `-G78`). Newer `CSF`-based flagships (`Mali-G710` and later) are not supported by `mali_raw.h`; the `llama.cpp` CPU/Vulkan/Metal/CUDA paths still run across platforms.

### `big.LITTLE` + UFS Flash-MoE (`llama.cpp`)

| Workload | Result | Source |
| :--- | :--- | :--- |
| In-RAM dense `Qwen2.5-0.5B-Q8_0` (`644 MB`) at 8 threads | prefill `pp256` **`160.84 -> 177.61 tok/s`** (`+10.4%`); decode `tg64` **`22.60 -> 24.52 tok/s`** (`+8.5%`) | `bench/llama_mgpu_qwen25_05b.txt` |
| `>RAM` MoE `OLMoE-1B-7B-0924-Q4_K_M` (`4.02 GB` streamed from UFS in `3.45 GB` free RAM) | cold decode **`5.8 -> 8.5 tok/s`** (`+46.6%`), zero Android `lmkd` OOM kills | `bench/llama_mgpu_olmoe_7b_flash.txt` |

Both `llama.cpp` wins above come from the CPU `big.LITTLE` / Flash-MoE paths, not from the Mali GPU.

## The local agent demo

The point of the runtime is to let a `522 MB`–`1.26 GB` model behave like an orchestrator on a cheap phone and a `50 kbps` link, instead of trying to memorize the web or do arithmetic in its weights:

- `mgpu-daemon` binds to loopback, speaks native OpenAI `<tools>` (`web_search`, `calc`) to `llama-server`, and serves a zero-CDN single-file UI.
- Web search packets are capped small enough for 2G links; TLS is real BearSSL TLS 1.2 with certificate-chain, validity-date, and hostname checks against the OS CA store (or `MGPU_CA_BUNDLE`).
- `calc(expression)` and inline `<<expr = result>>` brackets are evaluated by the C `mgpu_rechen` engine; Python `Fraction` is only a fallback if the daemon is unavailable or the expression syntax is outside the C parser.
- Hosted search keys are opt-in only: `MGPU_ENABLE_HOSTED=1` is required, and no keys are copied from outside the repo by default.

The benchmark harness for the agent is `forge/src/inkling_forge/bench_industry.py`. It orchestrates the multi-turn loop in Python, calls the C daemon for `/api/search` and `/api/calc`, and runs `llama-server` on a CUDA pod; the C `/api/agent` loop is not exercised by that suite. See `bench/industry/PROVENANCE.md` for exact artifact details and `bench/industry/WALLCLOCK_PROTOCOL.md` for the pinned-cache timing protocol.

## Post-training experiment and learnings

The training side is secondary to the runtime, and the results are intentionally reported as mixed. The pipeline builds `850` verified native-tool trajectories, runs masked multi-turn LoRA SFT, on-policy GRPO, and a `50/50` WiSE-FT weight interpolation on `Qwen3.5-0.8B`/`2B`, with 13-gram/8-gram decontamination (`0 / 3,774` held-out prompt overlaps).

### Headline scores (`N = 1,514` items per run)

| Model | 6-benchmark unweighted mean | BFCL Live Simple | IFEval prompt-strict | GSM8K |
| :--- | :---: | :---: | :---: | :---: |
| `0.8B Base (No-Think)` | **40.19%** | 35.66% | **52.68%** | 36.50% |
| `0.8B-v4 (<think>)` | 39.86% | **60.08%** | 39.74% | **47.50%** |
| `2B Base (No-Think)` | **53.12%** | 59.69% | **64.88%** | 66.00% |
| `2B-v4 (<think>)` | 49.71% | **69.38%** | 55.08% | 66.00% |
| `2B-v4 (No-Think)` | 50.49% | 55.43% | 58.78% | **67.50%** |

Full per-benchmark tables, v3/v4 comparisons, and provenance caveats live in the committed `bench/industry/industry_*.json` files.

### What we learned

1. **Runtime fixes moved stock models more than another training pass.** Switching the daemon to native `<tools>`, fixing oversized MediaWiki truncation, and fixing UTF-8 handling moved unmodified `Qwen3.5-2B-Base (No-Think)` on Bamboogle from `12.80% -> 24.00%` (`49.76% -> 53.12%` macro). Systems work beat weights on the same model.
2. **`v4` is a tool-calling specialist, not a general upgrade.** Against the fair `No-Think` base, `v4` clearly wins BFCL Live Simple (`+24.42 pts` on 0.8B, `+9.69 pts` on 2B, paired `p=0.002`) and 0.8B GSM8K (`+11.00 pts`), but loses abstention (`BFCL Irrelevance`) and instruction following (`IFEval`). For general use, stock `Qwen3.5` with `enable_thinking=False` is still the stronger default; `v4` is useful where schema function calling is the priority.
3. **Some apparent wins are noise.** `2B FRAMES +0.67` is one item (`p=1`); `BFCL Irrelevance +0.42` is noise (`p=1`). The 2B Base No-Think macro itself varied by `3.36 pts` across three committed runs. Every score is a single greedy run; 95% Wilson CIs and paired McNemar/bootstrap results are in `bench/industry/STATISTICS.md`.
4. **Graders were validated against the official implementations.** IFEval and BFCL Live Simple now use vendored official graders (`forge/src/inkling_forge/official_ifeval/`, `official_bfcl/`), with a deterministic `langdetect` seed and one documented letter-frequency fix. The old BFCL export format was invalid for the official evaluator; all 16 result files were re-exported and rescored. Reports: `bench/industry/GRADER_VALIDATION.md`, `bench/industry/grader_rescore_summary.json`.
5. **Uncertainty is reported, not hidden.** Four runs (`v2` 2B/0.8B and default-thinking base 2B/0.8B) lack committed IFEval response logs and keep old-verifier IFEval rows. Wall-clock rows are omitted from the main tables because the original runs mixed cold/warm search caches; a pinned-cache protocol is committed and waiting on a GPU run.
6. **Wave-5 is unreleased and gated.** No v5 weights or dedicated eval are published; IFEval target synthesis is now greedy-only pass-or-drop (no best-of-K sampling against the eval verifier), and `forge/scripts/remote_wave5_run.sh` refuses promotion without a dedicated evaluation gate.

Released artifacts (`Apache-2.0`): `v4` BF16/LoRA weights and `Q4_K_M` GGUFs for both `0.8B` and `2B` under [`MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v4`](https://huggingface.co/MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v4) and the corresponding `-GGUF` / `0.8B` repos; training traces and per-item logs under [`MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2`](https://huggingface.co/datasets/MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2). Earlier `v2`/`v3` checkpoints remain on Hugging Face for comparison.

## Repository layout

```text
exp-edge-gpu-compute/
├── include/
│   ├── mali_raw.h             # Direct /dev/mali0 Job Manager compute driver
│   ├── mgpu_flash_moe.h       # UFS 2.1 LFU-Clock >RAM MoE expert streamer
│   ├── mgpu_llama_hetero.h    # ARMv8.2 big.LITTLE thread work-split scheduler
│   ├── mgpu_raw_tools.h       # C11 BearSSL TLS 1.2 search, MediaWiki parser & tools client
│   └── mgpu_rechen.h          # Exact 64-bit GCD-reduced fraction calculator
├── kernels/
│   └── valhall_kernels.h      # Raw Valhall v9 IDP.v4s8 and 4x16 tiled Q8_0 GEMM
├── src/
│   └── mgpu_phone_daemon.c    # C11 local agent daemon & offline UI (:8080, loopback)
├── app/webui/                 # Zero-CDN single-file web UI
├── patches/                   # llama.cpp big.LITTLE + Flash-MoE patch
├── scripts/                   # Build, benchmark & ADB phone deployment scripts
├── forge/                     # Python post-training, decontamination audit & eval harness
└── bench/                     # Realme 8i silicon logs & industry evaluation JSONs
```

## Building and running

A fresh clone only tracks source; `build/`, `third_party/`, and `models/` are gitignored.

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
make daemon-android      ANDROID_NDK_HOME="$PWD/tools/android-ndk-r27c"
make bench-android       ANDROID_NDK_HOME="$PWD/tools/android-ndk-r27c"
make gemm-bench-android  ANDROID_NDK_HOME="$PWD/tools/android-ndk-r27c"
```

### 2. Build or fetch `llama-server` (host)

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
cmake -S third_party/llama.cpp -B build/llama-host \
  -DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/llama-host -j --target llama-server
```

For the Android `big.LITTLE` / Flash-MoE build, apply `patches/llama_cpp_mgpu.patch` to `third_party/llama.cpp` and cross-compile with the NDK (see `scripts/`).

### 3. Run the local C11 daemon + `llama-server` (`:8080`)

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

The daemon verifies HTTPS certificates/hostnames against the OS CA store (`/etc/ssl/certs/ca-certificates.crt`, `/etc/ssl/cert.pem`, or Android's `/apex/com.android.conscrypt/cacerts` / `/system/etc/security/cacerts`). Set `MGPU_CA_BUNDLE=/path/to/ca-bundle.pem` to use an explicit PEM bundle; validation failures abort the request.

### 4. Run the forge tests and dashboard

```bash
cd forge
uv venv --python 3.12 && uv pip install -e ".[cuda]"
# IFEval uses vendored official Google Research code + NLTK Punkt data
.venv/bin/python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
.venv/bin/inkling-forge dashboard --repo-root .. --port 8787
```

### 5. Reproduce the 6-benchmark evaluation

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

The harness caches search results in `wiki_search_cache.json` (gitignored). For timed comparisons, freeze the cache with `forge/scripts/run_pinned_wallclock.py` (see `bench/industry/WALLCLOCK_PROTOCOL.md`) rather than comparing cold and warm runs.

### 6. Push to a phone over ADB

```bash
./scripts/push_v4_to_phone.sh
```

## License and attribution

Released under the **Apache License 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Base models are `Qwen/Qwen3.5-2B` and `Qwen/Qwen3.5-0.8B` (`Apache-2.0`). Training data sources are strictly permissive: teacher trajectories from Thinking Machines Lab's `Inkling-2-Mini` (`Apache-2.0`), multi-hop decompositions adapted from `MuSiQue` (`CC-BY-4.0`), function-calling schemas adapted from `APIGen` (`CC-BY-4.0`), verifiable formatting prompts adapted from `Tulu-3` (`ODC-BY`), and math/dialogue prompts from `GSM8K`, `UltraChat` (`MIT`), and `OASST2` (`Apache-2.0`).
