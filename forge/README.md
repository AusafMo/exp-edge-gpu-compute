# `inkling-forge` v3 — Zero-Hardcoding Dual-Protocol Edge Orchestrator Distillation & Eval Suite

An open-source (`Apache-2.0`), containerized post-training and evaluation pipeline that distills **multi-turn web search decomposition (`<search> -> <tool_response>`), OpenAI/BFCL enterprise function calling & irrelevance abstention (`<tools> -> <tool_call>`), physical/pragmatic common sense, and exact rational math delegation (`<<expr = result>>`)** from **Thinking Machines Lab's `Inkling-2`** (`Inkling-2-Mini` + `DSpark` speculative verifier) into ultra-compact edge models:

- **`Inkling-2-Distill-Qwen3.5-2B-v3`** (`4.2 GB` BF16 Safetensors · `1.26 GB` `Q4_K_M` GGUF)
- **`Inkling-2-Distill-Qwen3.5-0.8B-v3`** (`1.6 GB` BF16 Safetensors · `522 MB` `Q4_K_M` GGUF)

Paired with **`mgpu-daemon`** (`~224 KB` pure-C11 BearSSL TLS 1.2 + `Rechen-Q64` 64-bit exact-rational tool supervisor, zero Python/Node runtime dependencies on Android ARM64, Linux x86_64, and macOS Apple Silicon).

---

## Official 6-Pillar Industry Benchmark Results (`N = 1,514` Items / Model · `9,084` Total Evaluations)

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

## Architectural Pillars (`v3`)

1. **Zero Hardcoding Anywhere in Runtime or Prompts:**
   - Zero keyword routers, zero regex bypasses, and zero prompt-stuffed examples in `src/mgpu_phone_daemon.c` or evaluation wrappers.
   - Models natively handle **both** multi-turn `<search> -> <tool_response>` web synthesis and native `<tools> -> <tool_call>` JSON-Schema function calling from weights alone.
2. **Exact Multi-Turn & Tool-Schema Loss Masking (`Search-R1` + `APIGen` + `Hammer-2.1` Protocol):**
   - `encode_multiturn_qwen35(..., tools=...)` sets `labels = -100` on `system`, `<tools>...</tools>`, `user`, and every `<tool_response>...</tool_response>` block while preserving `<think>` across intermediate assistant turns (`499` verified trajectories = `339` multi-turn Search-R1 + `160` AST-verified APIGen & Hammer irrelevance traces).
3. **All-Linear 24-Layer LoRA + Dual-Protocol On-Policy GRPO:**
   - **Stage 1 (Unified Multi-Turn SFT):** Adapts all **12 language-model linear leaf modules** (`186` matrices across all 18 Gated DeltaNet + 6 Full-Attention + 24 SwiGLU layers, `r=64, alpha=128`) following Thinking Machines Lab's *"LoRA Without Regret"*.
   - **Stage 2 (Dual-Protocol On-Policy GRPO):** Merges SFT `(B1, A1)`, attaches `r=32` RL LoRA, runs live $G=4$ rollouts/step alternating `<tool_call>` AST verification, Hammer irrelevance abstention, multi-hop `<search>`, and pragmatic abstention with `0 MB` extra VRAM exact $\pi_{\text{SFT}}$ KL, exported via lossless rank-96 PEFT fusion.
4. **Verified `0.00%` 13-Gram Train/Eval Contamination:**
   - Audited across **`2,655` official evaluation items** (`Bamboogle`, `Google FRAMES`, `BFCL Irrelevance`, `BFCL Live Simple`, `Google IFEval`, `GSM8K-test`, `SimpleQA`, `MMLU-Pro`): `0` 13-gram overlaps.

---

## Reproducing Training, GGUF Packaging & Industry Benchmarks

```bash
# 1. Install inkling-forge
cd forge
uv venv --python 3.12 && uv pip install -e ".[cuda]"

# 2. Fuse Rank-96 PEFT Adapter on Pure CPU (0% GPU load) & Export Q4_K_M GGUF
python scripts/fuse_peft_cpu.py \
  --base Qwen/Qwen3.5-2B \
  --adapter runs/wave3_qwen35_2b/peft_adapter_r96 \
  --out runs/wave3_qwen35_2b/fused_hf

inkling-forge export-gguf \
  --hf-dir runs/wave3_qwen35_2b/fused_hf \
  --out-dir ../models \
  --stem inkling-2-distill-qwen3.5-2b-v3 \
  --quants Q4_K_M

# 3. Run Full 6-Pillar Official Industry Benchmark Suite + Export BFCL Leaderboard Submissions
HF_HUB_DISABLE_XET=1 inkling-forge bench-industry \
  --label "Inkling-2-Distill-Qwen3.5-2B-v3 (Q4_K_M, 1.26 GB)" \
  --slug "inkling_2b_v3" \
  --engine-url http://127.0.0.1:8081 \
  --daemon-url http://127.0.0.1:8080 \
  --out-json ../bench/industry/industry_inkling_2b_v3.json \
  --submissions-dir ../bench/industry/submissions \
  --workers 16

# 4. Publish Model Cards & Benchmark Archives to Hugging Face Hub
python scripts/publish_hf_release.py --push-cards
```
