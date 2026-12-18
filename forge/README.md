# inkling-forge

`inkling-forge` (`Apache-2.0`) is the post-training, decontamination, GGUF quantization, and benchmark package inside [`exp-edge-gpu-compute`](https://github.com/AusafMo/exp-edge-gpu-compute).

It adapts `Qwen/Qwen3.5-0.8B` (`522 MB` `Q4_K_M`) and `Qwen/Qwen3.5-2B` (`1.26 GB` `Q4_K_M`) on native OpenAI `<tools>` multi-turn web search (`web_search`), exact rational arithmetic (`calc`), schema function calling, contrastive tool abstention, and verified instruction-following replay.

## How the Wave-4 (`v4`) pipeline works

1. **13-gram + 8-gram decontamination (`src/inkling_forge/decontaminate.py`, `src/inkling_forge/wave4_v4.py`):** Indexes `3,774` held-out evaluation prompts across `Bamboogle`, `Google FRAMES`, `BFCL Irrelevance`, `BFCL Live Simple`, `Google IFEval`, `GSM8K-test`, `SimpleQA`, and `MMLU-Pro`, verifying `0` overlaps across all `850` SFT trajectories and `266` GRPO scenarios.
2. **KV-cache-exact segment-delta loss masking (`src/inkling_forge/multiturn.py`):** Tokenizes prompt and completion increments separately so cross-boundary `\n\n` BPE merges never swallow the closing `</think>` supervision on empty-`<think>` turns, while setting `labels = -100` on `system`, `<tools>`, `user`, and `<tool_response>` spans.
3. **Low-LR Masked LoRA SFT + On-Policy GRPO + 50/50 WiSE-FT (`scripts/remote_wave4_train.py`, `scripts/fuse_peft_cpu.py`):**
   - `2B-v4`: `r=32` SFT (`1.5` epochs, `lr=6e-5`) + `r=16` on-policy GRPO (`32` active non-zero-variance updates across 7 deterministic RLVR verifiers, `lr=1e-5`).
   - `0.8B-v4`: `r=16` SFT (`1.2` epochs, `lr=4e-5`, `--exclude-deltanet-gates` freezing recurrent Gated DeltaNet state gates) + `r=8` on-policy GRPO (`24` active updates, `lr=6e-6`).
   - Fuses into BF16 with `--wise-alpha 0.5` (`0.5 * W_base + 0.5 * W_ft`) on CPU and quantizes to `Q4_K_M` GGUF.

## Evaluation results (`N = 1,514` items per run, `Q4_K_M` GGUF)

Evaluated with the Python re-implementation of the native `<tools>` loop in `bench_industry.py` (`llama-server` chat completions + the C daemon's `/api/search` endpoint for retrieval and `/api/calc` C rational `mgpu_rechen` for `calc` (Python `Fraction` fallback only)) against stock `Default <think>` and fair iso-harness `No-Think` (`enable_thinking=False`) controls:

| Benchmark (`N`) | `0.8B Base` (`No-Think`) | `0.8B-v3` | `0.8B-v4` (`<think>`) | `2B Base` (`No-Think`) | `2B-v3` | `2B-v4` (`<think>`) | `2B-v4` (`No-Think`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bamboogle** (`125`, SubEM / F1) | 12.80% / 5.3% | 10.40% / 8.6% | **19.20% / 12.5%** | **24.00%** / 8.2% | 23.20% / **16.4%** | 19.20% / 12.6% | 20.00% / 9.8% |
| **Google FRAMES** (`150`, SubEM / F1) | **9.33%** / 7.9% | 6.00% / 7.4% | **9.33% / 9.6%** | 13.33% / 10.1% | 8.00% / **13.0%** | **14.00%** / 9.1% | 10.00% / 6.4% |
| **BFCL v3 Live Simple** (`258`, AST) | 35.66% | 51.94% | **60.08%** | 59.69% | 68.99% | **69.38%** | 55.43% |
| **BFCL v3 Irrelevance** (`240`, Abstain) | **94.17%** | 63.75% | 63.33% | 90.83% | 74.17% | 74.58% | **91.25%** |
| **Google IFEval** (`541`, Strict / Loose) | **52.68% / 66.3%** | 16.82% / 30.5% | 39.74% / 54.7% | **64.88% / 77.6%** | 39.93% / 52.8% | 55.08% / 69.8% | 58.78% / 73.9% |
| **OpenAI GSM8K** (`200`, `calc` tool) | 36.50% | 23.50% | **47.50%** | 66.00% | 53.50% | 66.00% | **67.50%** |
| **6-benchmark unweighted mean** | **40.19%** | 28.73% | 39.86% | **53.12%** | 44.63% | 49.71% | 50.49% |

The summary table uses the top-level `bench/industry/industry_*.json` files and the WiSE-FT `0.5` configuration consistently. These tables match the rescored top-level `bench/industry/industry_*.json` files (official IFEval/BFCL graders, 2026-12-18; `bench/industry/grader_rescore_summary.json`). It omits wall-clock times because the baseline files mix runs with very different timings (696.1s vs 173.2s on 2B; 550.8s vs 119.8s on 0.8B) against the same unpinned search cache. See `bench/industry/PROVENANCE.md` for the exact slug mapping and known provenance gaps: the final WiSE-FT `0.5` outputs, `_v4fixed` baselines, `_wise05*` snapshots, `_fixed`/`*_fulllora`, and the first Full-LoRA snapshots are unscripted GPU-pod artifacts (`remote_wave4_run.sh` as committed fuses with the default `--wise-alpha 1.0`), and `_v4fixed` / `_fixed` have `total_elapsed_s` inconsistent with the committed sequential harness.

Uncertainty bounds (95% Wilson CI, paired McNemar/bootstrap tests, baseline spread) are in `bench/industry/STATISTICS.md` (single greedy run per model).

## Wave-5 (`v5`) status: experimental / unreleased

Wave-5 seeds/scripts are in the repository for development, but no v5 weights or dedicated v5 evaluation are published. Its IFEval target synthesizer uses **greedy-only pass-or-drop** selection (no best-of-K rejection sampling against the evaluation verifier); do not promote v5 checkpoints without a dedicated v5 evaluation committed alongside them.

## Commands

```bash
cd forge
uv venv --python 3.12 && uv pip install -e ".[cuda]"

# Fuse PEFT adapter on CPU with 50/50 WiSE-FT (--wise-alpha 0.5) & quantize to Q4_K_M GGUF
python scripts/fuse_peft_cpu.py \
  --base Qwen/Qwen3.5-2B \
  --adapter outputs/adapter_2b_v4 \
  --out outputs/fused_2b_v4 \
  --wise-alpha 0.5

inkling-forge export-gguf \
  --hf-dir outputs/fused_2b_v4 \
  --out-dir ../models \
  --stem inkling-2-distill-qwen3.5-2b-v4 \
  --quants Q4_K_M

# Run the 1,514-item benchmark suite (add --no-think for non-thinking mode)
HF_HUB_DISABLE_XET=1 inkling-forge bench-industry \
  --label "Inkling-2-Distill-Qwen3.5-2B-v4" \
  --slug "inkling_2b_v4" \
  --engine-url http://127.0.0.1:8081 \
  --daemon-url http://127.0.0.1:8080 \
  --out-json ../bench/industry/industry_inkling_2b_v4.json \
  --submissions-dir ../bench/industry/submissions \
  --frames-n 150 \
  --workers 16
```
