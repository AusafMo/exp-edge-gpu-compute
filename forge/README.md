# inkling-forge

`inkling-forge` (`Apache-2.0`) is the post-training, 13-gram decontamination, GGUF quantization, and benchmark package inside [`exp-edge-gpu-compute`](https://github.com/AusafMo/exp-edge-gpu-compute).

It trains `Qwen/Qwen3.5-0.8B` (`522 MB` `Q4_K_M`) and `Qwen/Qwen3.5-2B` (`1.26 GB` `Q4_K_M`) on verified multi-turn web search (`<search> -> <tool_response>`), OpenAI JSON-Schema function calling (`<tools> -> <tool_call>`), tool abstention, and 64-bit fraction offloading (`<<expr = result>>`) sampled from Thinking Machines Lab's `Inkling-2-Mini` (`+ DSpark`).

## How the pipeline works

1. **13-gram decontamination (`src/inkling_forge/decontaminate.py`):** Checks every candidate prompt against `2,655` official evaluation prompts (`Bamboogle`, `Google FRAMES`, `BFCL Irrelevance`, `BFCL Live Simple`, `Google IFEval`, `GSM8K-test`, `SimpleQA`, `MMLU-Pro`) and drops any overlap (`0 / 2,655` overlaps in the released `499`-trajectory set).
2. **Token loss masking (`src/inkling_forge/multiturn.py`):** Sets `labels = -100` on `system`, `<tools>...</tools>`, `user`, and every retrieved `<tool_response>...</tool_response>` span so gradient updates apply only to assistant reasoning and tool decisions.
3. **Two-stage LoRA SFT + GRPO (`scripts/remote_wave3_train.py`, `scripts/fuse_peft_cpu.py`):**
   - Stage 1 runs LoRA SFT (`r=64, alpha=128`) across all 12 language-model linear module types (`186` matrices across the 24 Gated DeltaNet, Full-Attention, and SwiGLU layers) on `499` verified traces (`339` multi-turn search/abstention traces + `160` AST-verified `APIGen` and Hammer-2.1 irrelevance traces).
   - Stage 2 merges Stage 1, attaches an `r=32` LoRA adapter, and runs on-policy group rollouts ($G=4$) computing reference log-probabilities via `disable_adapter()` (`0 MB` extra VRAM), then stacks the two LoRA adapters (`rank 96`) for CPU BF16 fusion and `llama.cpp` `Q4_K_M` quantization.

## Evaluation results (`N = 1,514` items per run, `Q4_K_M` GGUF)

Evaluated against both stock `Default <think>` (under the mobile token cap) and stock `No-Think` (`enable_thinking=False`, the fair iso-budget control):

| Benchmark (`N`) | `0.8B Base` (`No-Think`) | `0.8B-v3` (`522 MB`) | `2B Base` (Default `<think>`) | `2B Base` (`No-Think`) | `2B-v3` (`1.26 GB`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bamboogle** (`125`, SubEM / F1) | 7.20% / 5.3% | **10.40% / 8.6%** | 20.00% / 5.7% | 12.80% / 6.7% | **23.20% / 16.4%** |
| **Google FRAMES** (`150`, SubEM / F1) | **6.00% / 8.9%** | **6.00%** / 7.4% | 10.67% / 1.3% | **8.67%** / 7.0% | 8.00% / **13.0%** |
| **BFCL v3 Live Simple** (`258`, AST) | 34.11% | **50.00%** | **65.50%** | 56.59% | **65.12%** |
| **BFCL v3 Irrelevance** (`240`, Abstain) | **94.58%** | 63.75% | 80.00% | **90.42%** | 74.17% |
| **Google IFEval** (`541`, Strict / Loose) | **51.94% / 66.0%** | 16.82% / 30.3% | 1.29% / 1.0% | **64.70% / 77.7%** | 40.85% / 53.2% |
| **OpenAI GSM8K** (`200`, Test) | **36.50%** | 23.50% | 13.00% | **64.00%** | 53.50% |
| **6-benchmark unweighted mean** | **38.39%** | 28.41% | 31.74% | **49.53%** | 44.14% |
| **Suite GPU wall-clock time** | **`481.9s`** | `650.0s` | `712.4s` | **`447.3s`** | `759.9s` |

Concise `<think>` distillation improves multi-hop search (`+10.40 pts` on `Bamboogle`, `13.0%` vs. `7.0%` F1 on `FRAMES`) and live function-calling schema resolution (`+8.53 pts` on `2B`, `+15.89 pts` on `0.8B` over `No-Think`), while high-LR adaptation (`2.8e-4`) on only `499` examples without general formatting replay causes forgetting on `IFEval`, `GSM8K`, and `BFCL Irrelevance` relative to `No-Think` Base.

## Commands

```bash
cd forge
uv venv --python 3.12 && uv pip install -e ".[cuda]"

# Fuse PEFT adapter on CPU (0% GPU usage) & quantize to Q4_K_M GGUF
python scripts/fuse_peft_cpu.py \
  --base Qwen/Qwen3.5-2B \
  --adapter runs/wave3_qwen35_2b/peft_adapter_r96 \
  --out runs/wave3_qwen35_2b/fused_hf

inkling-forge export-gguf \
  --hf-dir runs/wave3_qwen35_2b/fused_hf \
  --out-dir ../models \
  --stem inkling-2-distill-qwen3.5-2b-v3 \
  --quants Q4_K_M

# Run the 1,514-item benchmark suite (add --no-think for non-thinking base controls)
HF_HUB_DISABLE_XET=1 inkling-forge bench-industry \
  --label "Inkling-2-Distill-Qwen3.5-2B-v3" \
  --slug "inkling_2b_v3" \
  --engine-url http://127.0.0.1:8081 \
  --daemon-url http://127.0.0.1:8080 \
  --out-json ../bench/industry/industry_inkling_2b_v3.json \
  --submissions-dir ../bench/industry/submissions \
  --workers 16
```
