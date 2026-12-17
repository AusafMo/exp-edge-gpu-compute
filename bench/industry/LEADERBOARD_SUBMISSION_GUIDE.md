# Public Leaderboard Submission Guide (`Inkling-2-Distill-Qwen3.5-v3`)

## 1. Berkeley Function-Calling Leaderboard (`BFCL v4` — Official PR Opened!)
- **Live Official PR (`ShishirPatil/gorilla#1410`):** https://github.com/ShishirPatil/gorilla/pull/1410
- **Live Leaderboard:** https://huggingface.co/spaces/gorilla-llm/berkeley-function-calling-leaderboard
- **Pre-Generated Official `bfcl-eval` Submission JSONLs (`v3`):**
  - `bench/industry/submissions/inkling_2b_v3/BFCL_v3_live_simple_result.json` (`N=258`, **`68.99%` AST**)
  - `bench/industry/submissions/inkling_2b_v3/BFCL_v3_irrelevance_result.json` (`N=240`, **`74.17%` Abstention**)
  - `bench/industry/submissions/inkling_0_8b_v3/BFCL_v3_live_simple_result.json` (`N=258`, **`51.94%` AST**)
  - `bench/industry/submissions/inkling_0_8b_v3/BFCL_v3_irrelevance_result.json` (`N=240`, **`63.75%` Abstention**)
- **How to Submit:**
  1. Register `MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3` and `MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v3` in `ShishirPatil/gorilla` (`berkeley-function-calling-leaderboard/bfcl_eval/constants/model_config.py`) using `Qwen35FCHandler` (`FC` mode).
  2. Open a PR or post the public HF repo links in Gorilla Discord `#leaderboard-submission`.

## 2. GAIA & Galileo Agent Leaderboards (Active Multi-Step Tool / Search Agents)
- **GAIA Leaderboard:** https://huggingface.co/spaces/gaia-benchmark/leaderboard (submit prediction JSONL produced by `mgpu-daemon` + `MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v3`).
- **Galileo Agent Leaderboard:** https://huggingface.co/spaces/galileo-ai/agent-leaderboard
- **Open LLM Leaderboard v2 (Archived Reference Space):** https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard (Note: underscore `_` in Space slug; automated `IFEval` + `GSM8K` evaluation remains reproducible locally via `lm-evaluation-harness` and `inkling-forge bench-industry`).

## 3. Search-R1 / Multi-Hop Agentic RAG (`Bamboogle` + `Google FRAMES`)
Full per-item prediction traces with hop-by-hop `<search>` queries and wire byte counts:
- `bench/industry/submissions/inkling_2b_v3/bamboogle_predictions.jsonl` (`N=125`, **`23.20%` Sub-EM / `16.44%` F1**)
- `bench/industry/submissions/inkling_2b_v3/frames_predictions.jsonl` (`N=150`, **`8.00%` Acc / `13.01%` F1**)
- `bench/industry/submissions/inkling_0_8b_v3/bamboogle_predictions.jsonl` (`N=125`, **`10.40%` Sub-EM**)
- `bench/industry/submissions/inkling_0_8b_v3/frames_predictions.jsonl` (`N=150`, **`6.00%` Acc**)

---

## Complete 6-Model × 1,514-Item (`9,084` Evaluations) Scorecard

| Official Industry Benchmark | `Qwen3.5-0.8B` Base | `0.8B-v2` | **`Inkling-2-Distill-0.8B-v3`** | `Qwen3.5-2B` Base | `2B-v2` | **`Inkling-2-Distill-2B-v3`** | `2B-v3` vs Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bamboogle** (`N=125` Full, Multi-Hop Search SubEM) | 0.00% | 12.80% | **10.40%** | 20.00% | 23.20% | **23.20%** | **+3.20 pts** |
| **Google FRAMES** (`N=150` Stratified, 2–4 Hop Wiki + Math) | 0.00% | 3.33% | **6.00%** | 10.67% | 8.00% | **8.00%** | **-2.67 pts** |
| **BFCL v3/v4 Irrelevance** (`N=240` Full, Tool Abstention) | 71.67% | 71.67% | **63.75%** | 80.00% | 82.92% | **74.17%** | **-5.83 pts** |
| **BFCL v3/v4 Live Simple** (`N=258` Full, Enterprise AST) | 56.59% | 22.48% | **51.94%** | 68.22% | 39.53% | **68.99%** | **+0.77 pts** |
| **Google IFEval** (`N=541` Full, Prompt Strict / Inst Loose) | 1.11% | 21.44% (33.7%) | **16.82% (30.46%)** | 1.29% | 36.60% (51.2%) | **39.93% (52.76%)** | **+38.64 pts** |
| **OpenAI GSM8K** (`N=200` Test, `Rechen-Q64` Rational) | 0.00% | 25.50% | **23.50%** | 13.00% | 57.50% | **53.50%** | **+40.50 pts** |
| **6-Pillar Industry Macro Average (`N=1,514` / model)** | 21.56% | 26.20% | **28.73%** | 32.20% | 41.29% | **44.63%** | **+12.43 pts** |
