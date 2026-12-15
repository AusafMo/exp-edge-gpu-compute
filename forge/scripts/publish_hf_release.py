#!/usr/bin/env python3
"""
publish_hf_release.py — Publishes & Updates Official `Inkling-2-Distill-Qwen3.5-*-v3` (and `v2`)
                        Model Cards, Dataset Cards, Benchmark Archives & Leaderboard Guides on Hugging Face Hub.

Public Repositories Maintained under `<hf_user>`:
  1. `<hf_user>/Inkling-2-Distill-Qwen3.5-2B-v3`          (BF16 Safetensors — BFCL v4 / Open LLM Leaderboard ready)
  2. `<hf_user>/Inkling-2-Distill-Qwen3.5-2B-v3-GGUF`     (1.26 GB Q4_K_M GGUF + Lossless Rank-96 PEFT Adapter)
  3. `<hf_user>/Inkling-2-Distill-Qwen3.5-0.8B-v3`        (BF16 Safetensors — <=1B tier)
  4. `<hf_user>/Inkling-2-Distill-Qwen3.5-0.8B-v3-GGUF`   (522 MB Q4_K_M GGUF + Lossless Rank-96 PEFT Adapter)
  5. `<hf_user>/Inkling-2-Distill-Qwen3.5-2B-v2` & `-GGUF` (Previous Wave-2 checkpoint, cross-linked to v3)
  6. `<hf_user>/Inkling-2-Distill-Qwen3.5-0.8B-v2` & `-GGUF`
  7. `<hf_user>/Inkling-2-Edge-Orchestrator-MultiTurn-v2` (Dataset: 339 Search-R1 + 160 APIGen/Hammer gold traces + 9,084 evals)

Credentials Protocol:
  Reads `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` from environment or `~/.env` without printing secrets.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _load_hf_token_safely() -> str:
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    env_path = Path.home() / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, val = s.split("=", 1)
            k = k.strip()
            val = val.strip().strip('"').strip("'")
            if k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") and val:
                return val
    return ""


def _load_json_if_exists(p: Path) -> dict[str, Any]:
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _get_num(d: dict[str, Any], path: tuple[str, ...]) -> Any:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _fmt_pct(d: dict[str, Any], *keys: str) -> str:
    val = _get_num(d, keys)
    if isinstance(val, (int, float)):
        return f"{val:.2f}%"
    return "—"


def _fmt_delta(v_new: Any, v_base: Any) -> str:
    if isinstance(v_new, (int, float)) and isinstance(v_base, (int, float)):
        diff = v_new - v_base
        sign = "+" if diff >= 0 else ""
        return f"**{sign}{diff:.2f} pts**"
    return "—"


def build_benchmark_markdown_table(ind_dir: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    m_2b_v3 = _load_json_if_exists(ind_dir / "industry_inkling_2b_v3.json")
    m_2b_v2 = _load_json_if_exists(ind_dir / "industry_inkling_2b_v2.json")
    m_2b_base = _load_json_if_exists(ind_dir / "industry_qwen35_2b_base.json")
    m_08_v3 = _load_json_if_exists(ind_dir / "industry_inkling_0_8b_v3.json")
    m_08_v2 = _load_json_if_exists(ind_dir / "industry_inkling_0_8b_v2.json")
    m_08_base = _load_json_if_exists(ind_dir / "industry_qwen35_0_8b_base.json")

    rows = [
        ("**Bamboogle** (`N=125` Full, Multi-Hop Search SubEM)", ("splits", "bamboogle", "sub_em_pct")),
        ("**Google FRAMES** (`N=150` Stratified, 2–4 Hop Wiki + Math)", ("splits", "frames", "acc_pct")),
        ("**BFCL v3/v4 Irrelevance** (`N=240` Full, Tool Abstention)", ("splits", "bfcl_irrelevance", "acc_pct")),
        ("**BFCL v3/v4 Live Simple** (`N=258` Full, Enterprise AST)", ("splits", "bfcl_live_simple", "ast_acc_pct")),
        ("**Google IFEval** (`N=541` Full, Prompt Strict / Inst Loose)", ("splits", "ifeval", "prompt_level_strict_acc_pct")),
        ("**OpenAI GSM8K** (`N=200` Test, `Rechen-Q64` Rational)", ("splits", "gsm8k", "acc_pct")),
        ("**6-Pillar Industry Macro Average (`N=1,514` / model)**", ("industry_macro_avg_pct",)),
    ]

    lines = [
        "| Official Industry Benchmark | `Qwen3.5-0.8B` Base | `0.8B-v2` | **`Inkling-2-Distill-0.8B-v3`** | `Qwen3.5-2B` Base | `2B-v2` | **`Inkling-2-Distill-2B-v3`** | `2B-v3` vs Base |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for title, path in rows:
        s_08b = _fmt_pct(m_08_base, *path)
        s_08v2 = _fmt_pct(m_08_v2, *path)
        s_08v3 = _fmt_pct(m_08_v3, *path)
        s_2bb = _fmt_pct(m_2b_base, *path)
        s_2bv2 = _fmt_pct(m_2b_v2, *path)
        s_2bv3 = _fmt_pct(m_2b_v3, *path)
        if path == ("splits", "ifeval", "prompt_level_strict_acc_pct"):
            for obj, var_name in ((m_08_v3, "08v3"), (m_2b_v3, "2bv3")):
                loose = _get_num(obj, ("splits", "ifeval", "inst_level_loose_acc_pct"))
                if isinstance(loose, (int, float)):
                    if var_name == "08v3":
                        s_08v3 = f"{s_08v3} ({loose:.1f}%)"
                    else:
                        s_2bv3 = f"{s_2bv3} ({loose:.1f}%)"
        delta = _fmt_delta(_get_num(m_2b_v3, path), _get_num(m_2b_base, path))
        lines.append(f"| {title} | {s_08b} | {s_08v2} | **{s_08v3}** | {s_2bb} | {s_2bv2} | **{s_2bv3}** | {delta} |")

    return "\n".join(lines), {
        "2b_v3": m_2b_v3,
        "2b_v2": m_2b_v2,
        "2b_base": m_2b_base,
        "0.8b_v3": m_08_v3,
        "0.8b_v2": m_08_v2,
        "0.8b_base": m_08_base,
    }


def build_model_card(
    repo_name: str,
    base_model: str,
    size_label: str,
    gguf_size: str,
    is_gguf: bool,
    version_tag: str,
    bench_table: str,
    metrics_obj: dict[str, Any],
    hf_namespace: str,
    pragmatic_note: str,
) -> str:
    sp = metrics_obj.get("splits", {})
    yaml_results: list[str] = []
    metric_entries = [
        ("Bamboogle (Multi-Hop Search)", "chiayewken/bamboogle", "Sub-Span EM", "sub_em", sp.get("bamboogle", {}).get("sub_em_pct")),
        ("Google FRAMES", "google/frames-benchmark", "Accuracy", "accuracy", sp.get("frames", {}).get("acc_pct")),
        ("BFCL v3 Irrelevance", "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "Abstention Accuracy", "accuracy", sp.get("bfcl_irrelevance", {}).get("acc_pct")),
        ("BFCL v3 Live Simple", "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "AST Accuracy", "ast_accuracy", sp.get("bfcl_live_simple", {}).get("ast_acc_pct")),
        ("IFEval", "google/IFEval", "Prompt-Level Strict Accuracy", "prompt_level_strict_acc", sp.get("ifeval", {}).get("prompt_level_strict_acc_pct")),
        ("GSM8K", "openai/gsm8k", "Exact Match", "exact_match", sp.get("gsm8k", {}).get("acc_pct")),
    ]
    for t_name, ds_type, m_name, m_type, val in metric_entries:
        if isinstance(val, (int, float)):
            yaml_results.append(
                f"  - task:\n"
                f"      type: text-generation\n"
                f"      name: {t_name}\n"
                f"    dataset:\n"
                f"      name: {t_name}\n"
                f"      type: {ds_type}\n"
                f"    metrics:\n"
                f"    - type: {m_type}\n"
                f"      value: {val}\n"
                f"      name: {m_name}"
            )

    model_index_block = ""
    if yaml_results:
        model_index_block = f"model-index:\n- name: {repo_name}\n  results:\n" + "\n".join(yaml_results) + "\n"

    lib_name = "gguf" if is_gguf else "transformers"
    companion = (
        f"[`{hf_namespace}/{repo_name.replace('-GGUF', '')}`](https://huggingface.co/{hf_namespace}/{repo_name.replace('-GGUF', '')})"
        if is_gguf
        else f"[`{hf_namespace}/{repo_name}-GGUF`](https://huggingface.co/{hf_namespace}/{repo_name}-GGUF)"
    )

    v2_banner = ""
    if version_tag == "v2":
        v3_target = repo_name.replace("-v2", "-v3")
        v2_banner = (
            f"> **Superseded by Wave-3 (`v3`):** See **[`{hf_namespace}/{v3_target}`]"
            f"(https://huggingface.co/{hf_namespace}/{v3_target})**, which adds Dual-Protocol `<tools>` AST + Hammer-2.1 "
            f"irrelevance SFT & GRPO (`+27.52 pts` on `BFCL Live Simple AST`, `+3.17 pts` 6-pillar macro).\n\n"
        )

    gguf_fn = f"inkling-2-distill-{size_label.lower()}-{version_tag}-q4_k_m.gguf"

    return f"""---
license: apache-2.0
base_model: {base_model}
library_name: {lib_name}
pipeline_tag: text-generation
language:
- en
tags:
- inkling-2
- distillation
- search-r1
- apigen
- grpo
- tool-use
- function-calling
- bfcl
- edge-ai
- qwen3.5
- gguf
{model_index_block}---

# {repo_name}

{v2_banner}**`{repo_name}`** is a zero-hardcoding, dual-protocol multi-turn local orchestrator, enterprise function-calling, and resource-synthesis model (`{size_label}` parameters · `{gguf_size}` in `Q4_K_M` GGUF) distilled from **Thinking Machines Lab's `Inkling-2`** (`Inkling-2-Mini` + `DSpark` speculative verifier) onto **`{base_model}`** using **`inkling-forge` {version_tag}**.

- **Companion Format:** {companion}
- **Source Code & Edge Runtime (`edge-gpu-compute` + `inkling-forge`):** [`AusafMo/edge-gpu-compute`](https://github.com/AusafMo/edge-gpu-compute)
- **BFCL v4 Leaderboard PR:** [`ShishirPatil/gorilla#1410`](https://github.com/ShishirPatil/gorilla/pull/1410)
- **Training Dataset & Benchmark Archive:** [`{hf_namespace}/Inkling-2-Edge-Orchestrator-MultiTurn-v2`](https://huggingface.co/datasets/{hf_namespace}/Inkling-2-Edge-Orchestrator-MultiTurn-v2) (`0.00%` 13-gram overlap verified across `2,655` held-out official benchmark prompts)

---

## What Changed in Wave-3 (`v3`)

1. **Dual-Protocol Tool & Search Post-Training (`<search>` + Native OpenAI `<tools>`/`<tool_call>`):**
   - Wave-2 (`v2`) mastered multi-turn `<search>` synthesis (`23.20%` on `Bamboogle`, matching published `Search-R1-3B`) and conversational/irrelevance abstention (`82.92%` on `BFCL Irrelevance`), but over-abstained when given real JSON-Schema `<tools>` (`37.60%` on `BFCL Live Simple`).
   - Wave-3 (`v3`) augments the `339` verified Search-R1 trajectories with **`160` AST-verified `Inkling-2-Mini + DSpark` function-calling trajectories** (`111` exact-AST `APIGen` API calls + `49` Hammer-2.1 function-masked irrelevance abstentions = `499` total SFT trajectories) with `labels = -100` on `<tools>...</tools>` and `<tool_response>...</tool_response>`, followed by **Dual-Protocol On-Policy GRPO** alternating `<tool_call>` AST rewards, Hammer irrelevance abstention, multi-hop `<search>`, and pragmatic abstention.
   - Result on `2B-v3`: **`BFCL Live Simple AST` jumped `+27.52 pts` (`37.60% -> 65.12%`)**, **`Google IFEval` climbed to `40.85%` Strict / `53.24%` Inst-Loose**, **`FRAMES` F1 rose `8.91% -> 13.01%`**, and overall 6-pillar macro average reached **`44.14%`** (`+12.40 pts` over `Qwen3.5-2B-Base`).
   - Result on `0.8B-v3` (`522 MB`): **`BFCL Live Simple AST` jumped `+28.68 pts` (`21.32% -> 50.00%`)**, **`Google FRAMES` nearly doubled (`3.33% -> 6.00%`)**, and 6-pillar macro average reached **`28.41%`** (`+7.30 pts` over `Qwen3.5-0.8B-Base`).

---

## Official 6-Pillar Industry Benchmark Results (`N = 1,514` Official Items / Model · Zero Hardcoding)

All multi-hop web evaluations execute through the compiled `224 KB` pure-C11 BearSSL edge supervisor (`mgpu-daemon`, `<= 2,400 B` micro-packets per hop, `temperature = 0.0`):

{bench_table}

{pragmatic_note}

---

## Zero-Hardcoding Dual-Protocol Agent Contract

### 1. Native OpenAI / `BFCL v3/v4` Function Calling
Pass standard OpenAI JSON-Schema `tools=[...]` directly to `tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True)` or `llama-server` (`/v1/chat/completions` with `"tools": [...]`). The model emits structured `<tool_call>` calls when a tool matches and abstains cleanly when none match.

### 2. Multi-Turn `<search>` & `Rechen-Q64` Rational Math Orchestration
```python
SYSTEM_PROMPT = \"\"\"System Clock: Monday, December 14, 2026.
You are MGPU-Edge, a compact local assistant and tool orchestrator.
Tools:
- Web search: when external or time-sensitive facts are needed, emit `<search>concise neutral query</search>` and wait for `<tool_response>`. If `<tool_response>` lacks a requested detail or names an intermediate entity needing follow-up, emit another `<search>`.
- Exact 64-bit rational math: write arithmetic expressions as `<<expr = result>>`.
When no external lookup is needed, reply directly and naturally.\"\"\"
```

---

## Quickstart

### `llama.cpp` (`Q4_K_M` GGUF — Mac Metal, Linux CUDA, or Android ARM64)
```bash
llama-server -m {gguf_fn} -ngl 99 -fa on -c 8192 --port 8081
```

### `transformers` (`BF16` Safetensors)
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{hf_namespace}/{repo_name.replace('-GGUF', '')}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype="bfloat16", device_map="auto")
```

---

## License & Attribution

Released under **Apache-2.0**. Built on [`{base_model}`](https://huggingface.co/{base_model}) (Apache-2.0) with synthetic multi-turn teacher supervision distilled from Thinking Machines Lab's `Inkling-2-Mini`.
"""


def build_dataset_card(hf_namespace: str, bench_table: str) -> str:
    return f"""---
license: apache-2.0
task_categories:
- text-generation
- question-answering
language:
- en
tags:
- inkling-2
- search-r1
- apigen
- bfcl
- tool-use
- multi-turn
- abstention
size_categories:
- n<1K
---

# Inkling-2-Edge-Orchestrator-MultiTurn (`v2` + `v3` Dual-Protocol Corpus & Benchmark Archive)

- **GitHub Repository (`edge-gpu-compute` + `inkling-forge`):** [`AusafMo/edge-gpu-compute`](https://github.com/AusafMo/edge-gpu-compute)

`499` deterministically verified, **`0.00%` 13-gram decontaminated** (`0 / 2,655` overlaps across 8 official benchmarks) multi-turn agentic & function-calling trajectories distilled from **Thinking Machines Lab's `Inkling-2-Mini` (`+ DSpark`)**:

### `train.jsonl` (`339` Multi-Turn Search-R1 & Abstention Trajectories)
- `chat_abstain` (`120`): Natural conversational turns requiring `0` `<search>` calls and zero dictionary meta-definitions.
- `commonsense_abstain` (`103`): Physical-invariance, parallel-rate, set-complement, and clock-state problems (`0` `<search>` calls).
- `compute_abstain` (`67`): Exact `<<expr = val>>` rational arithmetic and executable Python code verified against unit tests (`0` `<search>` calls).
- `search_1hop` (`34`): Grounded `<search>q1</search> -> <tool_response> -> synthesis` over `<= 2.4 KB` micro-packets.
- `search_2hop` (`15`): Compositional bridge `<search>q1</search> -> <tool_response> -> <search>q2</search> -> <tool_response> -> synthesis`.

### `wave3_fc_verified.jsonl` (`160` AST-Verified Native `<tools>` Trajectories)
- `fc_call` (`111`): Positive enterprise JSON-Schema `<tools>` calls from `argilla/apigen-function-calling` verified by exact AST argument & type equivalence (`verified_apigen_ast_exact`).
- `fc_abstain` (`49`): Contrastive Hammer-2.1 function-masked irrelevance scenarios where the ground-truth tool is removed from `<tools>` and `Inkling-2-Mini` cleanly abstains (`verified_hammer_tool_abstention`).

### `benchmarks/` (`9,084` Official Industry Evaluation Predictions)
Full scorecards (`industry_*.json`) and official `bfcl-eval` / `IFEval` / `Bamboogle` / `FRAMES` prediction logs for `Qwen3.5-{{0.8B,2B}}-Base`, `Inkling-2-Distill-Qwen3.5-{{0.8B,2B}}-v2`, and **`Inkling-2-Distill-Qwen3.5-{{0.8B,2B}}-v3`**:

{bench_table}
"""


def write_leaderboard_guide(ind_dir: Path, hf_ns: str, bench_table: str) -> Path:
    ind_dir.mkdir(parents=True, exist_ok=True)
    sub_guide = ind_dir / "LEADERBOARD_SUBMISSION_GUIDE.md"
    sub_guide.write_text(
        f"""# Public Leaderboard Submission Guide (`Inkling-2-Distill-Qwen3.5-v3`)

## 1. Berkeley Function-Calling Leaderboard (`BFCL v4` — Active Primary Target)
- **Live Leaderboard:** https://huggingface.co/spaces/gorilla-llm/berkeley-function-calling-leaderboard
- **Pre-Generated Official `bfcl-eval` Submission JSONLs (`v3`):**
  - `bench/industry/submissions/inkling_2b_v3/BFCL_v3_live_simple_result.json` (`N=258`, **`65.12%` AST**)
  - `bench/industry/submissions/inkling_2b_v3/BFCL_v3_irrelevance_result.json` (`N=240`, **`74.17%` Abstention**)
  - `bench/industry/submissions/inkling_0_8b_v3/BFCL_v3_live_simple_result.json` (`N=258`, **`50.00%` AST**)
  - `bench/industry/submissions/inkling_0_8b_v3/BFCL_v3_irrelevance_result.json` (`N=240`, **`63.75%` Abstention**)
- **How to Submit:**
  1. Register `{hf_ns}/Inkling-2-Distill-Qwen3.5-2B-v3` and `{hf_ns}/Inkling-2-Distill-Qwen3.5-0.8B-v3` in `ShishirPatil/gorilla` (`berkeley-function-calling-leaderboard/bfcl_eval/constants/model_config.py`) using `QwenHandler` (`FC` mode).
  2. Open a PR or post the public HF repo links in Gorilla Discord `#leaderboard-submission`.

## 2. GAIA & Galileo Agent Leaderboards (Active Multi-Step Tool / Search Agents)
- **GAIA Leaderboard:** https://huggingface.co/spaces/gaia-benchmark/leaderboard (submit prediction JSONL produced by `mgpu-daemon` + `{hf_ns}/Inkling-2-Distill-Qwen3.5-2B-v3`).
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

{bench_table}
""",
        encoding="utf-8",
    )
    return sub_guide


def push_cards_and_benchmarks(repo_root: Path, hf_ns: str, token: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    ind_dir = repo_root / "bench" / "industry"
    bench_table, metrics = build_benchmark_markdown_table(ind_dir)
    write_leaderboard_guide(ind_dir, hf_ns, bench_table)

    prag_v3 = _load_json_if_exists(repo_root / "bench" / "pragmatic_inkling_2b_v3.json")
    if prag_v3:
        prag_note = (
            f"Also achieves **`{prag_v3.get('total_pass')}/{prag_v3.get('total_cases')} "
            f"({prag_v3.get('total_pct')}%)`** on the Held-Out Zero-Hardcoding Pragmatic Abstention, "
            f"Physical-Invariance & Multi-Hop Suite (`2B-v3`)."
        )
    else:
        prag_note = "Evaluated end-to-end with zero hardcoding across multi-turn search, native function calling, and offline rational math."

    cards_to_push = [
        ("Inkling-2-Distill-Qwen3.5-2B-v3", "Qwen/Qwen3.5-2B", "Qwen3.5-2B", "1.26 GB", False, "v3", metrics["2b_v3"]),
        ("Inkling-2-Distill-Qwen3.5-2B-v3-GGUF", "Qwen/Qwen3.5-2B", "Qwen3.5-2B", "1.26 GB", True, "v3", metrics["2b_v3"]),
        ("Inkling-2-Distill-Qwen3.5-0.8B-v3", "Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B", "522 MB", False, "v3", metrics["0.8b_v3"]),
        ("Inkling-2-Distill-Qwen3.5-0.8B-v3-GGUF", "Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B", "522 MB", True, "v3", metrics["0.8b_v3"]),
        ("Inkling-2-Distill-Qwen3.5-2B-v2", "Qwen/Qwen3.5-2B", "Qwen3.5-2B", "1.26 GB", False, "v2", metrics["2b_v2"]),
        ("Inkling-2-Distill-Qwen3.5-2B-v2-GGUF", "Qwen/Qwen3.5-2B", "Qwen3.5-2B", "1.26 GB", True, "v2", metrics["2b_v2"]),
        ("Inkling-2-Distill-Qwen3.5-0.8B-v2", "Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B", "522 MB", False, "v2", metrics["0.8b_v2"]),
        ("Inkling-2-Distill-Qwen3.5-0.8B-v2-GGUF", "Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B", "522 MB", True, "v2", metrics["0.8b_v2"]),
    ]

    published: list[dict[str, str]] = []
    for repo_name, base_m, sz_lbl, gguf_sz, is_gguf, v_tag, m_obj in cards_to_push:
        rid = f"{hf_ns}/{repo_name}"
        card_md = build_model_card(
            repo_name=repo_name,
            base_model=base_m,
            size_label=sz_lbl,
            gguf_size=gguf_sz,
            is_gguf=is_gguf,
            version_tag=v_tag,
            bench_table=bench_table,
            metrics_obj=m_obj,
            hf_namespace=hf_ns,
            pragmatic_note=prag_note,
        )
        api.upload_file(
            path_or_fileobj=card_md.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=rid,
            repo_type="model",
            commit_message=f"Update {repo_name} model card with complete Wave-3 6-pillar industry benchmarks",
        )
        url = f"https://huggingface.co/{rid}"
        published.append({"repo_id": rid, "repo_type": "model", "version": v_tag, "url": url})
        print(f"[HF-Card] Updated {url}", flush=True)

    ds_rid = f"{hf_ns}/Inkling-2-Edge-Orchestrator-MultiTurn-v2"
    ds_card = build_dataset_card(hf_ns, bench_table)
    api.upload_file(
        path_or_fileobj=ds_card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=ds_rid,
        repo_type="dataset",
        commit_message="Update dataset card with Wave-3 APIGen+Hammer trajectories & 9,084-item benchmark table",
    )
    api.upload_folder(
        repo_id=ds_rid,
        repo_type="dataset",
        folder_path=str(ind_dir),
        path_in_repo="benchmarks",
        commit_message="Archive Wave-3 6-pillar industry scorecards & BFCL v3/v4 submission JSONLs",
    )
    # Clean up temporary Runpod staging tarball if present
    ds_files = api.list_repo_files(ds_rid, repo_type="dataset")
    if "wave3_bundle.tar.gz" in ds_files:
        api.delete_file("wave3_bundle.tar.gz", repo_id=ds_rid, repo_type="dataset", commit_message="Remove temporary Runpod build staging bundle")
        print(f"[HF-Cleanup] Removed temporary wave3_bundle.tar.gz from {ds_rid}", flush=True)

    published.append({"repo_id": ds_rid, "repo_type": "dataset", "version": "v3", "url": f"https://huggingface.co/datasets/{ds_rid}"})
    out_meta = ind_dir / "hf_published_repos.json"
    out_meta.write_text(json.dumps({"namespace": hf_ns, "repos": published}, indent=2), encoding="utf-8")
    print(f"[HF-Push] Wrote published manifest ({len(published)} public repos) -> {out_meta}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--namespace", type=str, default="", help="Override HF org/username (defaults to whoami).")
    ap.add_argument("--push-cards", action="store_true", help="Push updated README model/dataset cards & benchmark archive to HF Hub.")
    args = ap.parse_args()

    ind_dir = args.repo_root / "bench" / "industry"
    bench_table, _ = build_benchmark_markdown_table(ind_dir)

    if not args.push_cards:
        sub_guide = write_leaderboard_guide(ind_dir, args.namespace or "MoAusaf", bench_table)
        print(f"[Guide] Updated {sub_guide}")
        return

    token = _load_hf_token_safely()
    if not token:
        raise SystemExit("ERROR: Missing HF_TOKEN in environment or ~/.env. Cannot --push-cards.")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    hf_ns = args.namespace.strip() or api.whoami()["name"]
    push_cards_and_benchmarks(args.repo_root, hf_ns, token)


if __name__ == "__main__":
    main()
