#!/usr/bin/env python3
"""
publish_hf_release.py - Generates and updates model cards, dataset cards, and benchmark archives
                        for Inkling-2-Distill-Qwen3.5 on Hugging Face Hub.

Reads HF_TOKEN or HUGGING_FACE_HUB_TOKEN from environment or ~/.env without printing secrets.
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
    return "-"


def _fmt_delta(v_new: Any, v_base: Any) -> str:
    if isinstance(v_new, (int, float)) and isinstance(v_base, (int, float)):
        diff = v_new - v_base
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.2f} pts"
    return "-"


def build_benchmark_markdown_table(ind_dir: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    m_2b_v3 = _load_json_if_exists(ind_dir / "industry_inkling_2b_v3.json")
    m_2b_v2 = _load_json_if_exists(ind_dir / "industry_inkling_2b_v2.json")
    m_2b_nt = _load_json_if_exists(ind_dir / "industry_qwen35_2b_base_nothink.json")
    m_2b_base = _load_json_if_exists(ind_dir / "industry_qwen35_2b_base.json")
    m_08_v3 = _load_json_if_exists(ind_dir / "industry_inkling_0_8b_v3.json")
    m_08_v2 = _load_json_if_exists(ind_dir / "industry_inkling_0_8b_v2.json")
    m_08_nt = _load_json_if_exists(ind_dir / "industry_qwen35_0_8b_base_nothink.json")
    m_08_base = _load_json_if_exists(ind_dir / "industry_qwen35_0_8b_base.json")

    rows = [
        ("Bamboogle (`N=125`, Multi-hop search SubEM)", ("splits", "bamboogle", "sub_em_pct")),
        ("Google FRAMES (`N=150`, 2 to 4 hop Wiki SubEM)", ("splits", "frames", "acc_pct")),
        ("Google FRAMES (`N=150`, Token F1)", ("splits", "frames", "f1_pct")),
        ("BFCL v3 Live Simple (`N=258`, Function AST)", ("splits", "bfcl_live_simple", "ast_acc_pct")),
        ("BFCL v3 Irrelevance (`N=240`, Tool abstention)", ("splits", "bfcl_irrelevance", "acc_pct")),
        ("Google IFEval (`N=541`, Prompt Strict)", ("splits", "ifeval", "prompt_level_strict_acc_pct")),
        ("OpenAI GSM8K (`N=200`, Math test)", ("splits", "gsm8k", "acc_pct")),
        ("6-benchmark unweighted mean (`N=1,514`)", ("industry_macro_avg_pct",)),
    ]

    lines = [
        "| Benchmark | `0.8B` Default `<think>` | `0.8B` `No-Think` (Fair) | **`0.8B-v3`** | `2B` Default `<think>` | `2B` `No-Think` (Fair) | **`2B-v3`** | `2B-v3` vs. `No-Think` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for title, path in rows:
        s_08b = _fmt_pct(m_08_base, *path)
        s_08nt = _fmt_pct(m_08_nt, *path)
        s_08v3 = _fmt_pct(m_08_v3, *path)
        s_2bb = _fmt_pct(m_2b_base, *path)
        s_2bnt = _fmt_pct(m_2b_nt, *path)
        s_2bv3 = _fmt_pct(m_2b_v3, *path)
        delta = _fmt_delta(_get_num(m_2b_v3, path), _get_num(m_2b_nt, path))
        lines.append(f"| {title} | {s_08b} | {s_08nt} | **{s_08v3}** | {s_2bb} | {s_2bnt} | **{s_2bv3}** | {delta} |")

    s_08b_t = f"{m_08_base.get('total_elapsed_s', 0):.1f}s" if m_08_base else "-"
    s_08nt_t = f"{m_08_nt.get('total_elapsed_s', 0):.1f}s" if m_08_nt else "-"
    s_08v3_t = f"{m_08_v3.get('total_elapsed_s', 0):.1f}s" if m_08_v3 else "-"
    s_2bb_t = f"{m_2b_base.get('total_elapsed_s', 0):.1f}s" if m_2b_base else "-"
    s_2bnt_t = f"{m_2b_nt.get('total_elapsed_s', 0):.1f}s" if m_2b_nt else "-"
    s_2bv3_t = f"{m_2b_v3.get('total_elapsed_s', 0):.1f}s" if m_2b_v3 else "-"
    lines.append(f"| Suite GPU wall-clock time (`1,514` items) | {s_08b_t} | {s_08nt_t} | {s_08v3_t} | {s_2bb_t} | {s_2bnt_t} | {s_2bv3_t} | - |")

    return "\n".join(lines), {
        "2b_v3": m_2b_v3,
        "2b_v2": m_2b_v2,
        "2b_nt": m_2b_nt,
        "2b_base": m_2b_base,
        "0.8b_v3": m_08_v3,
        "0.8b_v2": m_08_v2,
        "0.8b_nt": m_08_nt,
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
            f"> **Newer checkpoint available:** [`{hf_namespace}/{v3_target}`]"
            f"(https://huggingface.co/{hf_namespace}/{v3_target}) adds native `<tools>` function-calling "
            f"trajectories (`+27.52 pts` on `BFCL Live Simple AST`).\n\n"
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
- grpo
- tool-use
- function-calling
- edge-ai
- qwen3.5
- gguf
{model_index_block}---

# {repo_name}

{v2_banner}`{repo_name}` is an experimental tool-routing and multi-hop search fine-tune of [`{base_model}`](https://huggingface.co/{base_model}) (`{gguf_size}` in `Q4_K_M` GGUF), trained with two-stage LoRA SFT + on-policy GRPO on `499` verified trajectories sampled from Thinking Machines Lab's [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`+ DSpark`).

- Companion weights: {companion}
- Code and C11 runtime: [`AusafMo/exp-edge-gpu-compute`](https://github.com/AusafMo/exp-edge-gpu-compute)
- Training trajectories and `12,112` evaluation logs: [`{hf_namespace}/Inkling-2-Edge-Orchestrator-MultiTurn-v2`](https://huggingface.co/datasets/{hf_namespace}/Inkling-2-Edge-Orchestrator-MultiTurn-v2) (`0 / 2,655` 13-gram train/test overlaps)

## Training setup

1. **Masked SFT (`r=64, alpha=128` across all 186 linear matrices):** Sets `labels = -100` on `<tools>...</tools>` and retrieved `<tool_response>...</tool_response>` spans across `339` multi-turn search/abstention traces and `160` AST-verified `APIGen` + Hammer-2.1 irrelevance traces.
2. **On-policy GRPO (`r=32`):** Runs $G=4$ live rollouts per step with `0 MB` extra-VRAM reference KL via `disable_adapter()`, then merges both LoRA stages (`rank 96`) into BF16 and `Q4_K_M` GGUF.

## Evaluation against both `Default <think>` and fair `No-Think` base controls

Under a mobile token cap (`<= 512` to `1,280` tokens per turn, `temperature = 0.0`, `Q4_K_M` GGUF on a 16-slot `RTX PRO 4500`), stock `Qwen3.5` with default `<think>` enabled frequently runs out of tokens mid-thought. Flipping `enable_thinking=False` (`No-Think`) gives the fair iso-budget baseline:

{bench_table}

### Where this checkpoint helps vs. where it regresses

- **Gains over `No-Think` Base:** Multi-hop search on `Bamboogle` (`23.20%` vs. `12.80%` on `2B`, `10.40%` vs. `7.20%` on `0.8B`), multi-hop `FRAMES` token F1 (`13.01%` vs. `7.03%` on `2B`), and schema function calling on `BFCL Live Simple` (`65.12%` vs. `56.59%` on `2B`; `50.00%` vs. `34.11%` on `0.8B`). Keeping `<think>` short (`~150` to `250` tokens) helps multi-step query planning and argument mapping compared to disabling thinking altogether.
- **Regressions vs. `No-Think` Base:** Adapting all linear layers at `lr = 2.8e-4` on `499` examples with `<think>` enabled on every turn and zero `IFEval`-style formatting replay degraded standalone formatting (`IFEval`: `40.85%` vs. `64.70%`), standalone math (`GSM8K`: `53.50%` vs. `64.00%`), and tool irrelevance abstention (`74.17%` vs. `90.42%`). For workloads dominated by strict formatting constraints rather than multi-hop retrieval or tool calls, stock `{base_model}` with `enable_thinking=False` is stronger.

## Usage

### 1. Native OpenAI function calling
Pass standard OpenAI JSON-Schema `tools=[...]` to `tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True)` or `llama-server` (`/v1/chat/completions`).

### 2. Multi-turn `<search>` and `<<expr = result>>` loop (`mgpu-daemon`)
```python
SYSTEM_PROMPT = \"\"\"System Clock: Monday, December 14, 2026.
You are MGPU-Edge, a compact local assistant and tool orchestrator.
Tools:
- Web search: when external or time-sensitive facts are needed, emit `<search>concise neutral query</search>` and wait for `<tool_response>`. If `<tool_response>` lacks a requested detail or names an intermediate entity needing follow-up, emit another `<search>`.
- Exact 64-bit rational math: write arithmetic expressions as `<<expr = result>>`.
When no external lookup is needed, reply directly and naturally.\"\"\"
```

### Quickstart (`llama.cpp` and `transformers`)
```bash
llama-server -m {gguf_fn} -ngl 99 -fa on -c 8192 --port 8081
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{hf_namespace}/{repo_name.replace('-GGUF', '')}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype="bfloat16", device_map="auto")
```

## License and attribution

Released under **Apache-2.0** (see `LICENSE` and `NOTICE`). Built on [`{base_model}`](https://huggingface.co/{base_model}) (`Apache-2.0`) using teacher trajectories from Thinking Machines Lab's [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`Apache-2.0`) and function-calling seed schemas adapted from `APIGen` (`CC-BY-4.0`).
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
- tool-use
- function-calling
- multi-turn
- abstention
size_categories:
- n<1K
---

# Inkling-2-Edge-Orchestrator-MultiTurn (`499` Verified Trajectories + `12,112` Evaluation Logs)

Code and C11 runtime: [`AusafMo/exp-edge-gpu-compute`](https://github.com/AusafMo/exp-edge-gpu-compute)

This dataset contains `499` verified, 13-gram decontaminated (`0 / 2,655` test overlaps across 8 benchmarks) trajectories sampled from Thinking Machines Lab's `Inkling-2-Mini` (`+ DSpark`), along with all `12,112` per-item evaluation outputs (`8` configurations x `1,514` test items).

### Files

1. `train.jsonl` (`339` multi-turn search, rational math, and conversational abstention trajectories):
   - `chat_abstain` (`120`), `commonsense_abstain` (`103`), `compute_abstain` (`67`), `search_1hop` (`34`), `search_2hop` (`15`).
2. `wave3_fc_verified.jsonl` (`160` native `<tools>` trajectories):
   - `fc_call` (`111` AST-verified calls adapted from `argilla/apigen-function-calling`, `CC-BY-4.0`) and `fc_abstain` (`49` Hammer-2.1 tool-masked irrelevance abstentions).
3. `benchmarks/` (`12,112` official evaluation predictions across `Default <think>`, fair `No-Think`, `v2`, and `v3`):

{bench_table}
"""


def push_cards_and_benchmarks(repo_root: Path, hf_ns: str, token: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    ind_dir = repo_root / "bench" / "industry"
    bench_table, metrics = build_benchmark_markdown_table(ind_dir)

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

    for repo_name, base_m, sz_lbl, gguf_sz, is_gguf, v_tag, m_obj in cards_to_push:
        rid = f"{hf_ns}/{repo_name}"
        card_md = build_model_card(repo_name, base_m, sz_lbl, gguf_sz, is_gguf, v_tag, bench_table, m_obj, hf_ns)
        api.upload_file(
            path_or_fileobj=card_md.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=rid,
            repo_type="model",
            commit_message="Add fair No-Think iso-budget baselines, wall-clock timings, and regression analysis",
        )
        print(f"[HF-Card] Updated https://huggingface.co/{rid}", flush=True)

    ds_rid = f"{hf_ns}/Inkling-2-Edge-Orchestrator-MultiTurn-v2"
    ds_card = build_dataset_card(hf_ns, bench_table)
    api.upload_file(
        path_or_fileobj=ds_card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=ds_rid,
        repo_type="dataset",
        commit_message="Add fair No-Think iso-budget baselines and 12,112-item evaluation summary",
    )
    for fn in ("industry_qwen35_2b_base_nothink.json", "industry_qwen35_0_8b_base_nothink.json"):
        api.upload_file(
            path_or_fileobj=str(ind_dir / fn),
            path_in_repo=f"benchmarks/{fn}",
            repo_id=ds_rid,
            repo_type="dataset",
            commit_message=f"Archive {fn} iso-budget baseline",
        )
    for sub_slug in ("qwen35_2b_base_nothink", "qwen35_0_8b_base_nothink"):
        sub_p = ind_dir / "submissions" / sub_slug
        if sub_p.is_dir():
            api.upload_folder(
                folder_path=str(sub_p),
                path_in_repo=f"benchmarks/submissions/{sub_slug}",
                repo_id=ds_rid,
                repo_type="dataset",
                commit_message=f"Archive per-item evaluation logs for {sub_slug}",
            )
    print(f"[HF-Dataset] Updated https://huggingface.co/datasets/{ds_rid}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--namespace", type=str, default="")
    ap.add_argument("--push-cards", action="store_true")
    args = ap.parse_args()

    if not args.push_cards:
        table, _ = build_benchmark_markdown_table(args.repo_root / "bench" / "industry")
        print(table)
        return

    token = _load_hf_token_safely()
    if not token:
        raise SystemExit("ERROR: Missing HF_TOKEN in environment or ~/.env.")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    hf_ns = args.namespace.strip() or api.whoami()["name"]
    push_cards_and_benchmarks(args.repo_root, hf_ns, token)


if __name__ == "__main__":
    main()
