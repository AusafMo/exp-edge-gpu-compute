#!/usr/bin/env python3
"""
publish_hf_release.py - Generates and updates model cards and dataset cards for
                        Inkling-2-Distill-Qwen3.5 (v2, v3, v4) on Hugging Face Hub.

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


def build_benchmark_markdown_table(ind_dir: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    m_2b_v4 = _load_json_if_exists(ind_dir / "industry_inkling_2b_v4.json")
    m_2b_v4_nt = _load_json_if_exists(ind_dir / "industry_inkling_2b_v4_nothink.json")
    m_2b_v3 = _load_json_if_exists(ind_dir / "industry_inkling_2b_v3.json")
    m_2b_v2 = _load_json_if_exists(ind_dir / "industry_inkling_2b_v2.json")
    m_2b_nt = _load_json_if_exists(ind_dir / "industry_qwen35_2b_base_nothink_v4.json")
    m_2b_base = _load_json_if_exists(ind_dir / "industry_qwen35_2b_base.json")

    m_08_v4 = _load_json_if_exists(ind_dir / "industry_inkling_0_8b_v4.json")
    m_08_v4_nt = _load_json_if_exists(ind_dir / "industry_inkling_0_8b_v4_nothink.json")
    m_08_v3 = _load_json_if_exists(ind_dir / "industry_inkling_0_8b_v3.json")
    m_08_v2 = _load_json_if_exists(ind_dir / "industry_inkling_0_8b_v2.json")
    m_08_nt = _load_json_if_exists(ind_dir / "industry_qwen35_0_8b_base_nothink_v4.json")
    m_08_base = _load_json_if_exists(ind_dir / "industry_qwen35_0_8b_base.json")

    rows = [
        ("Bamboogle (`N=125`, Multi-hop search SubEM)", ("splits", "bamboogle", "sub_em_pct")),
        ("Bamboogle (`N=125`, Token F1)", ("splits", "bamboogle", "f1_pct")),
        ("Google FRAMES (`N=150`, 2 to 4 hop Wiki SubEM)", ("splits", "frames", "acc_pct")),
        ("BFCL v3 Live Simple (`N=258`, Function AST)", ("splits", "bfcl_live_simple", "ast_acc_pct")),
        ("BFCL v3 Irrelevance (`N=240`, Tool abstention)", ("splits", "bfcl_irrelevance", "acc_pct")),
        ("Google IFEval (`N=541`, Prompt Strict)", ("splits", "ifeval", "prompt_level_strict_acc_pct")),
        ("OpenAI GSM8K (`N=200`, `calc` tool test)", ("splits", "gsm8k", "acc_pct")),
        ("6-benchmark unweighted mean (`N=1,514`)", ("industry_macro_avg_pct",)),
    ]

    lines = [
        "| Benchmark | `0.8B` `No-Think` Base | `0.8B-v3` | **`0.8B-v4` (`<think>`)** | `2B` `No-Think` Base | `2B-v3` | **`2B-v4` (`<think>`)** | **`2B-v4` (`No-Think`)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for title, path in rows:
        lines.append(
            f"| {title} | {_fmt_pct(m_08_nt, *path)} | {_fmt_pct(m_08_v3, *path)} | **{_fmt_pct(m_08_v4, *path)}** | "
            f"{_fmt_pct(m_2b_nt, *path)} | {_fmt_pct(m_2b_v3, *path)} | **{_fmt_pct(m_2b_v4, *path)}** | **{_fmt_pct(m_2b_v4_nt, *path)}** |"
        )

    return "\n".join(lines), {
        "2b_v4": m_2b_v4,
        "2b_v4_nt": m_2b_v4_nt,
        "2b_v3": m_2b_v3,
        "2b_v2": m_2b_v2,
        "2b_nt": m_2b_nt,
        "2b_base": m_2b_base,
        "0.8b_v4": m_08_v4,
        "0.8b_v4_nt": m_08_v4_nt,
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
        else f"[`{hf_namespace}/{repo_name}-GGUF`](https://huggingface.co/{repo_name}-GGUF)".replace(
            "https://huggingface.co/Inkling", f"https://huggingface.co/{hf_namespace}/Inkling"
        )
    )

    newer_banner = ""
    if version_tag in ("v2", "v3"):
        v4_target = repo_name.replace(f"-{version_tag}", "-v4")
        newer_banner = (
            f"> **Newer checkpoint available:** [`{hf_namespace}/{v4_target}`]"
            f"(https://huggingface.co/{hf_namespace}/{v4_target}) unifies on native OpenAI `<tools>`, "
            f"adds 850 decontaminated trajectories + 50/50 WiSE-FT interpolation, and lifts macro score from "
            f"`44.63% -> 49.71%` (`<think>`) / `50.49%` (`No-Think`) on `2B`, and "
            f"`28.73% -> 39.86%` (`<think>`) / `38.39%` (`No-Think`) on `0.8B`.\n\n"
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
- wise-ft
- tool-use
- function-calling
- edge-ai
- qwen3.5
- gguf
{model_index_block}---

# {repo_name}

{newer_banner}`{repo_name}` is an experimental tool-calling and multi-hop search fine-tune of [`{base_model}`](https://huggingface.co/{base_model}) (`{gguf_size}` in `Q4_K_M` GGUF), trained with two-stage masked LoRA SFT + on-policy GRPO RL and merged via 50/50 WiSE-FT (`0.5 * W_base + 0.5 * W_ft`).

- Companion weights: {companion}
- Code and C11 runtime: [`AusafMo/exp-edge-gpu-compute`](https://github.com/AusafMo/exp-edge-gpu-compute)
- Training trajectories and per-item evaluation logs: [`{hf_namespace}/Inkling-2-Edge-Orchestrator-MultiTurn-v2`](https://huggingface.co/datasets/{hf_namespace}/Inkling-2-Edge-Orchestrator-MultiTurn-v2) (`0 / 3,774` 13-gram and 8-gram held-out evaluation overlaps)

## Wave-4 (`v4`) training setup

1. **Unified native `<tools>` data (`850` SFT trajectories + `266` GRPO scenarios):** Multi-hop atomic `web_search` and `calc` trajectories adapted from `MuSiQue` (`CC-BY-4.0`), `1:1` contrastive function calling and domain-matched irrelevance abstention adapted from `APIGen` (`CC-BY-4.0`) and `OASST2` (`Apache-2.0`), strict verifier-checked formatting replay from `Tulu-3` (`ODC-BY`), and `GSM8K` train-split arithmetic (`MIT`), plus teacher trajectories from `Inkling-2-Mini` (`Apache-2.0`).
2. **Segment-delta masked SFT + On-Policy GRPO + 50/50 WiSE-FT:**
   - `2B-v4`: `r=32` SFT (`1.5` epochs, `lr=6e-5`) + `r=16` on-policy GRPO (`32` active non-zero-variance updates across 7 deterministic RLVR verifiers, `lr=1e-5`).
   - `0.8B-v4`: `r=16` SFT (`1.2` epochs, `lr=4e-5`, recurrent Gated DeltaNet gate projections frozen) + `r=8` on-policy GRPO (`24` active updates, `lr=6e-6`).
   - Fused at `--wise-alpha 0.5` (`0.5 * W_base + 0.5 * W_ft`) to retain base instruction following alongside specialist tool gains (both the `0.5` WiSE-FT and `1.0` full-LoRA artifacts are included in the repository).

## Evaluation against fair `No-Think` iso-harness base controls (`N = 1,514` items/run)

Evaluated in `Q4_K_M` GGUF (`temperature = 0.0`) with the Python re-implementation of the native `<tools>` loop in `bench_industry.py` (`llama-server` chat completions + the C daemon's `/api/search` endpoint for retrieval and `/api/calc` C rational `mgpu_rechen` for `calc`) against the same stock controls. The table uses the WiSE-FT `0.5` checkpoint for every `v4` column; `total_elapsed_s` is omitted because the committed baseline runs disagree by ~4–4.6x in wall time against an unpinned search cache, and unscripted `_v4fixed`/`_fixed` artifacts have timings inconsistent with the sequential harness. See the repository's `bench/industry/PROVENANCE.md` for details:

{bench_table}

### Where `v4` improves and where it trades off

- **`0.8B-v4` (`522 MB`) beats `0.8B-Base (No-Think)` on 3 of 6 benchmarks and ties 1:** `BFCL Live Simple` rises `+24.42 pts` (`35.66% -> 60.08%`), `GSM8K` rises `+11.00 pts` (`36.50% -> 47.50%`), `Bamboogle` rises `+6.40 pts` (`12.80% -> 19.20%`, F1 `5.3% -> 12.5%`), and `FRAMES` matches `9.33%` (`9.6%` vs `7.9%` F1). It loses `IFEval` prompt-strict (`52.68% -> 39.74%`) and `BFCL Irrelevance` (`94.17% -> 63.33%`). Macro: `39.86%` (`<think>`) / `38.39%` (`No-Think`) vs `40.19%` base (`+11.13 pts` over `v3`'s `28.73%` for `<think>`).
- **`2B-v4` (`1.26 GB`) reaches `49.71%` (`<think>`) / `50.49%` (`No-Think`) macro vs `v3`'s `44.63%` (`+5.08` / `+5.86`), but remains below `2B-Base (No-Think)` `53.12%`:** `BFCL Live Simple` reaches `69.38%` (`<think>`; `+0.39 pts` over `v3`'s `68.99%`, `+9.69 pts` over `2B-Base No-Think`), `FRAMES` reaches `14.00%`, `GSM8K` reaches `67.50%` (`No-Think`) / `66.00%` (`<think>`), and `BFCL Irrelevance` goes from `v3`'s `74.17%` to `74.58%` (`<think>`) / `91.25%` (`No-Think`).
- **Trade-off on standalone prose formatting (`IFEval`):** Adapting `0.8B` and `2B` models on `850` tool trajectories still costs `6.10 pts` on `2B` `IFEval` (`v4 No-Think` `58.78%` vs `Base No-Think` `64.88%`; `v4 <think>` `55.08%`, `-9.80 pts`) and `5.36` to `12.94 pts` on `0.8B` `IFEval` (`Base No-Think` `52.68%` vs `v4 No-Think` `47.32%` and `v4 <think>` `39.74%`). Workloads focused on strict copywriting constraints without tools are better served by stock `{base_model}` with `enable_thinking=False`.

## Quickstart (`llama.cpp` and `transformers`)

Pass standard OpenAI JSON-Schema `tools=[...]` (`web_search`, `calc`, or custom schemas) to `llama-server` (`/v1/chat/completions`) or `tokenizer.apply_chat_template`. Add `"chat_template_kwargs": {{"enable_thinking": False}}` for fast non-thinking responses, or leave default `<think>` enabled when multi-step tool argument planning is prioritized.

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

Released under **Apache-2.0** (`LICENSE`, `NOTICE`). Built on [`{base_model}`](https://huggingface.co/{base_model}) (`Apache-2.0`) using permissive upstream sources: Thinking Machines Lab [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`Apache-2.0`), `MuSiQue` (`CC-BY-4.0`), `APIGen` (`CC-BY-4.0`), `Tulu-3` (`ODC-BY`), `OASST2` (`Apache-2.0`), and `GSM8K` / `UltraChat` (`MIT`).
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
- grpo
size_categories:
- 1K<n<10K
---

# Inkling-2-Edge-Orchestrator-MultiTurn (`850` Wave-4 + `499` Wave-3 Trajectories + Full Evaluation Logs)

Code and C11 runtime: [`AusafMo/exp-edge-gpu-compute`](https://github.com/AusafMo/exp-edge-gpu-compute)

This dataset archives the decontaminated SFT trajectories, GRPO RLVR scenarios, and per-item evaluation outputs (`0 / 3,774` 13-gram and 8-gram held-out test overlaps) for `Inkling-2-Distill-Qwen3.5-{{0.8B,2B}}` (`v2`, `v3`, and `v4`).

### Contents

1. `wave4_v4_verified.jsonl` (`850` unified native `<tools>` SFT trajectories) and `wave4_v4_grpo_scenarios.jsonl` (`266` on-policy GRPO RLVR scenarios across 7 verifiable reward buckets).
2. `train.jsonl` (`339` Wave-2/3 trajectories) and `wave3_fc_verified.jsonl` (`160` Wave-3 native `<tools>` trajectories).
3. `eval_wave4_v4/` and `benchmarks/`: Full `1,514`-item evaluation JSON summaries and per-item submission logs across `Base`, `No-Think`, `v2`, `v3`, and `v4` (`WiSE-FT 0.5` and `full-LoRA 1.0`).

{bench_table}
"""


def push_cards_and_benchmarks(repo_root: Path, hf_ns: str, token: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    ind_dir = repo_root / "bench" / "industry"
    bench_table, metrics = build_benchmark_markdown_table(ind_dir)

    cards_to_push = [
        ("Inkling-2-Distill-Qwen3.5-2B-v4", "Qwen/Qwen3.5-2B", "Qwen3.5-2B", "1.26 GB", False, "v4", metrics["2b_v4_nt"]),
        ("Inkling-2-Distill-Qwen3.5-2B-v4-GGUF", "Qwen/Qwen3.5-2B", "Qwen3.5-2B", "1.26 GB", True, "v4", metrics["2b_v4_nt"]),
        ("Inkling-2-Distill-Qwen3.5-0.8B-v4", "Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B", "522 MB", False, "v4", metrics["0.8b_v4"]),
        ("Inkling-2-Distill-Qwen3.5-0.8B-v4-GGUF", "Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B", "522 MB", True, "v4", metrics["0.8b_v4"]),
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
            commit_message="Correct v3/score narrative and publish symmetric No-Think iso-harness evaluation",
        )
        if v_tag == "v4":
            for legal_fn in ("LICENSE", "NOTICE"):
                lp = repo_root / legal_fn
                if lp.exists():
                    api.upload_file(
                        path_or_fileobj=str(lp),
                        path_in_repo=legal_fn,
                        repo_id=rid,
                        repo_type="model",
                        commit_message=f"Include Apache-2.0 {legal_fn}",
                    )
        print(f"[HF-Card] Updated https://huggingface.co/{rid}", flush=True)

    ds_rid = f"{hf_ns}/Inkling-2-Edge-Orchestrator-MultiTurn-v2"
    ds_card = build_dataset_card(hf_ns, bench_table)
    api.upload_file(
        path_or_fileobj=ds_card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=ds_rid,
        repo_type="dataset",
        commit_message="Update dataset card with Wave-4 (v4) 850-trajectory and iso-harness evaluation summary",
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
