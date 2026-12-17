#!/usr/bin/env python3
"""
report_benchmark_statistics.py — Uncertainty and paired-difference analysis for
the 6-benchmark industry tables.

Outputs:
  - bench/industry/benchmark_statistics.json
  - bench/industry/STATISTICS.md

Computed from the committed top-level JSON summaries (for N and scores) plus
per-item logs in bench/industry/submissions/ and the HF dataset's
eval_wave4_v4/submissions/ logs where a run's logs live only there.

Method:
  - ±1 binomial SE and 95% Wilson CI per binary split (Bamboogle SubEM, FRAMES
    acc, BFCL live AST, BFCL Irrelevance, IFEval prompt-strict, GSM8K acc).
  - Paired exact McNemar test + 95% paired bootstrap CI (10,000 resamples,
    seed=42) for v4 vs Base No-Think on the same items, for splits with per-item
    logs.
  - Baseline run-to-run spread for 2B Base No-Think across the three committed
    base runs (re-scored consistently with the official graders where logs exist).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "forge" / "src"))
sys.path.insert(0, str(REPO_ROOT / "forge" / "scripts"))

from inkling_forge.bench_industry import grade_bfcl_simple_ast, parse_qwen35_tool_calls  # noqa: E402
from inkling_forge.ifeval_verifier import grade_ifeval_item  # noqa: E402
from rescore_industry_graders import result_to_calls  # noqa: E402

DATASET_REPO = "MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2"
BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"

# Main-table rows (slug -> display label)
ROWS = [
    ("qwen35_2b_base", "2B Base (Default `<think>`)"),
    ("qwen35_2b_base_nothink_v4", "2B Base (No-Think)"),
    ("inkling_2b_v3", "2B-v3"),
    ("inkling_2b_v4", "2B-v4 (`<think>`)"),
    ("inkling_2b_v4_nothink", "2B-v4 (`No-Think`)"),
    ("qwen35_0_8b_base", "0.8B Base (Default `<think>`)"),
    ("qwen35_0_8b_base_nothink_v4", "0.8B Base (No-Think)"),
    ("inkling_0_8b_v3", "0.8B-v3"),
    ("inkling_0_8b_v4", "0.8B-v4 (`<think>`)"),
    ("inkling_0_8b_v4_nothink", "0.8B-v4 (`No-Think`)"),
]

# Where per-item logs live when they are not in local bench/industry/submissions/<slug>.
# kind: bam | frames | bfcl_live | bfcl_irr | ifeval
HF_LOGS: dict[str, dict[str, str]] = {
    "inkling_2b_v4": {k: "inkling_2b_v4_wise05" for k in ("bam", "frames", "bfcl_live", "bfcl_irr", "ifeval")},
    "inkling_2b_v4_nothink": {k: "inkling_2b_v4_wise05_nothink" for k in ("bam", "frames", "bfcl_live", "bfcl_irr", "ifeval")},
    "inkling_0_8b_v4": {k: "inkling_0_8b_v4_wise05" for k in ("bam", "frames", "bfcl_live", "bfcl_irr", "ifeval")},
    "inkling_0_8b_v4_nothink": {k: "inkling_0_8b_v4_wise05_nothink" for k in ("bam", "frames", "bfcl_live", "bfcl_irr", "ifeval")},
    "qwen35_2b_base_nothink_v4": {
        "bam": "qwen35_2b_base_nothink_v4fixed",
        "frames": "qwen35_2b_base_nothink_v4fixed",
        "bfcl_live": "qwen35_2b_base_nothink_v4harness",
        "bfcl_irr": "qwen35_2b_base_nothink_v4harness",
        "ifeval": "qwen35_2b_base_nothink_v4harness",
    },
    "qwen35_0_8b_base_nothink_v4": {
        "bam": "qwen35_0_8b_base_nothink_v4fixed",
        "frames": "qwen35_0_8b_base_nothink_v4fixed",
        "bfcl_live": "qwen35_0_8b_base_nothink_v4harness",
        "bfcl_irr": "qwen35_0_8b_base_nothink_v4harness",
        "ifeval": "qwen35_0_8b_base_nothink_v4harness",
    },
}

FILE_BY_KIND = {
    "bam": "bamboogle_predictions.jsonl",
    "frames": "frames_predictions.jsonl",
    "bfcl_live": "BFCL_v3_live_simple_result.json",
    "bfcl_irr": "BFCL_v3_irrelevance_result.json",
    "ifeval": "ifeval_input_response_data.jsonl",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def wilson_ci(p_pct: float, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    p = p_pct / 100.0
    se = math.sqrt(max(p * (1 - p), 0.0) / n) * 100.0 if n else 0.0
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(center * 100 - half * 100, 2), round(center * 100 + half * 100, 2), round(se, 2)


def mcnemar_exact(base: np.ndarray, v4: np.ndarray) -> tuple[float, int, int]:
    """Two-sided exact McNemar test on paired binary arrays. Returns (p, b, c)."""
    b = int(np.sum((~base) & v4))
    c = int(np.sum(base & (~v4)))
    n = b + c
    if n == 0:
        return 1.0, 0, 0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2**n)
    return min(1.0, 2.0 * tail), b, c


def paired_bootstrap_ci(base: np.ndarray, v4: np.ndarray, seed: int = 42, iters: int = 10000) -> tuple[float, float, float]:
    """Return (diff_pts, ci_lo, ci_hi) for v4 - base in percentage points (paired bootstrap)."""
    n = len(base)
    diff = (float(v4.mean()) - float(base.mean())) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    b = base[idx]
    v = v4[idx]
    boots = (v.mean(axis=1) - b.mean(axis=1)) * 100.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(diff, 2), round(float(lo), 2), round(float(hi), 2)


def main() -> None:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    ind_dir = REPO_ROOT / "bench" / "industry"
    sub_dir = ind_dir / "submissions"

    ifeval_rows = [dict(r) for r in load_dataset("google/IFEval", split="train")]
    prompt_to_ifeval = {str(r["prompt"]): r for r in ifeval_rows}

    bfcl_live = {r["id"]: r for r in load_jsonl(Path(hf_hub_download(BFCL_REPO, "BFCL_v3_live_simple.json", repo_type="dataset")))}
    bfcl_gt = {r["id"]: r["ground_truth"] for r in load_jsonl(Path(hf_hub_download(BFCL_REPO, "possible_answer/BFCL_v3_live_simple.json", repo_type="dataset")))}
    bfcl_irr = {r["id"]: r for r in load_jsonl(Path(hf_hub_download(BFCL_REPO, "BFCL_v3_irrelevance.json", repo_type="dataset")))}

    hf_cache: dict[str, Path] = {}

    def get_path(slug: str, kind: str) -> Path | None:
        fname = FILE_BY_KIND[kind]
        local = sub_dir / slug / fname
        if local.exists():
            return local
        source = HF_LOGS.get(slug, {}).get(kind, slug)
        key = f"{source}/{fname}"
        if key in hf_cache:
            return hf_cache[key]
        try:
            p = Path(hf_hub_download(DATASET_REPO, f"eval_wave4_v4/submissions/{source}/{fname}", repo_type="dataset"))
            hf_cache[key] = p
            return p
        except Exception:
            return None

    # ---- Collect per-item binary vectors for each row/split ----
    items: dict[str, dict[str, dict[str, Any]]] = {}
    for slug, _label in ROWS:
        doc = json.loads((ind_dir / f"industry_{slug}.json").read_text(encoding="utf-8"))
        items[slug] = {}
        # Bamboogle
        p = get_path(slug, "bam")
        if p is not None:
            rows = load_jsonl(p)
            items[slug]["bamboogle"] = {
                "bool": np.array([bool(r.get("sub_em")) for r in rows], dtype=bool),
                "f1": np.array([float(r.get("f1", 0.0)) for r in rows], dtype=float),
            }
        # FRAMES
        p = get_path(slug, "frames")
        if p is not None:
            rows = load_jsonl(p)
            items[slug]["frames"] = {
                "bool": np.array([bool(r.get("acc")) for r in rows], dtype=bool),
                "f1": np.array([float(r.get("f1", 0.0)) for r in rows], dtype=float),
            }
        # BFCL live simple
        p = get_path(slug, "bfcl_live")
        if p is not None:
            rows = load_jsonl(p)
            vals = []
            for r in rows:
                rid = r["id"]
                funcs = bfcl_live[rid]["function"]
                calls = result_to_calls(r["result"], funcs)
                vals.append(bool(grade_bfcl_simple_ast(calls, bfcl_gt[rid], funcs)))
            items[slug]["bfcl_live_simple"] = {"bool": np.array(vals, dtype=bool)}
        # BFCL irrelevance
        p = get_path(slug, "bfcl_irr")
        if p is not None:
            rows = load_jsonl(p)
            vals = []
            for r in rows:
                rid = r["id"]
                funcs = bfcl_irr[rid]["function"]
                calls = result_to_calls(r["result"], funcs)
                vals.append(len(calls) == 0)
            items[slug]["bfcl_irrelevance"] = {"bool": np.array(vals, dtype=bool)}
        # IFEval
        p = get_path(slug, "ifeval")
        if p is not None:
            responses = {str(r["prompt"]): r["response"] for r in load_jsonl(p)}
            vals = []
            for row in ifeval_rows:
                g = grade_ifeval_item(row["instruction_id_list"], row["kwargs"], responses[str(row["prompt"])])
                vals.append(bool(g["prompt_strict"]))
            items[slug]["ifeval"] = {"bool": np.array(vals, dtype=bool)}

    # ---- CIs from committed JSON N/scores ----
    split_fields = [
        ("bamboogle", "sub_em_pct", "Bamboogle SubEM"),
        ("frames", "acc_pct", "FRAMES acc"),
        ("bfcl_live_simple", "ast_acc_pct", "BFCL Live Simple"),
        ("bfcl_irrelevance", "acc_pct", "BFCL Irrelevance"),
        ("ifeval", "prompt_level_strict_acc_pct", "IFEval prompt-strict"),
        ("gsm8k", "acc_pct", "GSM8K"),
    ]
    ci_out: dict[str, Any] = {}
    for slug, _label in ROWS:
        doc = json.loads((ind_dir / f"industry_{slug}.json").read_text(encoding="utf-8"))
        ci_out[slug] = {}
        for sp, field, _pretty in split_fields:
            n = int(doc["splits"][sp]["n"])
            pct_val = float(doc["splits"][sp][field])
            lo, hi, se = wilson_ci(pct_val, n)
            ci_out[slug][sp] = {
                "n": n,
                "acc_pct": pct_val,
                "se_pct": se,
                "wilson95": [lo, hi],
            }

    # ---- Paired comparisons: v4 vs Base No-Think on the same items ----
    comparisons = [
        ("2B", "qwen35_2b_base_nothink_v4", "inkling_2b_v4", "2B-v4 (<think>) vs 2B Base No-Think"),
        ("2B", "qwen35_2b_base_nothink_v4", "inkling_2b_v4_nothink", "2B-v4 (No-Think) vs 2B Base No-Think"),
        ("0.8B", "qwen35_0_8b_base_nothink_v4", "inkling_0_8b_v4", "0.8B-v4 (<think>) vs 0.8B Base No-Think"),
        ("0.8B", "qwen35_0_8b_base_nothink_v4", "inkling_0_8b_v4_nothink", "0.8B-v4 (No-Think) vs 0.8B Base No-Think"),
    ]
    split_pretty = {
        "bamboogle": "Bamboogle SubEM",
        "frames": "FRAMES acc",
        "bfcl_live_simple": "BFCL Live Simple",
        "bfcl_irrelevance": "BFCL Irrelevance",
        "ifeval": "IFEval prompt-strict",
    }
    paired_out = []
    for tier, base_slug, v4_slug, label in comparisons:
        for sp, pretty in split_pretty.items():
            if sp not in items[base_slug] or sp not in items[v4_slug]:
                continue
            b = items[base_slug][sp]["bool"]
            v = items[v4_slug][sp]["bool"]
            if len(b) != len(v):
                raise SystemExit(f"length mismatch {label} {sp}: {len(b)} vs {len(v)}")
            diff, lo, hi = paired_bootstrap_ci(b, v)
            p, n_b, n_c = mcnemar_exact(b, v)
            paired_out.append(
                {
                    "tier": tier,
                    "comparison": label,
                    "base_slug": base_slug,
                    "v4_slug": v4_slug,
                    "split": sp,
                    "metric": pretty,
                    "n": len(b),
                    "base_pct": round(float(b.mean()) * 100, 2),
                    "v4_pct": round(float(v.mean()) * 100, 2),
                    "diff_pts": diff,
                    "bootstrap_ci95": [lo, hi],
                    "mcnemar_p": p,
                    "discordant_base_0_v4_1": n_b,
                    "discordant_base_1_v4_0": n_c,
                }
            )
            # F1 continuous metric where present
            if "f1" in items[base_slug][sp]:
                bf = items[base_slug][sp]["f1"]
                vf = items[v4_slug][sp]["f1"]
                if len(bf) == len(vf):
                    rng = np.random.default_rng(42)
                    idx = rng.integers(0, len(bf), size=(10000, len(bf)))
                    boots = (vf[idx].mean(axis=1) - bf[idx].mean(axis=1)) * 100.0
                    olo, ohi = np.percentile(boots, [2.5, 97.5])
                    paired_out.append(
                        {
                            "tier": tier,
                            "comparison": label,
                            "base_slug": base_slug,
                            "v4_slug": v4_slug,
                            "split": sp,
                            "metric": sp + " F1",
                            "n": len(bf),
                            "base_pct": round(float(bf.mean()) * 100, 2),
                            "v4_pct": round(float(vf.mean()) * 100, 2),
                            "diff_pts": round((float(vf.mean()) - float(bf.mean())) * 100, 2),
                            "bootstrap_ci95": [round(float(olo), 2), round(float(ohi), 2)],
                            "mcnemar_p": None,
                            "discordant_base_0_v4_1": None,
                            "discordant_base_1_v4_0": None,
                        }
                    )

    # ---- Baseline run-to-run spread (2B Base No-Think) ----
    # Three committed runs; top-level iso-budget + scripted v4harness + v4fixed.
    baseline_variance = {}
    # iso-budget top-level JSON (49.76)
    iso = json.loads((ind_dir / "industry_qwen35_2b_base_nothink.json").read_text(encoding="utf-8"))
    baseline_variance["iso_budget_run"] = {
        "slug": "qwen35_2b_base_nothink",
        "macro_avg_pct": iso["industry_macro_avg_pct"],
        "note": "top-level JSON; official-grader rescore where response logs exist",
    }
    # v4fixed final baseline (53.12)
    fixed = json.loads((ind_dir / "industry_qwen35_2b_base_nothink_v4.json").read_text(encoding="utf-8"))
    baseline_variance["v4fixed_run"] = {
        "slug": "qwen35_2b_base_nothink_v4",
        "macro_avg_pct": fixed["industry_macro_avg_pct"],
        "note": "final baseline row; IFEval/BFCL from v4harness logs, Bamboogle/FRAMES from v4fixed logs",
    }
    # scripted v4harness run: score from its raw JSON + official grader deltas for BFCL/IFEval logs
    harness_json = json.loads((ind_dir / "wave4_v4_all" / "industry_qwen35_2b_base_nothink_v4harness.json").read_text(encoding="utf-8"))
    base_harness_slug = "qwen35_2b_base_nothink_v4harness"  # not in ROWS; compute directly from HF logs
    # Bamboogle/FRAMES from its own HF logs (already official answer-repair unchanged)
    bam_p = Path(hf_hub_download(DATASET_REPO, "eval_wave4_v4/submissions/qwen35_2b_base_nothink_v4harness/bamboogle_predictions.jsonl", repo_type="dataset"))
    frm_p = Path(hf_hub_download(DATASET_REPO, "eval_wave4_v4/submissions/qwen35_2b_base_nothink_v4harness/frames_predictions.jsonl", repo_type="dataset"))
    bfcl_live_p = Path(hf_hub_download(DATASET_REPO, "eval_wave4_v4/submissions/qwen35_2b_base_nothink_v4harness/BFCL_v3_live_simple_result.json", repo_type="dataset"))
    bfcl_irr_p = Path(hf_hub_download(DATASET_REPO, "eval_wave4_v4/submissions/qwen35_2b_base_nothink_v4harness/BFCL_v3_irrelevance_result.json", repo_type="dataset"))
    if_p = Path(hf_hub_download(DATASET_REPO, "eval_wave4_v4/submissions/qwen35_2b_base_nothink_v4harness/ifeval_input_response_data.jsonl", repo_type="dataset"))
    bam_rows = load_jsonl(bam_p)
    frm_rows = load_jsonl(frm_p)
    live_rows = load_jsonl(bfcl_live_p)
    irr_rows = load_jsonl(bfcl_irr_p)
    if_rows = {str(r["prompt"]): r["response"] for r in load_jsonl(if_p)}
    bam_score = round(float(np.mean([bool(r.get("sub_em")) for r in bam_rows])) * 100, 2)
    frm_score = round(float(np.mean([bool(r.get("acc")) for r in frm_rows])) * 100, 2)
    live_ok = 0
    for r in live_rows:
        fid = r["id"]
        funcs = bfcl_live[fid]["function"]
        calls = result_to_calls(r["result"], funcs)
        live_ok += int(grade_bfcl_simple_ast(calls, bfcl_gt[fid], funcs))
    live_score = round(100.0 * live_ok / len(live_rows), 2)
    irr_ok = 0
    for r in irr_rows:
        fid = r["id"]
        funcs = bfcl_irr[fid]["function"]
        calls = result_to_calls(r["result"], funcs)
        irr_ok += int(len(calls) == 0)
    irr_score = round(100.0 * irr_ok / len(irr_rows), 2)
    if_score = round(
        100.0 * sum(
            int(grade_ifeval_item(row["instruction_id_list"], row["kwargs"], if_rows[str(row["prompt"])])["prompt_strict"])
            for row in ifeval_rows
        ) / len(ifeval_rows),
        2,
    )
    gsm_score = harness_json["splits"]["gsm8k"]["acc_pct"]
    harness_macro = round((bam_score + frm_score + irr_score + live_score + if_score + gsm_score) / 6, 2)
    baseline_variance["v4harness_run_rescored"] = {
        "slug": "qwen35_2b_base_nothink_v4harness",
        "macro_avg_pct": harness_macro,
        "splits_prompt_strict_pct": {
            "bamboogle_subem": bam_score,
            "frames_acc": frm_score,
            "bfcl_irrelevance": irr_score,
            "bfcl_live_simple": live_score,
            "ifeval_prompt_strict": if_score,
            "gsm8k": gsm_score,
        },
        "note": "re-scored from HF v4harness logs with vendored official graders",
    }
    macs = [v["macro_avg_pct"] for v in baseline_variance.values()]
    baseline_variance["summary"] = {
        "values": macs,
        "range_pts": round(max(macs) - min(macs), 2),
        "note": "runs differ in timestamp/search-cache state (and iso-budget vs harness controls); not a multi-seed variance estimate, but shows baseline sensitivity at the ~1-3 pt scale.",
    }

    stats = {
        "method": {
            "ci": "±1 binomial SE and 95% Wilson score interval per split",
            "paired": "v4 vs Base No-Think on identical items; exact two-sided McNemar p-value; 95% paired bootstrap CI over 10,000 item resamples (seed=42)",
            "sampling": "single greedy run per model (temperature=0.0); no multi-seed repeats",
        },
        "confidence_intervals": ci_out,
        "paired_comparisons": paired_out,
        "baseline_variance_2b_nothink": baseline_variance,
    }
    (ind_dir / "benchmark_statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    # ---- Markdown report ----
    lines: list[str] = []
    lines.append("# Benchmark statistics: confidence intervals and paired differences\n")
    lines.append("All scores come from a **single greedy run** (`temperature = 0.0`) per model; no multi-seed repeats exist. This report adds uncertainty bounds from the committed per-item logs.\n")
    lines.append("## 1. Per-split 95% Wilson CI (±1 binomial SE)\n")
    lines.append("Cells: `score% [95% CI]` (`±SE`). Wilson intervals use the committed `n` and score; F1/continuous metrics are not binomial and are covered only in paired bootstrap comparisons below.\n")
    lines.append("| Model | Bamboogle SubEM | FRAMES acc | BFCL Live Simple | BFCL Irrelevance | IFEval prompt-strict | GSM8K |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for slug, label in ROWS:
        cells = []
        for sp, _f, _p in split_fields:
            c = ci_out[slug][sp]
            cells.append(f"{c['acc_pct']:.2f}% [{c['wilson95'][0]:.1f}–{c['wilson95'][1]:.1f}] (±{c['se_pct']:.1f})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("\nInterpretation: on ~125–258-item splits, a 95% interval is roughly ±4–8 points; single-item differences are ~0.4–0.8 pts.\n")
    lines.append("## 2. Paired v4 vs Base No-Think comparisons (same items)\n")
    lines.append("Exact two-sided McNemar test on discordant pairs + 95% paired bootstrap CI (10,000 resamples, seed=42). `p<0.05` rows are statistically clear; non-significant rows are within item-level uncertainty.\n")
    lines.append("| Comparison | Metric | N | Base | v4 | Diff (pts) | 95% bootstrap CI | McNemar p | discordant (b/c) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |")
    for r in paired_out:
        if r["mcnemar_p"] is None:
            p_txt = "—"
            disc = "—"
        else:
            p_txt = f"{r['mcnemar_p']:.4g}"
            disc = f"{r['discordant_base_0_v4_1']}/{r['discordant_base_1_v4_0']}"
        lines.append(
            f"| {r['comparison']} | {r['metric']} | {r['n']} | {r['base_pct']:.2f}% | {r['v4_pct']:.2f}% | {r['diff_pts']:+.2f} | "
            f"[{r['bootstrap_ci95'][0]:+.2f}, {r['bootstrap_ci95'][1]:+.2f}] | {p_txt} | {disc} |"
        )
    lines.append("\n## 3. Baseline run-to-run spread (2B Base No-Think)\n")
    bv = baseline_variance
    lines.append("| Run | Macro avg | Note |")
    lines.append("| :--- | ---: | :--- |")
    for key in ("iso_budget_run", "v4harness_run_rescored", "v4fixed_run"):
        v = bv[key]
        lines.append(f"| `{v['slug']}` | {v['macro_avg_pct']:.2f}% | {v['note']} |")
    lines.append(f"\nSpread across the three committed base runs: **{bv['summary']['range_pts']:.2f} macro points** ({', '.join(f'{x:.2f}' for x in bv['summary']['values'])}). The runs differ in harness/cache conditions, so this is not a clean multi-seed variance estimate — but it shows baseline sensitivity at the ~1–3 pt scale, larger than several per-row deltas reported in the README.\n")
    lines.append("## 4. Caveats\n")
    lines.append("- Single greedy run per model (`temperature = 0.0`); no independent seeds were run, so seed variance is not measured.")
    lines.append("- Per-item logs exist for Bamboogle, FRAMES, BFCL, and IFEval; GSM8K has only aggregate JSON scores (CI from n=200 and score, no paired test).")
    lines.append("- `v2` 2B/0.8B and default-thinking base 2B/0.8B have no committed IFEval response logs, so their IFEval rows keep old-verifier scores and have no paired IFEval test.")
    lines.append("- Raw JSON: `bench/industry/benchmark_statistics.json`; generator: `forge/scripts/report_benchmark_statistics.py`.")
    (ind_dir / "STATISTICS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {ind_dir / 'STATISTICS.md'} and benchmark_statistics.json")


if __name__ == "__main__":
    main()
