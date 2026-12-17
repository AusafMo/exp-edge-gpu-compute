#!/usr/bin/env python3
"""
rescore_industry_graders.py — Re-score the committed IFEval and BFCL splits with
the vendored official graders and update the canonical `bench/industry/industry_*.json`
summaries in place.

- IFEval: uses `bench/industry/submissions/<slug>/ifeval_input_response_data.jsonl`
  (local or fetched from the HF dataset's `eval_wave4_v4/submissions/...`).
- BFCL: uses BFCL_v3_live_simple_result.json / BFCL_v3_irrelevance_result.json
  (supports both the old Python-call-list result format and the new official
  Qwen35FC raw-response format), graded through the vendored official AST checker.

Usage (from repo root):
  PYTHONPATH=forge/src python3 forge/scripts/rescore_industry_graders.py [--dry-run]
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "forge" / "src"))

from inkling_forge.bench_industry import grade_bfcl_simple_ast, parse_qwen35_tool_calls  # noqa: E402
from inkling_forge.ifeval_verifier import grade_ifeval_item  # noqa: E402

DATASET_REPO = "MoAusaf/Inkling-2-Edge-Orchestrator-MultiTurn-v2"
BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"

# Canonical top-level JSON slug -> submission directory source.
# Local dirs live under bench/industry/submissions/; HF dirs under
# eval_wave4_v4/submissions/ in the dataset repo.
HF_SUBMISSION_MAP = {
    "inkling_2b_v4": "inkling_2b_v4_wise05",
    "inkling_0_8b_v4": "inkling_0_8b_v4_wise05",
    "inkling_2b_v4_nothink": "inkling_2b_v4_wise05_nothink",
    "inkling_0_8b_v4_nothink": "inkling_0_8b_v4_wise05_nothink",
    # Final full-LoRA JSONs match the earlier full-LoRA runs' IFEval/BFCL scores;
    # the *_fixed HF submission dirs only contain bamboogle/frames logs.
    "inkling_2b_v4_fulllora": "inkling_2b_v4",
    "inkling_0_8b_v4_fulllora": "inkling_0_8b_v4",
    # Final base v4fixed IFEval/BFCL scores equal the scripted v4harness logs.
    "qwen35_2b_base_nothink_v4": "qwen35_2b_base_nothink_v4harness",
    "qwen35_0_8b_base_nothink_v4": "qwen35_0_8b_base_nothink_v4harness",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_call_string(s: str) -> dict[str, Any]:
    node = ast.parse(s, mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, (ast.Name, ast.Attribute)):
        raise ValueError(f"not a simple call string: {s[:80]!r}")
    args: dict[str, Any] = {}
    for kw in node.keywords:
        if kw.arg is None:
            continue
        try:
            args[kw.arg] = ast.literal_eval(kw.value)
        except Exception:
            args[kw.arg] = None
    return {"name": ast.unparse(node.func), "arguments": args}


def result_to_calls(result: Any, funcs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(result, list):
        return [parse_call_string(x) for x in result]
    return parse_qwen35_tool_calls(str(result), None, funcs)


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def get_submission_path(hf_files: dict[str, Path], slug: str, source_slug: str, filename: str) -> Path | None:
    local = REPO_ROOT / "bench" / "industry" / "submissions" / source_slug / filename
    if local.exists():
        return local
    return hf_files.get(f"{source_slug}/{filename}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-summary", type=Path, default=REPO_ROOT / "bench" / "industry" / "grader_rescore_summary.json")
    args = ap.parse_args()

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    ifeval_rows = [dict(r) for r in load_dataset("google/IFEval", split="train")]
    prompt_to_ifeval = {str(r["prompt"]): r for r in ifeval_rows}

    bfcl_live_path = Path(hf_hub_download(BFCL_REPO, "BFCL_v3_live_simple.json", repo_type="dataset"))
    bfcl_irr_path = Path(hf_hub_download(BFCL_REPO, "BFCL_v3_irrelevance.json", repo_type="dataset"))
    bfcl_gt_path = Path(hf_hub_download(BFCL_REPO, "possible_answer/BFCL_v3_live_simple.json", repo_type="dataset"))
    bfcl_live = {r["id"]: r for r in load_jsonl(bfcl_live_path)}
    bfcl_irr = {r["id"]: r for r in load_jsonl(bfcl_irr_path)}
    bfcl_gt = {r["id"]: r["ground_truth"] for r in load_jsonl(bfcl_gt_path)}

    # Fetch HF submission files for the v4 canonical runs (cached locally by huggingface_hub).
    hf_files: dict[str, Path] = {}
    wanted_sources = sorted(set(HF_SUBMISSION_MAP.values()))
    wanted_names = [
        "ifeval_input_response_data.jsonl",
        "BFCL_v3_live_simple_result.json",
        "BFCL_v3_irrelevance_result.json",
    ]
    for source_slug in wanted_sources:
        for fname in wanted_names:
            try:
                path = Path(
                    hf_hub_download(
                        DATASET_REPO,
                        f"eval_wave4_v4/submissions/{source_slug}/{fname}",
                        repo_type="dataset",
                    )
                )
                hf_files[f"{source_slug}/{fname}"] = path
            except Exception:
                pass

    summary = {}
    for json_path in sorted((REPO_ROOT / "bench" / "industry").glob("industry_*.json")):
        doc = json.loads(json_path.read_text(encoding="utf-8"))
        slug = json_path.stem.replace("industry_", "")
        source_slug = HF_SUBMISSION_MAP.get(slug, slug)
        splits = doc.get("splits", {})
        changed = False
        entry: dict[str, Any] = {"source_slug": source_slug}

        # ---- IFEval ----
        if "ifeval" in splits:
            ifeval_resp_path = get_submission_path(hf_files, slug, source_slug, "ifeval_input_response_data.jsonl")
            if ifeval_resp_path is not None:
                responses = {
                    str(r["prompt"]): r["response"]
                    for r in load_jsonl(ifeval_resp_path)
                }
                missing = [r["prompt"] for r in ifeval_rows if str(r["prompt"]) not in responses]
                if missing:
                    raise SystemExit(f"{slug}: IFEval response file missing {len(missing)} prompts")
                ps = pl = 0
                inst_s_ok = inst_s_tot = inst_l_ok = inst_l_tot = 0
                for row in ifeval_rows:
                    g = grade_ifeval_item(
                        row["instruction_id_list"],
                        row["kwargs"],
                        responses[str(row["prompt"])],
                    )
                    ps += int(g["prompt_strict"])
                    pl += int(g["prompt_loose"])
                    inst_s_ok += sum(int(x) for x in g["inst_strict"])
                    inst_s_tot += len(g["inst_strict"])
                    inst_l_ok += sum(int(x) for x in g["inst_loose"])
                    inst_l_tot += len(g["inst_loose"])
                old = {
                    k: splits["ifeval"].get(k)
                    for k in (
                        "prompt_level_strict_acc_pct",
                        "prompt_level_loose_acc_pct",
                        "inst_level_strict_acc_pct",
                        "inst_level_loose_acc_pct",
                    )
                }
                new = {
                    "prompt_level_strict_acc_pct": pct(ps, len(ifeval_rows)),
                    "prompt_level_loose_acc_pct": pct(pl, len(ifeval_rows)),
                    "inst_level_strict_acc_pct": pct(inst_s_ok, inst_s_tot),
                    "inst_level_loose_acc_pct": pct(inst_l_ok, inst_l_tot),
                }
                splits["ifeval"].update(new)
                splits["ifeval"]["n"] = len(ifeval_rows)
                changed = True
                entry["ifeval"] = {"old": old, "new": new}
            else:
                entry["ifeval"] = {"old": {k: splits["ifeval"].get(k) for k in (
                    "prompt_level_strict_acc_pct", "inst_level_loose_acc_pct")}, "note": "no response file"}

        # ---- BFCL live_simple ----
        live_path = get_submission_path(hf_files, slug, source_slug, "BFCL_v3_live_simple_result.json")
        if "bfcl_live_simple" in splits and live_path is not None:
            rows = load_jsonl(live_path)
            ok = 0
            for r in rows:
                rid = r["id"]
                funcs = bfcl_live[rid]["function"]
                calls = result_to_calls(r["result"], funcs)
                ok += int(grade_bfcl_simple_ast(calls, bfcl_gt[rid], funcs))
            old = splits["bfcl_live_simple"].get("ast_acc_pct")
            new = pct(ok, len(rows))
            splits["bfcl_live_simple"]["ast_acc_pct"] = new
            splits["bfcl_live_simple"]["n"] = len(rows)
            changed = True
            entry["bfcl_live_simple"] = {"old": old, "new": new}

        # ---- BFCL irrelevance ----
        irr_path = get_submission_path(hf_files, slug, source_slug, "BFCL_v3_irrelevance_result.json")
        if "bfcl_irrelevance" in splits and irr_path is not None:
            rows = load_jsonl(irr_path)
            ok = 0
            for r in rows:
                rid = r["id"]
                funcs = bfcl_irr[rid]["function"]
                calls = result_to_calls(r["result"], funcs)
                ok += int(len(calls) == 0)
            old = splits["bfcl_irrelevance"].get("acc_pct")
            new = pct(ok, len(rows))
            splits["bfcl_irrelevance"]["acc_pct"] = new
            splits["bfcl_irrelevance"]["n"] = len(rows)
            changed = True
            entry["bfcl_irrelevance"] = {"old": old, "new": new}

        if "bfcl_irrelevance" in splits and "bfcl_live_simple" in splits:
            splits["bfcl_overall_avg_pct"] = round(
                0.5 * (splits["bfcl_irrelevance"]["acc_pct"] + splits["bfcl_live_simple"]["ast_acc_pct"]), 2
            )

        # ---- macro mean ----
        keys = [
            ("bamboogle", "sub_em_pct"),
            ("frames", "acc_pct"),
            ("bfcl_irrelevance", "acc_pct"),
            ("bfcl_live_simple", "ast_acc_pct"),
            ("ifeval", "prompt_level_strict_acc_pct"),
            ("gsm8k", "acc_pct"),
        ]
        vals = []
        for sp, field in keys:
            if sp in splits and isinstance(splits[sp].get(field), (int, float)):
                vals.append(float(splits[sp][field]))
        if len(vals) == 6:
            old_macro = doc.get("industry_macro_avg_pct")
            doc["industry_macro_avg_pct"] = round(sum(vals) / 6, 2)
            entry["macro"] = {"old": old_macro, "new": doc["industry_macro_avg_pct"]}

        summary[slug] = entry
        if changed and not args.dry_run:
            json_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.dry_run:
        args.out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for slug, e in summary.items():
        print(
            f"{slug:32s} ifeval={e.get('ifeval', {}).get('old', {}).get('prompt_level_strict_acc_pct')}->{e.get('ifeval', {}).get('new', {}).get('prompt_level_strict_acc_pct')} "
            f"live={e.get('bfcl_live_simple', {}).get('old')}->{e.get('bfcl_live_simple', {}).get('new')} "
            f"irr={e.get('bfcl_irrelevance', {}).get('old')}->{e.get('bfcl_irrelevance', {}).get('new')} "
            f"macro={e.get('macro', {}).get('old')}->{e.get('macro', {}).get('new')}"
        )


if __name__ == "__main__":
    main()
