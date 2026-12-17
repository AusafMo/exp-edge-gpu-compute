#!/usr/bin/env python3
"""
validate_bfcl_official.py — Compare the in-repo BFCL grader/export path against
the official `bfcl-eval` implementation on the committed BFCL result files.

Requires a checkout of the official BFCL repo (using the Qwen35FC handler config)
with lightweight deps:

  pip install tree-sitter==0.21.3 tree-sitter-java==0.21.0 tree-sitter-javascript==0.21.4 \
    tabulate overrides tenacity openai requests tqdm python-dotenv pydantic pandas numpy filelock

Run (from repo root):

  PYTHONPATH=forge/src python3 forge/scripts/validate_bfcl_official.py \
    --bfcl-official-root /path/to/gorilla/berkeley-function-call-leaderboard \
    --out-json bench/industry/grader_validation_bfcl.json

By default the v3 data files are fetched from the HF
`gorilla-llm/Berkeley-Function-Calling-Leaderboard` dataset into
`third_party/bfcl_v3_data/` (or pass `--data-dir`).

The in-repo BFCL result files are exported in the official Qwen35FC raw-response
format (`<tool_call>` JSON blocks or raw text). `bench_industry.py` now grades
Live Simple with the vendored official `ast_checker`; this script independently
runs the official handler + `ast_checker` on the same raw result strings.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "forge" / "src"))

from inkling_forge.bench_industry import (  # noqa: E402
    format_bfcl_submission_result,
    grade_bfcl_simple_ast,
    parse_qwen35_tool_calls,
)

HF_BASE = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"


def ensure_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for rel in ("BFCL_v3_live_simple.json", "BFCL_v3_irrelevance.json", "possible_answer/BFCL_v3_live_simple.json"):
        dst = data_dir / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            url = f"{HF_BASE}/{rel}"
            print(f"Downloading {url} -> {dst}", flush=True)
            urllib.request.urlretrieve(url, dst)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bfcl-official-root", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "third_party" / "bfcl_v3_data")
    ap.add_argument("--submissions-dir", type=Path, default=REPO_ROOT / "bench" / "industry" / "submissions")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    ensure_data(args.data_dir)
    sys.path.insert(0, str(args.bfcl_official_root))

    # Stub the heavy MODEL_CONFIG_MAPPING import graph; ast_checker only uses
    # `underscore_to_dot`, which is False for the registered Inkling configs.
    if "bfcl_eval.constants.model_config" not in sys.modules:
        stub = types.ModuleType("bfcl_eval.constants.model_config")

        class _DummyConfig:
            underscore_to_dot = False

        class _DummyConfigMap(dict):
            def __getitem__(self, key):
                return _DummyConfig()

        stub.MODEL_CONFIG_MAPPING = _DummyConfigMap()
        sys.modules["bfcl_eval.constants.model_config"] = stub

    from bfcl_eval.constants.enums import Language, ReturnFormat
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    from bfcl_eval.model_handler.local_inference.qwen3_5_fc import Qwen35FCHandler
    from bfcl_eval.utils import is_empty_output, is_function_calling_format_output

    handler = Qwen35FCHandler(model_name="validation", temperature=0, registry_name="validation", is_fc_model=True)

    p_live = {r["id"]: r for r in load_jsonl(args.data_dir / "BFCL_v3_live_simple.json")}
    gt_live = {r["id"]: r["ground_truth"] for r in load_jsonl(args.data_dir / "possible_answer" / "BFCL_v3_live_simple.json")}
    p_irr = {r["id"]: r for r in load_jsonl(args.data_dir / "BFCL_v3_irrelevance.json")}

    results = []
    for subdir in sorted(p for p in args.submissions_dir.iterdir() if p.is_dir()):
        live_path = subdir / "BFCL_v3_live_simple_result.json"
        irr_path = subdir / "BFCL_v3_irrelevance_result.json"
        if not live_path.exists() or not irr_path.exists():
            continue
        slug = subdir.name
        entry: dict[str, Any] = {"model_slug": slug}

        # ---- live_simple AST ----
        live_rows = load_jsonl(live_path)
        loc_ok = off_ok = 0
        mismatches = []
        for row in live_rows:
            rid = row["id"]
            funcs = p_live[rid]["function"]
            raw = row["result"]
            calls = parse_qwen35_tool_calls(raw, None, funcs)
            local_valid = bool(grade_bfcl_simple_ast(calls, gt_live[rid], funcs))

            try:
                decoded = handler.decode_ast(raw, ReturnFormat.PYTHON, False)
                if not is_function_calling_format_output(decoded):
                    official_valid = False
                else:
                    official_valid = bool(
                        ast_checker(
                            funcs,
                            decoded,
                            gt_live[rid],
                            Language.PYTHON,
                            "live_simple",
                            "validation",
                        )["valid"]
                    )
            except Exception:
                official_valid = False

            loc_ok += int(local_valid)
            off_ok += int(official_valid)
            if local_valid != official_valid:
                mismatches.append({"id": rid, "local": local_valid, "official": official_valid})

        n_live = len(live_rows)
        committed = json.loads((REPO_ROOT / "bench" / "industry" / f"industry_{slug}.json").read_text(encoding="utf-8"))["splits"]["bfcl_live_simple"]
        entry["live_simple"] = {
            "n": n_live,
            "local_acc_pct": pct(loc_ok, n_live),
            "official_acc_pct": pct(off_ok, n_live),
            "committed_json_acc_pct": committed.get("ast_acc_pct"),
            "n_mismatches": len(mismatches),
            "mismatch_examples": mismatches[:10],
        }

        # ---- irrelevance (abstention) ----
        irr_rows = load_jsonl(irr_path)
        loc_ok = off_ok = 0
        mismatches = []
        for row in irr_rows:
            rid = row["id"]
            funcs = p_irr[rid]["function"]
            raw = row["result"]
            calls = parse_qwen35_tool_calls(raw, None, funcs)
            local_abstained = len(calls) == 0

            try:
                decoded = handler.decode_ast(raw, ReturnFormat.PYTHON, False)
                contain_call = not is_empty_output(decoded)
            except Exception:
                contain_call = False
            official_abstained = not contain_call

            loc_ok += int(local_abstained)
            off_ok += int(official_abstained)
            if local_abstained != official_abstained:
                mismatches.append({"id": rid, "local_abstained": local_abstained, "official_abstained": official_abstained})

        n_irr = len(irr_rows)
        committed = json.loads((REPO_ROOT / "bench" / "industry" / f"industry_{slug}.json").read_text(encoding="utf-8"))["splits"]["bfcl_irrelevance"]
        entry["irrelevance"] = {
            "n": n_irr,
            "local_acc_pct": pct(loc_ok, n_irr),
            "official_acc_pct": pct(off_ok, n_irr),
            "committed_json_acc_pct": committed.get("acc_pct"),
            "n_mismatches": len(mismatches),
            "mismatch_examples": mismatches[:10],
        }
        results.append(entry)

    report = {
        "official_source": str(args.bfcl_official_root),
        "note": "Committed result files are now in official Qwen35FC raw-response format; local path uses parse_qwen35_tool_calls + vendored official ast_checker; official path uses Qwen35FCHandler.decode_ast + official ast_checker.",
        "models": results,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json:
        args.out_json.write_text(text + "\n", encoding="utf-8")
    for e in results:
        ls = e["live_simple"]
        ir = e["irrelevance"]
        print(
            f"{e['model_slug']:26s} live local={ls['local_acc_pct']:.2f} official={ls['official_acc_pct']:.2f} "
            f"committed={ls['committed_json_acc_pct']} mis={ls['n_mismatches']} | "
            f"irr local={ir['local_acc_pct']:.2f} official={ir['official_acc_pct']:.2f} "
            f"committed={ir['committed_json_acc_pct']} mis={ir['n_mismatches']}"
        )
    if not args.out_json:
        print(text)


if __name__ == "__main__":
    main()
