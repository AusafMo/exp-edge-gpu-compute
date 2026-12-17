#!/usr/bin/env python3
"""
validate_ifeval_official.py — Compare the in-repo IFEval grader against Google's
official `instruction_following_eval` implementation on committed responses.

The official code is intentionally NOT vendored. Fetch it separately, e.g.:

  mkdir -p third_party/instruction_following_eval
  for f in evaluation_lib.py instructions.py instructions_registry.py instructions_util.py; do
    curl -fsSL "https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/$f" \
      -o "third_party/instruction_following_eval/$f"
  done
  # then install its deps: absl-py langdetect nltk immutabledict
  # and make sure NLTK punkt data is available (nltk.download("punkt")).

Then run (from repository root):

  PYTHONPATH=forge/src python3 forge/scripts/validate_ifeval_official.py \
    --official-ifeval-root third_party \
    --input-data /path/to/ifeval_input_data.jsonl   # optional; uses datasets otherwise
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "forge" / "src"))

from inkling_forge.ifeval_verifier import grade_ifeval_item  # noqa: E402


def load_input_rows(input_data: Path | None) -> list[dict[str, Any]]:
    if input_data is not None:
        return [json.loads(line) for line in input_data.read_text(encoding="utf-8").splitlines() if line.strip()]
    from datasets import load_dataset  # type: ignore

    return [dict(r) for r in load_dataset("google/IFEval", split="train")]


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def evaluate_model(
    slug: str,
    response_path: Path,
    input_rows: list[dict[str, Any]],
    evaluation_lib: Any,
) -> dict[str, Any]:
    responses = [
        json.loads(line)
        for line in response_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prompt_to_response = {r["prompt"]: r["response"] for r in responses}
    prompt_to_row = {str(r["prompt"]): r for r in input_rows}

    missing = [r["prompt"] for r in responses if r["prompt"] not in prompt_to_row]
    if missing:
        raise SystemExit(f"{slug}: {len(missing)} response prompt(s) not present in input data, e.g. {missing[0][:80]!r}")

    # Official evaluator inputs, in committed response order.
    official_inputs = []
    raw_by_key: dict[int, str] = {}
    for r in responses:
        row = prompt_to_row[r["prompt"]]
        official_inputs.append(
            evaluation_lib.InputExample(
                key=int(row["key"]),
                instruction_id_list=list(row["instruction_id_list"]),
                prompt=str(row["prompt"]),
                kwargs=[dict(kw) if isinstance(kw, dict) else kw for kw in row["kwargs"]],
            )
        )
        raw_by_key[int(row["key"])] = r["response"]

    # Official strict/loose on raw responses (as Google's evaluation_main does).
    p2r_raw = {inp.prompt: raw_by_key[inp.key] for inp in official_inputs}
    off_strict_raw = [evaluation_lib.test_instruction_following_strict(inp, p2r_raw) for inp in official_inputs]
    off_loose_raw = [evaluation_lib.test_instruction_following_loose(inp, p2r_raw) for inp in official_inputs]

    # Official strict/loose on post-</think> responses (matching our _strip_thinking behavior).
    p2r_strip = {inp.prompt: strip_thinking(raw_by_key[inp.key]) for inp in official_inputs}
    off_strict_strip = [evaluation_lib.test_instruction_following_strict(inp, p2r_strip) for inp in official_inputs]
    off_loose_strip = [evaluation_lib.test_instruction_following_loose(inp, p2r_strip) for inp in official_inputs]

    # In-repo grader (on the committed raw response; it strips thinking internally).
    loc_items = []
    for inp in official_inputs:
        loc_items.append(
            grade_ifeval_item(
                inp.instruction_id_list,
                [dict(kw) if isinstance(kw, dict) else kw for kw in inp.kwargs],
                raw_by_key[inp.key],
            )
        )

    def summarize_official(outs_strict: list[Any], outs_loose: list[Any]) -> dict[str, Any]:
        ps = sum(1 for o in outs_strict if o.follow_all_instructions)
        pl = sum(1 for o in outs_loose if o.follow_all_instructions)
        inst_s_tot = inst_s_ok = inst_l_tot = inst_l_ok = 0
        for os_, ol_ in zip(outs_strict, outs_loose):
            inst_s_tot += len(os_.follow_instruction_list)
            inst_s_ok += sum(bool(x) for x in os_.follow_instruction_list)
            inst_l_tot += len(ol_.follow_instruction_list)
            inst_l_ok += sum(bool(x) for x in ol_.follow_instruction_list)
        return {
            "prompt_strict_acc_pct": pct(ps, len(outs_strict)),
            "prompt_loose_acc_pct": pct(pl, len(outs_loose)),
            "inst_strict_acc_pct": pct(inst_s_ok, inst_s_tot),
            "inst_loose_acc_pct": pct(inst_l_ok, inst_l_tot),
        }

    local_inst_s = [b for item in loc_items for b in item["inst_strict"]]
    local_inst_l = [b for item in loc_items for b in item["inst_loose"]]
    local_summary = {
        "prompt_strict_acc_pct": pct(sum(1 for item in loc_items if item["prompt_strict"]), len(loc_items)),
        "prompt_loose_acc_pct": pct(sum(1 for item in loc_items if item["prompt_loose"]), len(loc_items)),
        "inst_strict_acc_pct": pct(sum(bool(x) for x in local_inst_s), len(local_inst_s)),
        "inst_loose_acc_pct": pct(sum(bool(x) for x in local_inst_l), len(local_inst_l)),
    }

    official_raw_summary = summarize_official(off_strict_raw, off_loose_raw)
    official_strip_summary = summarize_official(off_strict_strip, off_loose_strip)

    # Agreement: local vs official on post-think responses (the like-for-like comparison).
    prompt_strict_mismatch = []
    prompt_loose_mismatch = []
    inst_strict_mismatch_by_id: collections.Counter[str] = collections.Counter()
    inst_loose_mismatch_by_id: collections.Counter[str] = collections.Counter()
    for idx, (loc, os_, ol_) in enumerate(zip(loc_items, off_strict_strip, off_loose_strip)):
        inp = official_inputs[idx]
        if bool(loc["prompt_strict"]) != bool(os_.follow_all_instructions):
            prompt_strict_mismatch.append(
                {
                    "key": inp.key,
                    "instruction_id_list": inp.instruction_id_list,
                    "local": bool(loc["prompt_strict"]),
                    "official": bool(os_.follow_all_instructions),
                }
            )
        if bool(loc["prompt_loose"]) != bool(ol_.follow_all_instructions):
            prompt_loose_mismatch.append(
                {
                    "key": inp.key,
                    "instruction_id_list": inp.instruction_id_list,
                    "local": bool(loc["prompt_loose"]),
                    "official": bool(ol_.follow_all_instructions),
                }
            )
        for iid, a, b in zip(inp.instruction_id_list, loc["inst_strict"], os_.follow_instruction_list):
            if bool(a) != bool(b):
                inst_strict_mismatch_by_id[iid] += 1
        for iid, a, b in zip(inp.instruction_id_list, loc["inst_loose"], ol_.follow_instruction_list):
            if bool(a) != bool(b):
                inst_loose_mismatch_by_id[iid] += 1
    inst_strict_mismatch = sum(inst_strict_mismatch_by_id.values())
    inst_loose_mismatch = sum(inst_loose_mismatch_by_id.values())

    # Compare with the committed summary JSON, when present.
    json_path = REPO_ROOT / "bench" / "industry" / f"industry_{slug}.json"
    committed = None
    if json_path.exists():
        committed = json.loads(json_path.read_text(encoding="utf-8")).get("splits", {}).get("ifeval")

    return {
        "model_slug": slug,
        "n": len(responses),
        "local": local_summary,
        "official_raw": official_raw_summary,
        "official_post_think": official_strip_summary,
        "agreement_local_vs_official_post_think": {
            "prompt_strict_mismatches": len(prompt_strict_mismatch),
            "prompt_loose_mismatches": len(prompt_loose_mismatch),
            "inst_strict_mismatches": inst_strict_mismatch,
            "inst_loose_mismatches": inst_loose_mismatch,
            "inst_strict_mismatches_by_instruction": dict(inst_strict_mismatch_by_id),
            "inst_loose_mismatches_by_instruction": dict(inst_loose_mismatch_by_id),
            "prompt_strict_examples": prompt_strict_mismatch[:10],
            "prompt_loose_examples": prompt_loose_mismatch[:10],
        },
        "committed_json_ifeval": committed,
        "committed_matches_local": bool(
            committed
            and abs(committed.get("prompt_level_strict_acc_pct", -1) - local_summary["prompt_strict_acc_pct"]) < 0.02
            and abs(committed.get("inst_level_loose_acc_pct", -1) - local_summary["inst_loose_acc_pct"]) < 0.02
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--official-ifeval-root",
        type=Path,
        default=REPO_ROOT / "third_party",
        help="Directory that contains the `instruction_following_eval/` package directory",
    )
    ap.add_argument(
        "--input-data",
        type=Path,
        default=None,
        help="Path to google/IFEval `ifeval_input_data.jsonl`; omitted -> datasets.load_dataset('google/IFEval')",
    )
    ap.add_argument(
        "--submissions-dir",
        type=Path,
        default=REPO_ROOT / "bench" / "industry" / "submissions",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(args.official_ifeval_root))
    from instruction_following_eval import evaluation_lib  # noqa: E402

    # Make langdetect deterministic in both graders so mismatches reflect logic,
    # not langdetect's randomized profile seeding.
    try:
        import langdetect  # noqa: F401
        from langdetect import DetectorFactory

        DetectorFactory.seed = 0
    except Exception:
        pass

    input_rows = load_input_rows(args.input_data)
    results = []
    for resp_path in sorted(args.submissions_dir.glob("*/ifeval_input_response_data.jsonl")):
        slug = resp_path.parent.name
        # Official IFEval's LetterFrequencyChecker samples a random letter for
        # non-alpha single-char letters ('!', '#') in the unmodified upstream code.
        # Seed Python's RNG so the comparison is reproducible; local fixes that bug.
        random.seed(0)
        results.append(evaluate_model(slug, resp_path, input_rows, evaluation_lib))

    report = {"official_source": "google-research/google-research instruction_following_eval", "models": results}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json:
        args.out_json.write_text(text + "\n", encoding="utf-8")
    for r in results:
        print(
            f"{r['model_slug']:28s} n={r['n']} "
            f"local={r['local']['prompt_strict_acc_pct']:.2f}/{r['local']['prompt_loose_acc_pct']:.2f} "
            f"official={r['official_post_think']['prompt_strict_acc_pct']:.2f}/{r['official_post_think']['prompt_loose_acc_pct']:.2f} "
            f"mismatch={r['agreement_local_vs_official_post_think']['prompt_strict_mismatches']}/"
            f"{r['agreement_local_vs_official_post_think']['prompt_loose_mismatches']} "
            f"committed_matches_local={r['committed_matches_local']}"
        )
    if not args.out_json:
        print(text)


if __name__ == "__main__":
    main()
