"""
wave3_fc.py — Wave-3 Contrastive Function-Calling (`APIGen` / `xLAM`) + Hammer-2.1 Function-Masking
              Irrelevance Curation, `Inkling-2-Mini + DSpark` Teacher Sampling, and Exact AST Verifier.

Closes the zero-shot JSON/XML `<tool_call>` recall gap on `BFCL v3/v4 Live Simple` while preserving
`80%+` `BFCL Irrelevance` abstention, `Search-R1` `<search>` multi-hop synthesis, `IFEval`, and `GSM8K`:
  1. Strict 13-gram decontamination against all 7 official test suites (`2,588` held-out test prompts).
  2. Contrastive `<tools>...</tools>` pairing:
     - `fc_call`    (`240` scenarios): Relevant tool(s) + 0-2 distractor tools; teacher must emit `<think>`
                                       followed by `<tool_call>` matching exact `APIGen` AST `answers`.
     - `fc_abstain` (`100` scenarios): Matching tool(s) masked out and replaced by 1-3 plausible non-matching
                                       tools (Hammer-2.1 Irrelevance Augmentation); teacher must emit `<think>`
                                       and abstain cleanly (`0` `<tool_call>` tags).
"""

from __future__ import annotations

import concurrent.futures
import json
import random
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from .bench_industry import QWEN35_TOOLS_PREAMBLE, parse_qwen35_tool_calls
from .decontaminate import Decontaminator
from .multiturn import HELDOUT_EVAL_STRINGS


PROXY_FREE = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _map_apigen_type(raw_t: str) -> str | None:
    t = (raw_t or "").strip().lower()
    # Strip `, optional` suffixes common in xLAM/APIGen python docstrings
    t = t.split(",")[0].strip()
    if t in ("str", "string", "char"):
        return "string"
    if t in ("int", "integer", "long"):
        return "integer"
    if t in ("float", "double", "number", "decimal"):
        return "number"
    if t in ("bool", "boolean"):
        return "boolean"
    if t.startswith(("list", "array", "tuple", "set")):
        return "array"
    if t.startswith(("dict", "object", "map", "json")):
        return "object"
    if t in ("any", ""):
        return None
    return "string"


def apigen_tool_to_oai(fn_obj: dict[str, Any]) -> dict[str, Any]:
    """Converts an `APIGen` / `xLAM` tool dict into canonical OpenAI `{"type": "function", "function": ...}`."""
    name = str(fn_obj.get("name") or "").strip()
    desc = str(fn_obj.get("description") or "").strip()
    raw_params = fn_obj.get("parameters") or {}

    # Already OpenAI JSON-Schema shaped
    if isinstance(raw_params, dict) and raw_params.get("type") in ("object", "dict") and "properties" in raw_params:
        props = {}
        for pk, pv in (raw_params.get("properties") or {}).items():
            if not isinstance(pv, dict):
                continue
            mapped_t = _map_apigen_type(str(pv.get("type") or ""))
            p_entry: dict[str, Any] = {"description": str(pv.get("description") or "")}
            if mapped_t:
                p_entry["type"] = mapped_t
                if mapped_t == "array":
                    p_entry["items"] = pv.get("items") if isinstance(pv.get("items"), dict) else {}
            props[pk] = p_entry
        req = [r for r in (raw_params.get("required") or []) if r in props]
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": props, "required": req},
            },
        }

    # Flat APIGen `{param_name: {"type": "str, optional", "description": ..., "default": ...}}`
    props = {}
    req = []
    if isinstance(raw_params, dict):
        for pk, pv in raw_params.items():
            if not isinstance(pv, dict):
                continue
            raw_t_str = str(pv.get("type") or "")
            is_opt = ("optional" in raw_t_str.lower()) or ("default" in pv and pv["default"] not in (None, ""))
            mapped_t = _map_apigen_type(raw_t_str)
            p_entry = {"description": str(pv.get("description") or "")}
            if mapped_t:
                p_entry["type"] = mapped_t
                if mapped_t == "array":
                    p_entry["items"] = {}
            if "default" in pv and pv["default"] is not None:
                p_entry["default"] = pv["default"]
            props[pk] = p_entry
            if not is_opt:
                req.append(pk)

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }


def _arg_val_equal(pred_v: Any, gold_v: Any) -> bool:
    if isinstance(gold_v, bool) or isinstance(pred_v, bool):
        return bool(pred_v) is bool(gold_v) and isinstance(pred_v, bool) == isinstance(gold_v, bool)
    if isinstance(gold_v, (int, float)):
        try:
            return abs(float(pred_v) - float(gold_v)) <= 1e-4
        except Exception:
            return False
    if isinstance(gold_v, str) and isinstance(pred_v, str):
        return " ".join(pred_v.strip().lower().split()) == " ".join(gold_v.strip().lower().split())
    if isinstance(gold_v, list) and isinstance(pred_v, (list, tuple)):
        return len(gold_v) == len(pred_v) and all(_arg_val_equal(a, b) for a, b in zip(pred_v, gold_v))
    if isinstance(gold_v, dict) and isinstance(pred_v, dict):
        return set(gold_v.keys()) == set(pred_v.keys()) and all(_arg_val_equal(pred_v[k], gold_v[k]) for k in gold_v)
    return str(pred_v).strip() == str(gold_v).strip()


def verify_apigen_ast(
    parsed_calls: list[dict[str, Any]],
    gold_answers: list[dict[str, Any]],
    oai_tools: list[dict[str, Any]],
) -> bool:
    """Verifies exact function-call count, function names, and argument values against `APIGen` ground truth."""
    if len(parsed_calls) != len(gold_answers) or not gold_answers:
        return False
    schema_by_name = {t["function"]["name"]: t["function"] for t in oai_tools}

    # Allow permutation-invariant matching when multiple parallel calls are emitted
    remaining = list(parsed_calls)
    for g in gold_answers:
        g_name = g.get("name")
        g_args = g.get("arguments") or {}
        fn_spec = schema_by_name.get(g_name, {})
        props = (fn_spec.get("parameters") or {}).get("properties") or {}

        matched_idx = None
        for idx, pc in enumerate(remaining):
            if pc.get("name") != g_name:
                continue
            p_args = pc.get("arguments") or {}
            # Reject hallucinated keys outside schema
            if any(k not in props and k not in g_args for k in p_args):
                continue
            ok_all = True
            for gk, gv in g_args.items():
                if gk not in p_args:
                    # Allow omitted optional param iff gold value equals schema default
                    p_def = (props.get(gk) or {}).get("default", "__NO_DEFAULT__")
                    if p_def == "__NO_DEFAULT__" or not _arg_val_equal(p_def, gv):
                        ok_all = False
                        break
                elif not _arg_val_equal(p_args[gk], gv):
                    ok_all = False
                    break
            if ok_all:
                matched_idx = idx
                break
        if matched_idx is None:
            return False
        remaining.pop(matched_idx)
    return len(remaining) == 0


def build_full_industry_decontaminator(repo_root: Path) -> Decontaminator:
    """Loads all 7 official held-out evaluation benchmarks (`2,588+` prompts) into a strict 13-gram Decontaminator."""
    dec = Decontaminator(ngram_size=13)
    dec.load_repo_eval_sets(repo_root)
    dec.add_test_texts(HELDOUT_EVAL_STRINGS)

    dec.add_test_texts(r["Question"] for r in load_dataset("chiayewken/bamboogle", split="test"))
    dec.add_test_texts(r["Prompt"] for r in load_dataset("google/frames-benchmark", split="test"))
    dec.add_test_texts(r["prompt"] for r in load_dataset("google/IFEval", split="train"))
    dec.add_test_texts(r["question"] for r in list(load_dataset("openai/gsm8k", "main", split="test"))[:200])

    for fn in ("BFCL_v3_irrelevance.json", "BFCL_v3_live_simple.json", "BFCL_v3_simple.json"):
        p = hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", fn, repo_type="dataset")
        qs = [json.loads(l)["question"][0][0]["content"] for l in open(p, encoding="utf-8") if l.strip()]
        dec.add_test_texts(qs)
    return dec


def curate_wave3_fc_scenarios(
    out_path: Path,
    repo_root: Path,
    n_call: int = 240,
    n_abstain: int = 100,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = random.Random(seed)
    dec = build_full_industry_decontaminator(repo_root)
    print(f"[Wave3-Curate] Loaded {dec.loaded_items} held-out benchmark items into 13-gram decontaminator.", flush=True)

    ds = load_dataset("argilla/apigen-function-calling", split="train", streaming=True)
    raw_pool: list[dict[str, Any]] = []
    tool_bank: list[dict[str, Any]] = []
    seen_fn_names: set[str] = set()

    for row in ds:
        q = str(row.get("query") or "").strip()
        if len(q) < 12 or len(q) > 520:
            continue
        is_bad, _ = dec.is_contaminated(q)
        if is_bad:
            continue
        try:
            raw_tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
            raw_ans = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
        except Exception:
            continue
        if not isinstance(raw_tools, list) or not raw_tools or not isinstance(raw_ans, list) or not raw_ans:
            continue
        if len(raw_tools) > 5 or len(raw_ans) > 3:
            continue

        oai_tools = [apigen_tool_to_oai(t) for t in raw_tools if isinstance(t, dict) and t.get("name")]
        if not oai_tools:
            continue
        tool_names = {t["function"]["name"] for t in oai_tools}
        if not all(isinstance(a, dict) and a.get("name") in tool_names for a in raw_ans):
            continue

        for t in oai_tools:
            fn_n = t["function"]["name"]
            if fn_n not in seen_fn_names:
                seen_fn_names.add(fn_n)
                tool_bank.append(t)

        raw_pool.append({
            "query": q,
            "oai_tools": oai_tools,
            "gold_answers": raw_ans,
            "gold_fn_names": sorted({a["name"] for a in raw_ans}),
        })
        if len(raw_pool) >= (n_call + n_abstain) * 4:
            break

    rng.shuffle(raw_pool)
    scenarios: list[dict[str, Any]] = []

    # 1. Positive `fc_call` scenarios (diversified across distinct function names!)
    fn_usage: dict[str, int] = {}
    for item in raw_pool:
        if len(scenarios) >= n_call:
            break
        primary_fn = item["gold_fn_names"][0]
        if fn_usage.get(primary_fn, 0) >= 2:
            continue
        fn_usage[primary_fn] = fn_usage.get(primary_fn, 0) + 1
        tools_list = list(item["oai_tools"])
        # Add 1 extra unrelated distractor tool 50% of the time so model learns fine-grained selection
        if len(tools_list) < 3 and rng.random() < 0.5 and len(tool_bank) > 20:
            cand_d = rng.choice(tool_bank)
            if cand_d["function"]["name"] not in {t["function"]["name"] for t in tools_list}:
                tools_list.append(cand_d)
                rng.shuffle(tools_list)

        scenarios.append({
            "id": f"w3_fc_call_{len(scenarios):04d}",
            "bucket": "fc_call",
            "prompt": item["query"],
            "tools": tools_list,
            "gold_answers": item["gold_answers"],
        })

    # 2. Hammer-2.1 Function-Masked `fc_abstain` scenarios (remove all matching tools, supply 1-3 unrelated tools)
    used_prompts = {s["prompt"] for s in scenarios}
    abstain_candidates = [it for it in raw_pool if it["prompt"] not in used_prompts] if False else [
        it for it in raw_pool if it["query"] not in used_prompts
    ]
    for item in abstain_candidates:
        if sum(1 for s in scenarios if s["bucket"] == "fc_abstain") >= n_abstain:
            break
        banned_prefixes = {n.split("_")[0].lower() for n in item["gold_fn_names"]}
        q_lower = item["query"].lower()
        unrelated = [
            t
            for t in tool_bank
            if t["function"]["name"] not in set(item["gold_fn_names"])
            and t["function"]["name"].split("_")[0].lower() not in banned_prefixes
            and t["function"]["name"].lower() not in q_lower
        ]
        if len(unrelated) < 3:
            continue
        k_tools = rng.choice([1, 2, 2, 3])
        masked_tools = rng.sample(unrelated, k_tools)
        scenarios.append({
            "id": f"w3_fc_abstain_{len(scenarios):04d}",
            "bucket": "fc_abstain",
            "prompt": item["query"],
            "tools": masked_tools,
            "gold_answers": [],
        })

    rng.shuffle(scenarios)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for sc in scenarios:
            f.write(json.dumps(sc, ensure_ascii=False) + "\n")

    n_c = sum(1 for s in scenarios if s["bucket"] == "fc_call")
    n_a = sum(1 for s in scenarios if s["bucket"] == "fc_abstain")
    summary = {"total": len(scenarios), "fc_call": n_c, "fc_abstain": n_a, "out_path": str(out_path)}
    print(f"[Wave3-Curate] Saved {summary}", flush=True)
    return summary


def _call_teacher_chat(
    teacher_url: str,
    teacher_model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.25,
) -> tuple[str, str]:
    payload = {
        "model": teacher_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"{teacher_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with PROXY_FREE.open(req, timeout=120.0) as resp:
        res = json.loads(resp.read().decode("utf-8", errors="replace"))
    msg = res["choices"][0]["message"]
    rsn = (msg.get("reasoning_content") or "").strip()
    cnt = (msg.get("content") or "").strip()
    if "</think>" in cnt and not rsn:
        r_p, c_p = cnt.split("</think>", 1)
        rsn = r_p.replace("<think>", "").strip()
        cnt = c_p.strip()
    return rsn, cnt


def rollout_single_fc_scenario(sc: dict[str, Any], teacher_url: str, teacher_model: str) -> dict[str, Any] | None:
    oai_tools = sc["tools"]
    funcs_inner = [t["function"] for t in oai_tools]
    tools_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in oai_tools)
    sys_prompt = QWEN35_TOOLS_PREAMBLE.format(tools_json_lines=tools_lines)

    rsn, cnt = _call_teacher_chat(
        teacher_url=teacher_url,
        teacher_model=teacher_model,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": sc["prompt"]},
        ],
        max_tokens=512,
        temperature=0.25,
    )

    parsed_calls = parse_qwen35_tool_calls(cnt, None, funcs_inner)
    # Keep `<think>` concise (adaptive effort discipline: <= 85 words so student never rambles)
    if len(rsn.split()) > 95:
        sents = re.split(r"(?<=[.!?])\s+", rsn)
        trimmed: list[str] = []
        w_cnt = 0
        for s in sents:
            sw = len(s.split())
            if w_cnt + sw > 80 and trimmed:
                break
            trimmed.append(s)
            w_cnt += sw
        rsn = " ".join(trimmed).strip()

    if sc["bucket"] == "fc_call":
        if not verify_apigen_ast(parsed_calls, sc["gold_answers"], oai_tools):
            return None
        qwen_tcs = [
            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in parsed_calls
        ]
        return {
            "id": sc["id"],
            "bucket": "fc_call",
            "prompt": sc["prompt"],
            "tools": oai_tools,
            "messages": [
                {"role": "user", "content": sc["prompt"]},
                {
                    "role": "assistant",
                    "reasoning_content": rsn or f"Call {parsed_calls[0]['name']} with the requested parameters.",
                    "content": "",
                    "tool_calls": qwen_tcs,
                },
            ],
            "verify_tag": "verified_apigen_ast_exact",
        }

    if sc["bucket"] == "fc_abstain":
        if len(parsed_calls) > 0:
            return None
        clean_ans = cnt.strip()
        if not clean_ans or len(clean_ans.split()) < 5:
            return None
        if any(bad in clean_ans.lower() for bad in ("<tool_call>", "<function=", "</tool_call>", "<parameter=")):
            return None
        return {
            "id": sc["id"],
            "bucket": "fc_abstain",
            "prompt": sc["prompt"],
            "tools": oai_tools,
            "messages": [
                {"role": "user", "content": sc["prompt"]},
                {
                    "role": "assistant",
                    "reasoning_content": rsn or "None of the available functions match the user's request; respond directly.",
                    "content": clean_ans,
                },
            ],
            "verify_tag": "verified_hammer_tool_abstention",
        }

    return None


def sample_and_verify_wave3_fc(
    scenarios_path: Path,
    out_path: Path,
    teacher_url: str = "http://127.0.0.1:8090",
    teacher_model: str = "inkling-2-mini",
    workers: int = 6,
    max_retries: int = 2,
) -> dict[str, Any]:
    scenarios = [json.loads(l) for l in scenarios_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stats: dict[str, Any] = {"tried": 0, "accepted": 0, "by_bucket": {}}
    t0 = time.time()

    def _work(sc: dict[str, Any]) -> dict[str, Any] | None:
        for _ in range(max_retries):
            try:
                r = rollout_single_fc_scenario(sc, teacher_url, teacher_model)
                if r is not None:
                    return r
            except Exception:
                time.sleep(0.2)
        return None

    with open(out_path, "w", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_work, sc): sc for sc in scenarios}
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                sc = futs[fut]
                b = sc["bucket"]
                res = fut.result()
                with lock:
                    stats["tried"] += 1
                    bst = stats["by_bucket"].setdefault(b, {"tried": 0, "accepted": 0})
                    bst["tried"] += 1
                    if res is not None:
                        stats["accepted"] += 1
                        bst["accepted"] += 1
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fout.flush()
                    if idx % 30 == 0 or idx == len(scenarios):
                        rate = round(100.0 * stats["accepted"] / max(1, stats["tried"]), 1)
                        print(
                            f"  [Wave3-FC-Verifier] {idx}/{len(scenarios)} | verified={stats['accepted']} ({rate}%) | elapsed={time.time()-t0:.1f}s",
                            flush=True,
                        )
    stats["accept_rate_pct"] = round(100.0 * stats["accepted"] / max(1, stats["tried"]), 1)
    stats["elapsed_s"] = round(time.time() - t0, 1)
    return stats
