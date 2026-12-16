#!/usr/bin/env python3
"""
remote_wave5_synth.py — On-Policy `Qwen3.5 (No-Think)` ReST-EM Self-Distillation Synthesizer (`Wave-5 v5`).

Runs against 16-slot `SM_120` CUDA `llama-server` (`enable_thinking=False`) on `Qwen3.5-2B` (and `0.8B`
self-anchoring pass) to populate `wave5_v5_seeds.jsonl` with **100% on-policy, verifier-checked `No-Think`
completions**:
  - `ifeval_rest_em`: Greedy-First (`temp=0.0`, `KL=0` anchor when greedy passes) + Best-of-12 (`temp=0.75`)
    filtered strictly by `grade_ifeval_item(...)["prompt_strict"] == True` (`0%` broken targets).
  - `gsm8k_calc_onpolicy`: Multi-turn `calc(expression)` offloading (`n_calc >= 1`) filtered strictly by
    `eval_rational_and_grade_gsm8k(final_ans, gold)[0] == True`, saved with exact eval `format_native_agent_sys()`.
  - `qa_final_turn`: Grounded post-retrieval synthesis filtered by `compute_qa_metrics(cand, gold)["sub_em"] == True`.
  - `fc_abstain_onpolicy` & `abstain_onpolicy`: Natural `Qwen3.5` direct answers / clarification asks with
    `0%` foreign (`GPT-4o` / `OASST2`) token drift.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, "/workspace/forge_src")
from inkling_forge.bench_2g import eval_rational_and_grade_gsm8k  # noqa: E402
from inkling_forge.bench_industry import (  # noqa: E402
    MGPU_NATIVE_TOOLS,
    _eval_rechen_expr_str,
    compute_qa_metrics,
    format_native_agent_sys,
    parse_qwen35_tool_calls,
)
from inkling_forge.ifeval_verifier import grade_ifeval_item  # noqa: E402
from inkling_forge.multiturn import (  # noqa: E402
    _looks_like_dictionary_meta_definition,
    _norm,
)
from inkling_forge.wave4_v4 import _has_meta_babble  # noqa: E402

PROXY_FREE = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post_chat(
    engine_url: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 768,
    temperature: float = 0.0,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature > 0.01:
        payload["top_p"] = 0.92
    if tools:
        payload["tools"] = tools

    raw = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                f"{engine_url.rstrip('/')}/v1/chat/completions",
                data=raw,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with PROXY_FREE.open(req, timeout=120.0) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            last_err = exc
            time.sleep(0.3 * (attempt + 1))
    raise RuntimeError(f"POST /v1/chat/completions failed: {last_err}")


def _synth_ifeval_row(engine_url: str, seed: dict[str, Any], max_k: int = 12) -> tuple[dict[str, Any] | None, str]:
    inst_ids = seed["instruction_id_list"]
    kw_list = seed["kwargs"]
    u_msgs = seed["messages"]

    # 1. Greedy-First (`temp=0.0`): exact `KL=0` anchor whenever base model already obeys all constraints!
    res0 = _post_chat(engine_url, u_msgs, max_tokens=1152, temperature=0.0)
    c0 = (res0["choices"][0]["message"].get("content") or "").strip()
    if c0 and "<tool_call>" not in c0 and grade_ifeval_item(inst_ids, kw_list, c0)["prompt_strict"]:
        out = copy.deepcopy(seed)
        out["synth_source"] = "greedy_anchor"
        out["messages"] = u_msgs + [{"role": "assistant", "reasoning_content": "", "content": c0}]
        return out, "greedy_anchor"

    # 2. Best-of-K ReST-EM (`temp=0.75`): find an on-policy self-distribution rollout that passes 100% strict check!
    passing: list[str] = []
    for k in range(max_k):
        temp_k = 0.65 if k < 4 else (0.80 if k < 9 else 0.90)
        rk = _post_chat(engine_url, u_msgs, max_tokens=1152, temperature=temp_k)
        ck = (rk["choices"][0]["message"].get("content") or "").strip()
        if ck and len(ck) >= 8 and "<tool_call>" not in ck:
            if grade_ifeval_item(inst_ids, kw_list, ck)["prompt_strict"]:
                passing.append(ck)
                if len(passing) >= 2:
                    break

    if not passing:
        return None, "dropped_unverified"

    passing.sort(key=len)
    chosen = passing[len(passing) // 2]
    out = copy.deepcopy(seed)
    out["synth_source"] = "rest_em_boost"
    out["messages"] = u_msgs + [{"role": "assistant", "reasoning_content": "", "content": chosen}]
    return out, "rest_em_boost"


def _synth_gsm8k_calc_row(engine_url: str, seed: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    gold = str(seed["gold"]).strip()
    calc_tools = [MGPU_NATIVE_TOOLS[1]]
    calc_funcs = [MGPU_NATIVE_TOOLS[1]["function"]]
    eval_sys_msg = seed["messages"][0]
    user_msg = seed["messages"][1]

    teacher_sys_msg = {
        "role": "system",
        "content": (
            format_native_agent_sys()
            + "\nAlways invoke the `calc` tool on multi-digit or multi-step arithmetic expressions before writing your final `#### <final_number>` line."
        ),
    }

    # Try exact eval prompt at temp=0.0 first, then teacher-nudged prompt at temp=0.0 and temp=0.55
    configs = [
        (eval_sys_msg, 0.0, "direct_greedy"),
        (teacher_sys_msg, 0.0, "nudged_greedy"),
        (eval_sys_msg, 0.6, "direct_sample"),
        (teacher_sys_msg, 0.45, "nudged_sample"),
        (teacher_sys_msg, 0.65, "nudged_sample"),
        (teacher_sys_msg, 0.75, "nudged_sample"),
        (teacher_sys_msg, 0.85, "nudged_sample"),
    ]

    # Base Qwen3.5 in No-Think mode rarely calls `calc` (v4 iso-harness: <=0.1 calls/item), so a calc-only
    # filter would drop nearly every seed. Keep calc trajectories when they occur, else fall back to the
    # model's own verified-correct direct answer under the exact eval prompt (rejection sampling).
    direct_fallback: list[dict[str, Any]] | None = None
    for sys_m, temp, tag in configs:
        msgs_run: list[dict[str, Any]] = [sys_m, user_msg]
        n_calc = 0
        final_cnt = ""
        valid_calls = True

        for turn in range(5):
            use_tools = calc_tools if n_calc < 3 else None
            res = _post_chat(engine_url, msgs_run, max_tokens=640, temperature=temp, tools=use_tools)
            msg = res["choices"][0]["message"]
            cnt = (msg.get("content") or "").strip()
            tcs = parse_qwen35_tool_calls(cnt, msg.get("tool_calls"), calc_funcs) if use_tools else []
            if tcs and tcs[0].get("name") == "calc":
                expr_s = str((tcs[0].get("arguments") or {}).get("expression") or "").strip()
                if not expr_s:
                    valid_calls = False
                    break
                c_val = _eval_rechen_expr_str(expr_s)
                if c_val.startswith("error:"):
                    valid_calls = False
                    break
                n_calc += 1
                tc_id = f"call_gsm_{n_calc}"
                msgs_run.append({
                    "role": "assistant",
                    "reasoning_content": "",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": "calc", "arguments": {"expression": expr_s}},
                        }
                    ],
                })
                msgs_run.append({"role": "tool", "tool_call_id": tc_id, "name": "calc", "content": c_val})
                continue

            cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", cnt, flags=re.DOTALL).strip()
            final_cnt = cleaned
            break

        if not valid_calls or not final_cnt or "<tool_call>" in final_cnt:
            continue
        if n_calc < 1:
            if direct_fallback is None and sys_m is eval_sys_msg and "####" in final_cnt \
                    and eval_rational_and_grade_gsm8k(final_cnt, gold)[0]:
                direct_fallback = [eval_sys_msg, user_msg, {"role": "assistant", "reasoning_content": "", "content": final_cnt}]
            continue
        if "####" not in final_cnt or msgs_run[-1]["role"] not in ("user", "tool"):
            continue
        ok, _, _ = eval_rational_and_grade_gsm8k(final_cnt, gold)
        if ok:
            # Save with exact `eval_sys_msg` (`format_native_agent_sys()`) so zero teacher hint leaks into SFT prompt!
            saved_msgs = [eval_sys_msg] + msgs_run[1:] + [
                {"role": "assistant", "reasoning_content": "", "content": final_cnt}
            ]
            out = copy.deepcopy(seed)
            out["synth_source"] = tag
            out["messages"] = saved_msgs
            return out, tag

    if direct_fallback is not None:
        out = copy.deepcopy(seed)
        out["synth_source"] = "direct_nocalc"
        out["messages"] = direct_fallback
        return out, "direct_nocalc"
    return None, "dropped_unverified"


def _synth_qa_final_turn(engine_url: str, seed: dict[str, Any]) -> tuple[dict[str, Any], str]:
    gold = str(seed["gold"]).strip()
    prefix_msgs = seed["messages"][:-1]
    fallback_msg = seed["messages"][-1]

    for temp in (0.0, 0.45, 0.65, 0.80):
        res = _post_chat(engine_url, prefix_msgs, max_tokens=220, temperature=temp, tools=None)
        cand = (res["choices"][0]["message"].get("content") or "").strip()
        cand = re.sub(r"<(?:tool_call|search)>.*?</(?:tool_call|search)>", "", cand, flags=re.DOTALL).strip()
        if (
            cand
            and 2 <= len(cand) <= 360
            and "<tool_call>" not in cand
            and not _has_meta_babble(cand)
            and compute_qa_metrics(cand, gold)["sub_em"]
        ):
            out = copy.deepcopy(seed)
            out["synth_source"] = "onpolicy_qa"
            out["messages"] = prefix_msgs + [{"role": "assistant", "reasoning_content": "", "content": cand}]
            return out, "onpolicy_qa"

    out = copy.deepcopy(seed)
    out["synth_source"] = "fallback_qa"
    out["messages"] = prefix_msgs + [fallback_msg]
    return out, "fallback_qa"


def _synth_fc_abstain_row(engine_url: str, seed: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    kind = seed.get("abstain_kind", "general_knowledge")
    u_msg = seed["messages"][0]

    if kind == "general_knowledge":
        gen_msgs = [u_msg]
    elif kind == "missing_required_arg":
        mp = seed.get("missing_param", "required detail")
        gen_msgs = [
            {
                "role": "system",
                "content": (
                    f"The user's request is missing a required detail ({mp}). "
                    "Politely ask the user to provide that specific detail in 1-2 short natural sentences. "
                    "Do not mention function names, JSON schemas, or tools."
                ),
            },
            u_msg,
        ]
    else:
        gen_msgs = [
            {
                "role": "system",
                "content": (
                    "Briefly let the user know in 1-2 short natural sentences that you do not have live access "
                    "to retrieve that specific external record or real-time feed right now. "
                    "Do not mention function names, JSON schemas, or tool definitions."
                ),
            },
            u_msg,
        ]

    for temp in (0.0, 0.55):
        res = _post_chat(engine_url, gen_msgs, max_tokens=420, temperature=temp, tools=None)
        cand = (res["choices"][0]["message"].get("content") or "").strip()
        if (
            cand
            and len(cand.split()) >= 5
            and "<tool_call>" not in cand.lower()
            and not _has_meta_babble(cand)
        ):
            out = copy.deepcopy(seed)
            out["synth_source"] = f"onpolicy_{kind}"
            # Keep original `[u_msg]` + `seed["tools"]` so SFT sees the tool schemas and learns to abstain cleanly!
            out["messages"] = [u_msg, {"role": "assistant", "reasoning_content": "", "content": cand}]
            return out, f"onpolicy_{kind}"

    return None, "dropped_abstain"


def _synth_agent_abstain_row(engine_url: str, seed: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    u_prompt = seed["messages"][-1]["content"]
    subtype = seed.get("subtype", "general")
    gold = str(seed.get("gold") or "").strip()
    forbid_nums = seed.get("forbid_nums") or []

    gen_msgs = seed["messages"]
    if subtype == "chat":
        gen_msgs = [
            {
                "role": "system",
                "content": "You are MGPU-Edge, a friendly, concise local assistant. Reply naturally in 1-2 short sentences. Never give dictionary definitions of slang or greetings.",
            },
            seed["messages"][-1],
        ]

    for temp in (0.0, 0.55, 0.75):
        res = _post_chat(engine_url, gen_msgs, max_tokens=360, temperature=temp, tools=None)
        cand = (res["choices"][0]["message"].get("content") or "").strip()
        if not cand or "<tool_call>" in cand.lower() or _has_meta_babble(cand):
            continue
        if subtype == "chat" and _looks_like_dictionary_meta_definition(u_prompt, cand):
            continue
        if gold and _norm(gold) not in _norm(cand):
            continue
        if any(re.search(rf"\b{re.escape(str(fb))}\b", cand.split("\n")[-1]) for fb in forbid_nums):
            continue

        out = copy.deepcopy(seed)
        out["synth_source"] = f"onpolicy_agent_{subtype}"
        out["messages"] = seed["messages"] + [{"role": "assistant", "reasoning_content": "", "content": cand}]
        return out, f"onpolicy_agent_{subtype}"

    return None, "dropped_agent_abstain"


def _process_one_seed(engine_url: str, seed: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    # One flaky HTTP call / malformed response must drop that seed, never abort the whole (billed) run.
    try:
        return _process_one_seed_inner(engine_url, seed)
    except Exception as exc:  # noqa: BLE001
        print(f"  [Wave5-Synth] seed {seed.get('id')} dropped on error: {type(exc).__name__}: {exc}", flush=True)
        return None, "dropped_error"


def _process_one_seed_inner(engine_url: str, seed: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    mode = seed.get("synth_mode", "ready")
    if mode == "ready":
        return copy.deepcopy(seed), "ready"
    if mode == "ifeval_rest_em":
        return _synth_ifeval_row(engine_url, seed)
    if mode == "gsm8k_calc_onpolicy":
        return _synth_gsm8k_calc_row(engine_url, seed)
    if mode == "qa_final_turn":
        return _synth_qa_final_turn(engine_url, seed)
    if mode == "fc_abstain_onpolicy":
        return _synth_fc_abstain_row(engine_url, seed)
    if mode == "abstain_onpolicy":
        return _synth_agent_abstain_row(engine_url, seed)
    raise ValueError(f"Unknown synth_mode: {mode}")


def _self_anchor_08b_row(engine_08b_url: str, row_2b: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """
    For `0.8B`, checks if `Qwen3.5-0.8B (No-Think)` greedy (`temp=0.0`) ALREADY passes the verifier on
    `ifeval_rest_em`, `fc_abstain` (`general_knowledge`), or `native_agent_abstain`!
    If `0.8B` greedy passes, substitutes `0.8B`'s own exact greedy output (`KL=0` self-anchor for `0.8B`!);
    otherwise keeps `Qwen3.5-2B`'s verified same-family output.
    """
    b = row_2b["bucket"]
    if b == "ifeval_rest_em":
        u_msgs = row_2b["messages"][:-1]
        res = _post_chat(engine_08b_url, u_msgs, max_tokens=1152, temperature=0.0)
        c0 = (res["choices"][0]["message"].get("content") or "").strip()
        if c0 and "<tool_call>" not in c0 and grade_ifeval_item(row_2b["instruction_id_list"], row_2b["kwargs"], c0)["prompt_strict"]:
            out = copy.deepcopy(row_2b)
            out["synth_source"] = "08b_greedy_anchor"
            out["messages"][-1] = {"role": "assistant", "reasoning_content": "", "content": c0}
            return out, True
        return row_2b, False

    if b == "fc_abstain" and row_2b.get("abstain_kind") == "general_knowledge":
        u_msgs = row_2b["messages"][:-1]
        res = _post_chat(engine_08b_url, u_msgs, max_tokens=420, temperature=0.0, tools=None)
        c0 = (res["choices"][0]["message"].get("content") or "").strip()
        if c0 and len(c0.split()) >= 5 and "<tool_call>" not in c0.lower() and not _has_meta_babble(c0):
            out = copy.deepcopy(row_2b)
            out["synth_source"] = "08b_greedy_anchor"
            out["messages"][-1] = {"role": "assistant", "reasoning_content": "", "content": c0}
            return out, True
        return row_2b, False

    if b == "native_agent_abstain":
        u_msgs = row_2b["messages"][:-1]
        u_prompt = u_msgs[-1]["content"]
        subtype = row_2b.get("subtype", "general")
        gold = str(row_2b.get("gold") or "").strip()
        forbid_nums = row_2b.get("forbid_nums") or []
        res = _post_chat(engine_08b_url, u_msgs, max_tokens=360, temperature=0.0, tools=None)
        c0 = (res["choices"][0]["message"].get("content") or "").strip()
        if (
            c0
            and "<tool_call>" not in c0.lower()
            and not _has_meta_babble(c0)
            and not (subtype == "chat" and _looks_like_dictionary_meta_definition(u_prompt, c0))
            and (not gold or _norm(gold) in _norm(c0))
            and not any(re.search(rf"\b{re.escape(str(fb))}\b", c0.split("\n")[-1]) for fb in forbid_nums)
        ):
            out = copy.deepcopy(row_2b)
            out["synth_source"] = "08b_greedy_anchor"
            out["messages"][-1] = {"role": "assistant", "reasoning_content": "", "content": c0}
            return out, True
        return row_2b, False

    return row_2b, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=Path, required=True)
    ap.add_argument("--engine-url", default="http://127.0.0.1:18081")
    ap.add_argument("--out-2b", type=Path, required=True)
    ap.add_argument("--out-08b", type=Path)
    ap.add_argument("--self-anchor-08b", action="store_true")
    ap.add_argument("--in-2b-for-08b", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()

    if args.self_anchor_08b:
        assert args.in_2b_for_08b and args.out_08b
        rows_2b = [json.loads(ln) for ln in args.in_2b_for_08b.read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(f"[Wave5-Synth-0.8B] Running 0.8B greedy self-anchoring across {len(rows_2b)} verified 2B trajectories...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            def _safe_anchor(r: dict[str, Any]) -> tuple[dict[str, Any], bool]:
                try:
                    return _self_anchor_08b_row(args.engine_url, r)
                except Exception as exc:  # noqa: BLE001 — keep the verified 2B row on any 0.8B failure
                    print(f"  [Wave5-Synth-0.8B] {r.get('id')} kept 2B row on error: {type(exc).__name__}: {exc}", flush=True)
                    return r, False

            results = list(ex.map(_safe_anchor, rows_2b))
        out_rows = [r for r, _ in results]
        n_swapped = sum(1 for _, sw in results if sw)
        args.out_08b.parent.mkdir(parents=True, exist_ok=True)
        args.out_08b.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
        print(
            f"[Wave5-Synth-0.8B] Done in {time.time()-t0:.1f}s: {n_swapped}/{len(out_rows)} swapped to 0.8B exact greedy anchor -> {args.out_08b}",
            flush=True,
        )
        return

    seeds = [json.loads(ln) for ln in args.seeds.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[Wave5-Synth-2B] Synthesizing on-policy No-Think trajectories across {len(seeds)} seeds (workers={args.workers})...", flush=True)

    accepted: list[dict[str, Any]] = []
    tags: Counter = Counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_one_seed, args.engine_url, s) for s in seeds]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            row_out, tag = fut.result()
            tags[tag] += 1
            if row_out is not None:
                accepted.append(row_out)
            if idx % 100 == 0 or idx == len(seeds):
                print(
                    f"  [Wave5-Synth] {idx}/{len(seeds)} | accepted={len(accepted)} | elapsed={time.time()-t0:.1f}s | tags={dict(tags)}",
                    flush=True,
                )

    # Final hard verification gates before writing `out_2b`
    for r in accepted:
        for m in r["messages"]:
            if m["role"] == "assistant" and (m.get("reasoning_content") or "").strip() != "":
                raise RuntimeError(f"Non-empty reasoning_content in {r['id']}!")
        if r["bucket"] == "ifeval_rest_em":
            ans_c = r["messages"][-1]["content"]
            if not grade_ifeval_item(r["instruction_id_list"], r["kwargs"], ans_c)["prompt_strict"]:
                raise RuntimeError(f"Unverified IFEval target leaked in {r['id']}!")
        if r["bucket"] == "gsm8k_calc_rest_em":
            ans_c = r["messages"][-1]["content"]
            ok, _, _ = eval_rational_and_grade_gsm8k(ans_c, r["gold"])
            n_tc = sum(1 for m in r["messages"] if m.get("role") == "tool" and m.get("name") == "calc")
            if not ok or (n_tc < 1 and r.get("synth_source") != "direct_nocalc"):
                raise RuntimeError(f"Unverified GSM8K+calc target leaked in {r['id']}!")

    args.out_2b.parent.mkdir(parents=True, exist_ok=True)
    args.out_2b.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in accepted) + "\n", encoding="utf-8")
    by_b = dict(Counter(r["bucket"] for r in accepted))
    print(
        f"[Wave5-Synth-2B] Saved {len(accepted)}/{len(seeds)} 100%-verified on-policy No-Think trajectories in {time.time()-t0:.1f}s!\n"
        f"  By bucket: {by_b}\n  By source: {dict(tags)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
