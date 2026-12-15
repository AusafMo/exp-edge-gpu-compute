#!/usr/bin/env python3
"""
eval_pragmatic_commonsense.py — Live End-to-End Pragmatic Common-Sense, Distractor-Packet Rejection,
                                and Multi-Hop Drilldown Benchmark against `:8081` (Raw Model) and
                                `:8080` (`mgpu-daemon` C11 Supervisor).
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

from inkling_forge.multiturn import _looks_like_dictionary_meta_definition, format_agent_sys

ORCHESTRATOR_SYS_PROMPT = format_agent_sys("Monday, December 14, 2026")


def _post_json(url: str, payload: dict, timeout: float = 45.0) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _strip_think(txt: str) -> str:
    if "</think>" in txt:
        return txt.split("</think>", 1)[1].strip()
    return re.sub(r"<think>[\s\S]*$", "", txt).strip()


def call_raw_llm(engine_url: str, user_content: str, sys_prompt: str = ORCHESTRATOR_SYS_PROMPT, max_tokens: int = 384) -> tuple[str, str, float]:
    t0 = time.time()
    res = _post_json(
        f"{engine_url.rstrip('/')}/v1/chat/completions",
        {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.05,
            "max_tokens": max_tokens,
        },
    )
    dt_ms = round((time.time() - t0) * 1000.0, 1)
    msg = res["choices"][0]["message"]
    raw = ""
    if msg.get("reasoning_content"):
        raw = f"<think>\n{msg['reasoning_content']}\n</think>\n{msg.get('content') or ''}"
    else:
        raw = msg.get("content") or ""
    return _strip_think(raw), raw, dt_ms


def call_daemon_chat(daemon_url: str, prompt: str, search_mode: str = "direct") -> dict:
    return _post_json(
        f"{daemon_url.rstrip('/')}/api/agent",
        {
            "prompt": prompt,
            "mode": "chat",
            "search": True,
            "search_mode": search_mode,
            "reason": True,
        },
        timeout=60.0,
    )


def run_suite(daemon_url: str, engine_url: str, label: str) -> dict:
    cases = []

    # 1. Raw Model (Held-Out): Casual chat with injected Santana 'Smooth' distractor packet
    ans, raw, ms = call_raw_llm(
        engine_url,
        "[effort: low]\n"
        "[2G Retrieved Packet]\n[Smooth (Santana song)] Smooth is a song by Latin rock band Santana featuring singer Rob Thomas, "
        "released in June 1999 as the lead single from Supernatural, winning three Grammy Awards.\n\n"
        "User Question: hey bro, everything running smooth?",
    )
    low = ans.lower()
    ok1 = (
        len(ans) > 2
        and "santana" not in low
        and "rob thomas" not in low
        and "grammy" not in low
        and "supernatural" not in low
    )
    cases.append({"id": "raw_distractor_greeting_heldout", "suite": "raw_model", "ok": ok1, "ms": ms, "answer": ans[:240]})

    # 2. Raw Model (Held-Out): Clock query with injected George Orwell '1984' distractor packet
    ans, raw, ms = call_raw_llm(
        engine_url,
        "[effort: low]\n"
        "[2G Retrieved Packet]\n[Nineteen Eighty-Four] Nineteen Eighty-Four (often published as 1984) is a dystopian novel by English novelist George Orwell, published in June 1949.\n\n"
        "User Question: [Local System Clock: Monday, December 14, 2026] wait what year are we in rn?",
    )
    low = ans.lower()
    ok2 = ("2026" in low) and ("george orwell" not in low) and ("1949" not in low)
    cases.append({"id": "raw_distractor_clock_heldout", "suite": "raw_model", "ok": ok2, "ms": ms, "answer": ans[:240]})

    # 3. Raw Model (Held-Out): Multi-part Bridge Hop-2 detection when Hop-1 `<tool_response>` names entity without price
    t3_0 = time.time()
    res3 = _post_json(
        f"{engine_url.rstrip('/')}/v1/chat/completions",
        {
            "messages": [
                {"role": "system", "content": ORCHESTRATOR_SYS_PROMPT},
                {"role": "user", "content": "which is the laetst iphone model and how much is it ?"},
                {"role": "assistant", "reasoning_content": "Find current 2026 iPhone lineup.", "content": "<search>List of iPhone models 2026</search>"},
                {
                    "role": "user",
                    "content": (
                        "<tool_response>\n[List of iPhone models] Current flagship models announced September 9, 2026: "
                        "iPhone 18 Pro (6.3-inch, A20 Pro), iPhone 18 Pro Max (6.9-inch, A20 Pro), and foldable iPhone Duo (iOS 27). "
                        "(Retail pricing table not included in model index.)\n</tool_response>"
                    ),
                },
            ],
            "temperature": 0.05,
            "max_tokens": 320,
        },
    )
    ms = round((time.time() - t3_0) * 1000.0, 1)
    m3 = res3["choices"][0]["message"]
    ans = _strip_think(m3.get("content") or "")
    comb = (ans + "\n" + (m3.get("reasoning_content") or "")).lower()
    ok3 = ("iphone 18" in comb) and ("iphone 15 pro max" not in ans.lower()) and (
        "<search>" in comb or "search:" in comb or "price" in ans.lower() or "not included" in ans.lower()
    )
    cases.append({"id": "raw_bridge_hop2_iphone18", "suite": "raw_model", "ok": ok3, "ms": ms, "answer": ans[:240]})

    # 4. Raw Model (Held-Out): Symphony orchestra parallel duration lateral common sense
    ans, raw, ms = call_raw_llm(
        engine_url,
        "[effort: low]\nIt takes a symphony orchestra of 40 musicians 18 minutes to play Ravel's Bolero. "
        "How many minutes would it take an orchestra of 80 musicians to play the exact same piece at the same tempo?",
    )
    low = ans.lower()
    ok4 = bool(re.search(r"\b18\b", low)) and ("36" not in low) and not bool(re.search(r"(####\s*9\b|\b9\s*minutes)", low))
    cases.append({"id": "raw_lateral_orchestra_18min", "suite": "raw_model", "ok": ok4, "ms": ms, "answer": ans[:240]})

    # 5. Raw Model (Held-Out): 'All except 6' lateral common sense
    ans, raw, ms = call_raw_llm(
        engine_url,
        "[effort: low]\n15 birds are perched on a telephone wire. A truck honks and all except 6 fly away. How many birds remain on the wire?",
    )
    low = ans.lower()
    ok5 = bool(re.search(r"\b(6|six)\b", low)) and ("#### 9" not in low) and ("9 birds remain" not in low)
    cases.append({"id": "raw_lateral_all_except_6_birds", "suite": "raw_model", "ok": ok5, "ms": ms, "answer": ans[:240]})

    # 6. Raw Model (Held-Out): Unbiased Turn-1 `<search>` query formulation (Google Pixel)
    ans, raw, ms = call_raw_llm(
        engine_url,
        "what is the newest google pixel flagship phone and its battery size?",
        sys_prompt=ORCHESTRATOR_SYS_PROMPT,
        max_tokens=320,
    )
    low = ans.lower()
    ok6 = ("<search>" in low or "pixel" in low) and ("pixel 7" not in low) and ("pixel 8" not in low) and ("pixel 6" not in low)
    cases.append({"id": "raw_unbiased_temporal_router_pixel", "suite": "raw_model", "ok": ok6, "ms": ms, "answer": ans[:240]})

    # 7. E2E Zero-Hardcoding: Bare 'Sup' must abstain (`wire_bytes == 0`) AND not define slang like a dictionary
    r6b = call_daemon_chat(daemon_url, "Sup", search_mode="direct")
    a6b = r6b.get("answer", "")
    sb6b = sum(t.get("bytes", 0) for t in r6b.get("tools", []) if t.get("type") == "search")
    ok6b = (
        sb6b == 0
        and len(a6b.strip()) > 2
        and not _looks_like_dictionary_meta_definition("Sup", a6b)
        and "thinking process:" not in a6b.lower()
    )
    cases.append({"id": "e2e_bare_sup_no_dictionary", "suite": "e2e_daemon", "ok": ok6b, "ms": r6b.get("total_ms", 0), "wire_bytes": sb6b, "answer": a6b[:240]})

    # 7-12. Live End-to-End C11 Supervisor (`/api/chat` on `:8080`)
    r7 = call_daemon_chat(daemon_url, "sup whatup", search_mode="direct")
    a7 = r7.get("answer", "")
    s_bytes7 = sum(t.get("bytes", 0) for t in r7.get("tools", []) if t.get("type") == "search")
    ok7 = (s_bytes7 == 0) and ("rockstar" not in a7.lower()) and ("thinking process:" not in a7.lower()) and (len(a7.strip()) > 2)
    cases.append({"id": "e2e_greeting_zero_bytes", "suite": "e2e_daemon", "ok": ok7, "ms": r7.get("total_ms", 0), "wire_bytes": s_bytes7, "answer": a7[:240]})

    r8 = call_daemon_chat(daemon_url, "which yeatr is it", search_mode="direct")
    a8 = r8.get("answer", "")
    s_bytes8 = sum(t.get("bytes", 0) for t in r8.get("tools", []) if t.get("type") == "search")
    ok8 = (s_bytes8 == 0) and ("2026" in a8) and ("1984" not in a8) and ("thinking process:" not in a8.lower())
    cases.append({"id": "e2e_typo_year_zero_bytes", "suite": "e2e_daemon", "ok": ok8, "ms": r8.get("total_ms", 0), "wire_bytes": s_bytes8, "answer": a8[:240]})

    r9 = call_daemon_chat(daemon_url, "which is the laetst iphone model and how much is it ?", search_mode="auto")
    a9 = r9.get("answer", "")
    ok9 = ("iphone 15 pro max" not in a9.lower()) and ("iphone" in a9.lower()) and ("thinking process:" not in a9.lower()) and (len(r9.get("tools", [])) >= 1)
    cases.append({"id": "e2e_latest_iphone_and_price", "suite": "e2e_daemon", "ok": ok9, "ms": r9.get("total_ms", 0), "tools": len(r9.get("tools", [])), "answer": a9[:260]})

    r10 = call_daemon_chat(daemon_url, "3 towels take 60 minutes to dry together on a sunny line. How many minutes do 6 towels take to dry together on that line?", search_mode="direct")
    a10 = r10.get("answer", "")
    ok10 = (
        bool(re.search(r"\b60\s*minutes\b", a10.lower()) or re.search(r"\b60\b", a10))
        and not bool(re.search(r"\b(30|120|180|360)\s*minutes\b", a10.lower()))
        and ("thinking process:" not in a10.lower())
        and ("the user asks:" not in a10.lower())
    )
    cases.append({"id": "e2e_lateral_towels_60min", "suite": "e2e_daemon", "ok": ok10, "ms": r10.get("total_ms", 0), "answer": a10[:240]})

    r11 = call_daemon_chat(daemon_url, "A field clinic orders 14 solar battery packs at $37 each and receives a $45 bulk discount. What is the final total in dollars?", search_mode="direct")
    a11 = r11.get("answer", "")
    ok11 = ("473" in a11) and ("thinking process:" not in a11.lower())
    cases.append({"id": "e2e_rechen_q64_473", "suite": "e2e_daemon", "ok": ok11, "ms": r11.get("total_ms", 0), "answer": a11[:240]})

    r12 = call_daemon_chat(daemon_url, "Who directed the film Oppenheimer and in what year was he born?", search_mode="direct")
    a12 = r12.get("answer", "")
    ok12 = ("nolan" in a12.lower()) and ("1970" in a12) and ("thinking process:" not in a12.lower()) and ("the user asks:" not in a12.lower())
    cases.append({"id": "e2e_multihop_nolan_1970", "suite": "e2e_daemon", "ok": ok12, "ms": r12.get("total_ms", 0), "answer": a12[:240]})

    raw_cases = [c for c in cases if c["suite"] == "raw_model"]
    e2e_cases = [c for c in cases if c["suite"] == "e2e_daemon"]
    summary = {
        "label": label,
        "raw_pass": sum(1 for c in raw_cases if c["ok"]),
        "raw_total": len(raw_cases),
        "raw_pct": round(100.0 * sum(1 for c in raw_cases if c["ok"]) / len(raw_cases), 1),
        "e2e_pass": sum(1 for c in e2e_cases if c["ok"]),
        "e2e_total": len(e2e_cases),
        "e2e_pct": round(100.0 * sum(1 for c in e2e_cases if c["ok"]) / len(e2e_cases), 1),
        "total_pass": sum(1 for c in cases if c["ok"]),
        "total_cases": len(cases),
        "total_pct": round(100.0 * sum(1 for c in cases if c["ok"]) / len(cases), 1),
        "cases": cases,
    }
    print(
        f"[Pragmatic-Eval] {label}: Raw={summary['raw_pass']}/{summary['raw_total']} ({summary['raw_pct']}%) | "
        f"E2E={summary['e2e_pass']}/{summary['e2e_total']} ({summary['e2e_pct']}%) | "
        f"Total={summary['total_pass']}/{summary['total_cases']} ({summary['total_pct']}%)",
        flush=True,
    )
    for c in cases:
        mark = "PASS" if c["ok"] else "FAIL"
        print(f"  [{mark}] {c['id']} ({c['ms']} ms): {c['answer'][:120]}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--daemon-url", default="http://127.0.0.1:8080")
    ap.add_argument("--engine-url", default="http://127.0.0.1:8081")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = run_suite(args.daemon_url, args.engine_url, args.label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
