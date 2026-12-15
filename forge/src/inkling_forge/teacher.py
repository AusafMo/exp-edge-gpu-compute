"""
teacher.py — Samples Teacher Trajectories (`Inkling-2-Mini` via vLLM / CUDA / Metal llama-server),
             Applies Deterministic 7-Gate Verification (including Multi-Hop Bridge Drilldowns &
             Noisy-Packet Common-Sense Rejection), and Emits Loss-Masked Training Conversations.

Crucial Loss-Masking Invariant ("Synthesizer & Common-Sense Orchestrator, Not Dumb Encyclopedia"):
  Every retrieved 2G `<tool_response>` micro-packet (including deliberately irrelevant distractor
  packets!) is placed strictly in the prompt prefix (`trainable = False`), while ONLY the student's
  `<think>`, tool routing (`SEARCH:`), and grounded/pragmatic synthesis receive gradient updates.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.request
from fractions import Fraction
from pathlib import Path


PROXY_FREE_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

ORCHESTRATOR_SYS_PROMPT = (
    "You are MGPU-Edge, a compact bandwidth- and compute-aware local orchestrator and resource synthesizer.\n"
    "Respect the requested `[effort: low|med|high]` compute budget:\n"
    "- `[effort: low]`: 0-25 words inside `<think>...</think>`, then respond or route directly.\n"
    "- `[effort: med]`: concise 30-110 word plan inside `<think>...</think>`.\n"
    "- `[effort: high]`: rigorous 90-220 word step-by-step derivation inside `<think>...</think>`.\n"
    "Pragmatic Common-Sense & Tool Rules:\n"
    "1. Check intent first: if a `[2G Retrieved Packet]` is unrelated to the user's message (e.g. casual chat, "
    "greetings, coding, or everyday logic questions), ignore the irrelevant packet completely and reply naturally.\n"
    "2. For factual lookups with a relevant `[2G Retrieved Packet]`, verify EVERY part of the user's question is answered. "
    "If Hop 1 identifies an entity (e.g. a product or person) but lacks a requested detail (e.g. price, date, or second hop), "
    "do NOT stop halfway—emit `SEARCH: <specific entity + missing detail>`. When complete, cite `Quote: <exact span>` and `Final Answer: <answer>`.\n"
    "3. Offload arithmetic to the local 64-bit C rational engine using `<<expr = result>>` (e.g. `<<16 - 3 - 4 = 9>>`), ending quantitative problems with `#### <number>`."
)


def _norm(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()


def _eval_rational_brackets(text: str) -> tuple[str, int]:
    """Recomputes every `<<expr = ...>>` using exact Python `Fraction` (mirroring C `Rechen-Q64`)."""
    fixes = 0

    def repl(m: re.Match) -> str:
        nonlocal fixes
        inside = m.group(1)
        expr = inside.split("=")[0].strip()
        if not re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s]+", expr):
            return m.group(0)
        try:
            f_expr = re.sub(r"\d+(?:\.\d+)?", lambda nm: f"Fraction('{nm.group(0)}')", expr)
            val = eval(f_expr, {"__builtins__": {}}, {"Fraction": Fraction})
            v_str = str(val.numerator) if val.denominator == 1 else f"{float(val):.6g}"
            fixes += 1
            return f"<<{expr} = {v_str}>>"
        except Exception:
            return m.group(0)

    return re.sub(r"<<([^>]{1,120})>>", repl, text), fixes


def verify_rollout(item: dict, raw_text: str) -> tuple[bool, str, str]:
    """Deterministic verifier gate across all pillars. Returns `(passed, cleaned_response, reason)`."""
    txt = raw_text.strip()
    if not txt:
        return False, "", "empty"

    if "<|thought|>" in txt and "<think>" not in txt:
        txt = txt.replace("<|thought|>", "<think>", 1)
    if "<think>" not in txt:
        if "</think>" in txt:
            txt = "<think>\n" + txt
        elif item.get("effort") == "low":
            txt = "<think></think>\n" + txt
        else:
            parts = txt.split("\n\n", 1)
            if len(parts) == 2:
                txt = f"<think>\n{parts[0].strip()}\n</think>\n{parts[1].strip()}"
            else:
                txt = f"<think>\nPlan concisely.\n</think>\n{txt}"

    if len(txt.split()) > 420:
        return False, "", "too_long_overthinking"

    pillar = item["pillar"]
    after_think = txt.split("</think>")[-1].strip()
    if not after_think:
        return False, "", "empty_after_think"

    # 1. Multi-Part Bridge Drilldown (`bridge_hop2`): Hop 1 gave Doc A, withheld Doc B -> MUST emit targeted Hop-2 `SEARCH:`
    if pillar == "bridge_hop2":
        m_srch = re.search(r"SEARCH:\s*([^\n`]{3,70})", after_think, flags=re.IGNORECASE)
        if not m_srch:
            return False, "", "missed_bridge_hop2_search"
        if re.search(r"final\s*answer\s*:", after_think, flags=re.IGNORECASE):
            return False, "", "premature_final_answer_without_hop2"
        q2 = m_srch.group(1).strip()
        if len(q2.split()) > 9:
            return False, "", "bridge_query_too_verbose"
        # Verify the Hop-2 query actually targets the discovered bridge entity (`missing_bridge_doc`), not vague words!
        target_doc = _norm(item.get("missing_bridge_doc", ""))
        target_toks = [t for t in target_doc.split() if len(t) >= 4 and t not in ("list", "film", "song", "book", "city", "university")]
        q2_norm = _norm(q2)
        if target_toks and not any(tok in q2_norm for tok in target_toks):
            return False, "", f"hop2_missed_bridge_entity({q2}!~{target_doc})"
        return True, txt, "verified_bridge_hop2_drilldown"

    # 2. Irrelevant Packet Rejection & Conversational / Lateral Common Sense (`garbage_reject`)
    if pillar == "garbage_reject":
        if re.search(r"^\s*(?:Quote|SEARCH)\s*:", after_think, flags=re.IGNORECASE | re.MULTILINE):
            return False, "", "robotic_quote_or_search_on_pragmatic_turn"
        # Ensure zero leakage of unrelated distractor entity into the user-facing response!
        dist_title = _norm(item.get("distractor_title", ""))
        dist_toks = [t for t in dist_title.split() if len(t) >= 5 and t not in _norm(item["question"])]
        after_norm = _norm(after_think)
        if len(dist_toks) >= 2 and all(t in after_norm for t in dist_toks[:2]):
            return False, "", "leaked_garbage_packet_entity"
        must_any = item.get("must_any") or []
        if must_any:
            low_after = after_think.lower()
            if not any(m.lower() in low_after for m in must_any):
                return False, "", "failed_commonsense_sanity_check"
        if item.get("kind") == "greeting" and len(after_think.split()) > 40:
            return False, "", "greeting_too_verbose"
        return True, txt, "verified_pragmatic_garbage_rejection"

    # 3. Complete 2G Packet Synthesis (`search_synth`)
    if pillar == "search_synth":
        if item.get("needs_hop2"):
            m_srch = re.search(r"SEARCH:\s*([^\n]{3,60})", after_think, flags=re.IGNORECASE)
            if not m_srch:
                return False, "", "missed_required_hop2_search"
            if len(m_srch.group(1).strip().split()) > 8:
                return False, "", "hop2_query_too_verbose_for_2g"
            return True, txt, "verified_hop2_request"
        else:
            if re.search(r"^\s*SEARCH:", after_think, flags=re.IGNORECASE | re.MULTILINE):
                return False, "", "unnecessary_2g_hop"
            gold_n = _norm(item["gold_answer"])
            ans_m = re.search(r"final\s*answer\s*:\s*(.+)", after_think, flags=re.IGNORECASE)
            cand_n = _norm(ans_m.group(1) if ans_m else after_think)
            if not gold_n or gold_n not in cand_n:
                return False, "", "wrong_factual_synthesis"
            return True, txt, "verified_2g_synthesis"

    # 4. Everyday Common-Sense Judgement (`commonsense`) & Technical MCQA (`stem_exam`)
    if pillar in ("commonsense", "stem_exam"):
        m_let = re.findall(r"final\s*answer\s*[:\-is\s]*\(?([A-J])\)?(?:\b|$)", after_think, flags=re.IGNORECASE)
        if not m_let:
            m_let = re.findall(r"\b([A-J])\b", after_think[-80:])
        if not m_let or m_let[-1].upper() != item["gold_answer"].upper():
            return False, "", f"wrong_{pillar}_option"
        tag = "verified_commonsense_mcqa" if pillar == "commonsense" else "verified_stem_mcqa"
        return True, txt, tag

    # 5. Exact Rational Math (`math_c_fpu`)
    if pillar == "math_c_fpu":
        txt, n_br = _eval_rational_brackets(txt)
        if n_br == 0:
            return False, "", "missing_c_fpu_brackets"
        after_think = txt.split("</think>")[-1]
        m_num = re.findall(r"####\s*([\-+]?\d+(?:,\d{3})*(?:\.\d+)?)", after_think)
        if not m_num:
            m_num = re.findall(r"[\-+]?\d+(?:,\d{3})*(?:\.\d+)?", after_think)
        if not m_num:
            return False, "", "no_final_number"
        pred_num = m_num[-1].replace(",", "")
        try:
            if abs(float(pred_num) - float(item["gold_answer"])) > 1e-4:
                return False, "", f"math_mismatch({pred_num}!={item['gold_answer']})"
        except Exception:
            return False, "", "num_parse_err"
        return True, txt, "verified_exact_rational"

    # 6. Executable Python & Tool Dispatch (`code_tool`)
    if pillar == "code_tool":
        code_blocks = re.findall(r"```(?:python)?\s*([\s\S]*?)```", after_think)
        code = code_blocks[-1].strip() if code_blocks else after_think.strip()
        if "def " not in code:
            return False, "", "no_python_def"
        test_script = (
            (item.get("test_setup") or "")
            + "\n"
            + code
            + "\n"
            + "\n".join(item["unit_tests"])
            + "\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(test_script)
            tf_path = tf.name
        try:
            proc = subprocess.run(
                [sys.executable, tf_path],
                capture_output=True,
                text=True,
                timeout=3.5,
            )
            if proc.returncode != 0:
                return False, "", "pytest_failed"
        except Exception:
            return False, "", "pytest_timeout"
        finally:
            try:
                Path(tf_path).unlink(missing_ok=True)
            except Exception:
                pass
        return True, txt, "verified_unit_tests"

    return False, "", "unknown_pillar"


def build_user_turn(item: dict) -> str:
    eff_tag = f"[effort: {item['effort']}]"
    p = item["pillar"]
    if p in ("search_synth", "bridge_hop2"):
        return (
            f"{eff_tag}\n"
            f"[2G Retrieved Packet ({item['packet_bytes']} B)]:\n{item['micro_packet_2g']}\n\n"
            f"Question: {item['question']}\n"
            "If the packet completely answers every part of the question, cite `Quote: ...` and `Final Answer: <concise exact answer>`. "
            "If an intermediate entity is found or a required detail is still missing, output `SEARCH: <2-5 word follow-up query>`."
        )
    if p == "garbage_reject":
        if item.get("micro_packet_2g"):
            return (
                f"{eff_tag}\n"
                f"[2G Retrieved Packet ({item['packet_bytes']} B)]:\n{item['micro_packet_2g']}\n\n"
                f"User: {item['question']}"
            )
        return f"{eff_tag}\nUser: {item['question']}"
    if p == "math_c_fpu":
        return (
            f"{eff_tag}\n"
            f"Problem: {item['question']}\n"
            "Write every arithmetic step inside `<<...>>` brackets (e.g. `<<16 - 3 - 4 = 9>>`) and end with `#### <number>`."
        )
    if p == "code_tool":
        return (
            f"{eff_tag}\n"
            f"Task: {item['question']}\n"
            "Write a clean, self-contained Python function inside a ```python``` block."
        )
    return (
        f"{eff_tag}\n"
        f"{item['question']}\n"
        "Use pragmatic reasoning to eliminate wrong choices concisely and end with `Final Answer: <single letter>`."
    )


EFFORT_TO_INKLING_SCALAR = {
    "low": 0.05,
    "med": 0.15,
    "high": 0.30,
}


def _call_openai_chat(
    api_url: str,
    api_key: str,
    model: str,
    sys_p: str,
    user_p: str,
    effort: str = "med",
    max_tokens: int = 480,
    temperature: float = 0.25,
) -> str:
    eff_val = EFFORT_TO_INKLING_SCALAR.get(effort, 0.15)
    payload = json.dumps({
        "model": model,
        "chat_template_kwargs": {"reasoning_effort": eff_val},
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user_p},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{api_url.rstrip('/')}/v1/chat/completions", data=payload, headers=headers, method="POST")
    opener = PROXY_FREE_OPENER if ("127.0.0.1" in api_url or "localhost" in api_url) else urllib.request.build_opener()
    with opener.open(req, timeout=120.0) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    msg = data["choices"][0]["message"]
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    if reasoning and "<think>" not in content:
        return f"<think>\n{reasoning.strip()}\n</think>\n{content.strip()}"
    return content


def sample_and_verify_dataset(
    prompts_path: Path,
    out_path: Path,
    teacher_url: str,
    teacher_model: str = "inkling-2-mini",
    api_key: str = "",
    k_rollouts: int = 2,
    workers: int = 8,
) -> dict:
    items = []
    with open(prompts_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    all_pillars = ("search_synth", "bridge_hop2", "garbage_reject", "commonsense", "code_tool", "math_c_fpu", "stem_exam")
    t0 = time.time()
    accepted = []
    existing_ids: set[str] = set()
    stats_by_pillar = {p: {"tried": 0, "accepted": 0} for p in all_pillars}

    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as ef:
            for line in ef:
                if line.strip():
                    row = json.loads(line)
                    accepted.append(row)
                    existing_ids.add(row["id"])
                    if row.get("pillar") in stats_by_pillar:
                        stats_by_pillar[row["pillar"]]["tried"] += 1
                        stats_by_pillar[row["pillar"]]["accepted"] += 1

    pending_items = [it for it in items if it["id"] not in existing_ids]

    def process_one(item: dict) -> dict | None:
        if workers == 1:
            time.sleep(0.35)
        user_turn = build_user_turn(item)
        eff = item.get("effort", "med")
        tok_cap = 320 if eff == "low" else 520
        candidates = []
        for r_idx in range(k_rollouts):
            temp = 0.20 if r_idx == 0 else 0.65
            try:
                raw = _call_openai_chat(
                    teacher_url,
                    api_key,
                    teacher_model,
                    ORCHESTRATOR_SYS_PROMPT,
                    user_turn,
                    effort=eff,
                    max_tokens=tok_cap,
                    temperature=temp,
                )
            except Exception:
                continue
            ok, cleaned, reason = verify_rollout(item, raw)
            if ok:
                candidates.append((len(cleaned), cleaned, reason))
                if len(cleaned) < 700:
                    break
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        _, best_resp, reason = candidates[0]
        return {
            "id": item["id"],
            "pillar": item["pillar"],
            "effort": item["effort"],
            "verify_tag": reason,
            "messages": [
                {"role": "system", "content": ORCHESTRATOR_SYS_PROMPT, "trainable": False},
                {"role": "user", "content": user_turn, "trainable": False},
                {"role": "assistant", "content": best_resp, "trainable": True},
            ],
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    with open(out_path, "a", encoding="utf-8") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(process_one, it): it for it in pending_items}
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                it = futs[fut]
                done_cnt += 1
                pil = it["pillar"]
                if pil in stats_by_pillar:
                    stats_by_pillar[pil]["tried"] += 1
                res = fut.result()
                if res is not None:
                    if pil in stats_by_pillar:
                        stats_by_pillar[pil]["accepted"] += 1
                    accepted.append(res)
                    with write_lock:
                        out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        out_f.flush()
                if done_cnt % 25 == 0 or done_cnt == len(pending_items):
                    tot_done = len(existing_ids) + done_cnt
                    print(
                        f"  [Teacher Verifier] {tot_done}/{len(items)} processed | "
                        f"verified={len(accepted)} ({100.0*len(accepted)/max(1, tot_done):.1f}%) | "
                        f"elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )

    return {
        "tried": len(items),
        "accepted": len(accepted),
        "accept_rate_pct": round(100.0 * len(accepted) / max(1, len(items)), 1),
        "by_pillar": stats_by_pillar,
        "elapsed_s": round(time.time() - t0, 1),
    }
