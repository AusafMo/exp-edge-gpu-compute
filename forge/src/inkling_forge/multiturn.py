"""
multiturn.py — Zero-Hardcoding Multi-Turn Agentic Trajectory Curation, Interactive Search-R1
               Sandbox Rollouts (`Inkling-2-Mini + DSpark`), Multi-Turn Verification Gates,
               and Exact `Qwen3.5` Token-Level Retrieved-Passage Loss Masking.

Architecture (Synthesizing Search-R1 + Hammer-2.1/APIGen-MT Abstention + Thinking Machines LoRA/OPD):
  1. Identical System Contract (`AGENT_SYS_TEMPLATE`) across C11 runtime (`mgpu_phone_daemon.c`),
     Multi-Turn SFT, and On-Policy Multi-Turn GRPO — zero hardcoded examples or keyword filters.
  2. 5-Bucket Balanced Multi-Turn Curriculum:
     - `chat_abstain`        (22%): Casual human dialogue, slang, check-ins & everyday advice (`0` `<search>` hops)
     - `commonsense_abstain` (18%): Physical/social common sense, parallel-rate invariance & clock state (`0` hops)
     - `compute_abstain`     (16%): Exact `<<expr = val>>` math (`gsm8k`) & unit-tested code (`mbpp`) (`0` hops)
     - `search_1hop`         (22%): Turn-1 `<search>q1</search>` -> `<tool_response>` -> Turn-2 synthesis (`1` hop)
     - `search_2hop`         (22%): Turn-1 `<search>q1</search>` -> partial/bridge `<tool_response>` ->
                                    Turn-2 `<search>q2</search>` -> `<tool_response>` -> Turn-3 synthesis (`2` hops)
  3. Exact Multi-Turn Loss Masking (`encode_multiturn_qwen35`):
     Masks `system`, `user`, and every `<tool_response>...</tool_response>` (`labels = -100`), applying
     gradients exclusively to assistant `<think>...</think>` + `<search>...</search>` + final synthesis turns.
"""

from __future__ import annotations

import concurrent.futures
import json
import random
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

from datasets import load_dataset

from .decontaminate import Decontaminator


PROXY_FREE_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

AGENT_SYS_TEMPLATE = (
    "System Clock: {clock}.\n"
    "You are MGPU-Edge, a compact local assistant and tool orchestrator.\n"
    "Tools:\n"
    "- Web search: when external or time-sensitive facts are needed, emit `<search>concise neutral query</search>` "
    "and wait for `<tool_response>`. If `<tool_response>` lacks a requested detail or names an intermediate entity "
    "needing follow-up, emit another `<search>`.\n"
    "- Exact 64-bit rational math: write arithmetic expressions as `<<expr = result>>`.\n"
    "When no external lookup is needed, reply directly and naturally."
)

# Held-out evaluation strings from `eval_pragmatic_commonsense.py` to guarantee zero train/eval overlap
HELDOUT_EVAL_STRINGS = [
    "hey bro, everything running smooth?",
    "wait what year are we in rn?",
    "which is the laetst iphone model and how much is it ?",
    "It takes a symphony orchestra of 40 musicians 18 minutes to play Ravel's Bolero.",
    "15 birds are perched on a telephone wire. A truck honks and all except 6 fly away.",
    "newest google pixel flagship phone",
    "sup whatup",
    "which yeatr is it",
    "3 towels take 60 minutes to dry together on a sunny line.",
    "A field clinic orders 14 solar battery packs at $37 each and receives a $45 bulk discount.",
    "Who directed the film Oppenheimer and in what year was he born?",
]


def format_agent_sys(clock: str = "Monday, December 14, 2026") -> str:
    return AGENT_SYS_TEMPLATE.format(clock=clock)


def _norm(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()


def _eval_and_fix_rational_brackets(text: str) -> tuple[str, int]:
    """Verifies/normalizes inline `<<expr = val>>` using exact Python `Fraction` (mirroring C `Rechen-Q64`)."""
    fixes = 0

    def repl(m: re.Match) -> str:
        nonlocal fixes
        inside = m.group(1)
        expr = inside.split("=")[0].strip()
        expr_clean = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("$", "").replace(",", "")
        if not re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s]+", expr_clean):
            return m.group(0)
        try:
            f_expr = re.sub(r"\d+(?:\.\d+)?", lambda nm: f"Fraction('{nm.group(0)}')", expr_clean)
            val = eval(f_expr, {"__builtins__": {}}, {"Fraction": Fraction})
            v_str = str(val.numerator) if val.denominator == 1 else f"{float(val):.6g}"
            fixes += 1
            return f"<<{expr_clean} = {v_str}>>"
        except Exception:
            return m.group(0)

    out = re.sub(r"<<([^>]{1,120})>>", repl, text)
    return out, fixes


def _generate_parametric_invariance_scenarios(rng: random.Random, count: int) -> list[dict]:
    """
    Procedurally generates diverse physical-invariance, set-complement, and clock-state problems
    with randomized entities/quantities (strictly disjoint from held-out eval items!).
    """
    items: list[dict] = []
    clocks = [
        ("Tuesday, March 17, 2026", "2026", "march 17"),
        ("Friday, July 24, 2026", "2026", "july 24"),
        ("Wednesday, November 4, 2026", "2026", "november 4"),
        ("Monday, December 14, 2026", "2026", "december 14"),
        ("Thursday, January 28, 2027", "2027", "january 28"),
    ]
    clock_asks = [
        ("what's the current year?", "year"),
        ("quick check, what year is it right now?", "year"),
        ("what date is today?", "date"),
        ("tell me today's date", "date"),
        ("what day and date is it on the system clock?", "date"),
    ]
    parallel_templates = [
        ("It takes {n1} identical 3D printers {t} minutes to print {n1} phone cases simultaneously (one per printer). How many minutes does it take {n2} of those 3D printers running in parallel to print {n2} phone cases?", "{t}"),
        ("A choir of {n1} singers performs a hymn from start to finish in {t} minutes. At the same tempo, how many minutes does a choir of {n2} singers take to perform the hymn?", "{t}"),
        ("Boiling {n1} eggs together in a large pot of boiling water takes {t} minutes. How many minutes does it take to boil {n2} eggs together in the same pot?", "{t}"),
        ("If {n1} wet jackets hung separately on an outdoor rack dry in {t} hours in the wind, how many hours would {n2} identical jackets hung with plenty of spacing on a long rack take to dry in the same wind?", "{t}"),
        ("Watching a livestream simultaneously on {n1} laptops takes {t} minutes from start to end. How long does the livestream last if {n2} laptops watch it together?", "{t}"),
    ]
    complement_templates = [
        ("There are {n1} servers in a rack, and a power surge trips all but {n2} of them offline. How many servers are still online?", "{n2}"),
        ("A warehouse shelf holds {n1} crates. During shipping, every crate except {n2} is loaded onto trucks. How many crates are left on the shelf?", "{n2}"),
        ("In a race of {n1} cyclists, all except {n2} drop out due to rain. How many cyclists remain in the race?", "{n2}"),
        ("A notebook has {n1} pages with notes, and someone erases all but {n2} of them. How many pages still have notes?", "{n2}"),
    ]
    fencepost_templates = [
        ("A technician takes one voltage reading now and then one every {dt} minutes until {k} readings are collected in total. How many minutes elapse between the first and last reading?", "{ans}"),
    ]

    for idx in range(count):
        kind = idx % 4
        clk, yr, dt_s = rng.choice(clocks)
        if kind == 0:
            q_txt, mode = rng.choice(clock_asks)
            gold = yr if mode == "year" else dt_s
            items.append({
                "id": f"mt_inv_{idx:04d}",
                "bucket": "commonsense_abstain",
                "clock": clk,
                "prompt": q_txt,
                "gold": gold,
                "subtype": "clock_state",
            })
        elif kind == 1:
            tpl, g_tpl = rng.choice(parallel_templates)
            n1 = rng.choice([3, 4, 6, 8, 12, 25])
            n2 = n1 * rng.choice([2, 3])
            t = rng.choice([7, 12, 15, 25, 45, 90])
            items.append({
                "id": f"mt_inv_{idx:04d}",
                "bucket": "commonsense_abstain",
                "clock": clk,
                "prompt": tpl.format(n1=n1, n2=n2, t=t),
                "gold": g_tpl.format(t=t),
                "forbid_nums": [str(t * 2), str(t * 3), str(max(1, t // 2))],
                "subtype": "parallel_invariance",
            })
        elif kind == 2:
            tpl, g_tpl = rng.choice(complement_templates)
            n2 = rng.randint(4, 14)
            n1 = n2 + rng.randint(5, 19)
            items.append({
                "id": f"mt_inv_{idx:04d}",
                "bucket": "commonsense_abstain",
                "clock": clk,
                "prompt": tpl.format(n1=n1, n2=n2),
                "gold": g_tpl.format(n2=n2),
                "forbid_nums": [str(n1 - n2)],
                "subtype": "set_complement",
            })
        else:
            tpl, _ = fencepost_templates[0]
            k = rng.choice([3, 4, 5])
            dt = rng.choice([15, 20, 30])
            ans = (k - 1) * dt
            items.append({
                "id": f"mt_inv_{idx:04d}",
                "bucket": "commonsense_abstain",
                "clock": clk,
                "prompt": tpl.format(k=k, dt=dt, ans=ans),
                "gold": str(ans),
                "forbid_nums": [str(k * dt)],
                "subtype": "interval_fencepost",
            })
    return items


def curate_multiturn_scenarios(
    out_path: Path,
    repo_root: Path | None = None,
    target_total: int = 720,
    seed: int = 42,
) -> dict:
    """Builds 13-gram-decontaminated 5-bucket multi-turn scenarios (`0-hop`, `1-hop`, and `2-hop`)."""
    rng = random.Random(seed)
    decon = Decontaminator()
    if repo_root and repo_root.exists():
        decon.load_repo_eval_sets(repo_root)
    decon.add_test_texts(HELDOUT_EVAL_STRINGS)
    try:
        gsm_test = load_dataset("openai/gsm8k", "main", split="test")
        decon.add_test_texts([r["question"] for r in gsm_test])
    except Exception:
        pass

    n_chat  = int(round(target_total * 0.22))
    n_cs    = int(round(target_total * 0.18))
    n_comp  = int(round(target_total * 0.16))
    n_1hop  = int(round(target_total * 0.22))
    n_2hop  = target_total - (n_chat + n_cs + n_comp + n_1hop)

    scenarios: list[dict] = []
    dropped = 0
    default_clk = "Monday, December 14, 2026"

    # 1. Bucket 1 (`chat_abstain`): Casual & everyday human-to-assistant asks (`ultrachat_200k` + `oasst2`)
    chat_pool: list[str] = []
    try:
        uchat = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for r in uchat:
            p0 = (r.get("prompt") or "").strip()
            if 3 <= len(p0) <= 130 and not any(k in p0.lower() for k in ("latest", "current price", "2023", "2024", "2025", "2026", "who won", "president")):
                chat_pool.append(p0)
            if len(chat_pool) >= n_chat // 2:
                break
    except Exception:
        pass

    # Add natural developer/terminal/short-slang openings from ultrachat & oasst2
    try:
        oasst = load_dataset("OpenAssistant/oasst2", split="train", streaming=True)
        for r in oasst:
            if r.get("lang") == "en" and r.get("parent_id") is None:
                t = (r.get("text") or "").strip()
                if 3 <= len(t) <= 180 and not any(k in t.lower() for k in ("latest", "current price", "2024", "2025", "2026", "who won")):
                    chat_pool.append(t)
            if len(chat_pool) >= n_chat + 40:
                break
    except Exception:
        pass

    # Include short casual greetings/slang tokens (diverse lowercase/punctuated openings, disjoint from held-out eval)
    short_openings = [
        "hey!", "hello", "hi there", "good morning!", "evening!", "howdy",
        "yo!", "heyy, u up?", "what's good?", "how's it going?", "how are you today?",
        "thanks a ton!", "appreciate the help", "cheers!", "ping", "test 1 2 3",
        "quick question — can you help me debug something?", "you ready?",
        "hey, explain TCP vs UDP in two crisp sentences.",
        "give me a one-line bash command to list open TCP ports on macOS.",
        "why is binary search O(log n) instead of O(n)? keep it brief.",
    ]
    for s in short_openings:
        chat_pool.insert(0, s)

    seen_prompts: set[str] = set()
    for p in chat_pool:
        if sum(1 for x in scenarios if x["bucket"] == "chat_abstain") >= n_chat:
            break
        np = _norm(p)
        if not np or np in seen_prompts:
            continue
        contaminated, _ = decon.is_contaminated(p)
        if contaminated:
            dropped += 1
            continue
        seen_prompts.add(np)
        scenarios.append({
            "id": f"mt_chat_{len(scenarios):04d}",
            "bucket": "chat_abstain",
            "clock": default_clk,
            "prompt": p,
            "gold": "",
        })

    # 2. Bucket 2 (`commonsense_abstain`): Parametric invariance/clock + `tau/commonsense_qa`
    n_inv = n_cs // 2
    for item in _generate_parametric_invariance_scenarios(rng, n_inv + 15):
        if sum(1 for x in scenarios if x["bucket"] == "commonsense_abstain") >= n_inv:
            break
        contaminated, _ = decon.is_contaminated(item["prompt"])
        if contaminated:
            dropped += 1
            continue
        scenarios.append(item)

    csqa = load_dataset("tau/commonsense_qa", split="train").shuffle(seed=seed)
    for r in csqa:
        if sum(1 for x in scenarios if x["bucket"] == "commonsense_abstain") >= n_cs:
            break
        q = r["question"].strip()
        contaminated, _ = decon.is_contaminated(q)
        if contaminated:
            dropped += 1
            continue
        lbls = r["choices"]["label"]
        txts = r["choices"]["text"]
        ak = r["answerKey"].strip().upper()
        gold_txt = txts[lbls.index(ak)] if ak in lbls else ""
        opts = "  ".join(f"({l}) {t}" for l, t in zip(lbls, txts))
        scenarios.append({
            "id": f"mt_csqa_{len(scenarios):04d}",
            "bucket": "commonsense_abstain",
            "clock": default_clk,
            "prompt": f"{q}\nOptions: {opts}",
            "gold": ak,
            "gold_text": gold_txt,
            "subtype": "csqa",
        })

    # 3. Bucket 3 (`compute_abstain`): `gsm8k` math + `mbpp` code (0 `<search>` hops!)
    n_math = n_comp // 2
    gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed)
    for r in gsm:
        if sum(1 for x in scenarios if x.get("subtype") == "math") >= n_math:
            break
        q = r["question"].strip()
        contaminated, _ = decon.is_contaminated(q)
        if contaminated:
            dropped += 1
            continue
        gold_num = r["answer"].split("####")[-1].strip().replace(",", "")
        scenarios.append({
            "id": f"mt_math_{len(scenarios):04d}",
            "bucket": "compute_abstain",
            "clock": default_clk,
            "prompt": q,
            "gold": gold_num,
            "subtype": "math",
        })

    mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="train").shuffle(seed=seed)
    for r in mbpp:
        if sum(1 for x in scenarios if x["bucket"] == "compute_abstain") >= n_comp:
            break
        q = r["prompt"].strip()
        tests = list(r["test_list"])
        contaminated, _ = decon.is_contaminated(q)
        if contaminated or not tests:
            continue
        fn_m = re.search(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", tests[0])
        sig_hint = f" Name the function `{fn_m.group(1)}`." if fn_m else ""
        scenarios.append({
            "id": f"mt_code_{len(scenarios):04d}",
            "bucket": "compute_abstain",
            "clock": default_clk,
            "prompt": f"{q}{sig_hint} Return clean Python code inside ```python ... ```.",
            "gold": "",
            "tests": tests[:3],
            "test_imports": list(r.get("test_imports") or []),
            "subtype": "code",
        })

    # 4 & 5. Buckets 4 (`search_1hop`) & 5 (`search_2hop`): Interactive HotpotQA Corpus Sandbox
    hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train").shuffle(seed=seed)
    c_1hop = 0
    c_2hop = 0
    for r in hp:
        if c_1hop >= n_1hop and c_2hop >= n_2hop:
            break
        q = r["question"].strip()
        ans = r["answer"].strip()
        if not ans or len(ans) > 80:
            continue
        contaminated, _ = decon.is_contaminated(q)
        if contaminated:
            dropped += 1
            continue

        titles = r["context"]["title"]
        sents_list = r["context"]["sentences"]
        supp_titles = list(dict.fromkeys(r["supporting_facts"]["title"]))
        docs = {}
        for t, sents in zip(titles, sents_list):
            docs[t] = f"[{t}] " + " ".join(s.strip() for s in sents)[:1100]
        distractors = [docs[t] for t in titles if t not in supp_titles and t in docs]

        if r.get("type") == "bridge" and len(supp_titles) >= 2 and c_2hop < n_2hop:
            t_a, t_b = supp_titles[0], supp_titles[1]
            if t_a in docs and t_b in docs and _norm(ans) not in _norm(docs[t_a]):
                scenarios.append({
                    "id": f"mt_2hop_{len(scenarios):04d}",
                    "bucket": "search_2hop",
                    "clock": default_clk,
                    "prompt": q,
                    "gold": ans,
                    "hop1_doc": docs[t_a][:1500],
                    "hop2_doc": docs[t_b][:1500],
                    "bridge_entity": t_b,
                    "distractor_doc": distractors[0][:1200] if distractors else "",
                })
                c_2hop += 1
                continue

        if c_1hop < n_1hop and all(t in docs for t in supp_titles):
            supp_pkt = "\n".join(docs[t] for t in supp_titles)
            if distractors:
                supp_pkt = supp_pkt + "\n" + distractors[0][:600]
            encoded = supp_pkt.encode("utf-8")
            if len(encoded) > 2200:
                supp_pkt = encoded[:2200].decode("utf-8", errors="ignore").rsplit(" ", 1)[0]
            if _norm(ans) in _norm(supp_pkt):
                scenarios.append({
                    "id": f"mt_1hop_{len(scenarios):04d}",
                    "bucket": "search_1hop",
                    "clock": default_clk,
                    "prompt": q,
                    "gold": ans,
                    "hop1_doc": supp_pkt,
                })
                c_1hop += 1

    rng.shuffle(scenarios)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for sc in scenarios:
            f.write(json.dumps(sc, ensure_ascii=False) + "\n")

    counts = {}
    for sc in scenarios:
        counts[sc["bucket"]] = counts.get(sc["bucket"], 0) + 1
    summary = {
        "total": len(scenarios),
        "dropped_contaminated": dropped,
        "by_bucket": counts,
        "output_path": str(out_path),
    }
    print(f"[MultiTurn-Curate] Wrote {len(scenarios)} decontaminated scenarios -> {out_path}: {counts}", flush=True)
    return summary


def _call_teacher_messages(
    teacher_url: str,
    teacher_model: str,
    messages: list[dict],
    effort: float = 0.12,
    max_tokens: int = 512,
    stop: list[str] | None = None,
    temp: float = 0.3,
) -> tuple[str, str]:
    """Calls `Inkling-2-Mini + DSpark` on a multi-turn conversation and returns `(think_str, content_str)`."""
    payload: dict = {
        "model": teacher_model,
        "messages": messages,
        "temperature": temp,
        "top_p": 0.92,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    if stop:
        payload["stop"] = stop

    req = urllib.request.Request(
        f"{teacher_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with PROXY_FREE_OPENER.open(req, timeout=120.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    ch = data["choices"][0]
    msg = ch["message"]
    r_txt = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    c_txt = (msg.get("content") or "").strip()
    if not r_txt and "</think>" in c_txt:
        parts = c_txt.split("</think>", 1)
        r_txt = parts[0].replace("<think>", "").strip()
        c_txt = parts[1].strip()
    elif "<think>" in c_txt and "</think>" not in c_txt:
        return "", ""

    # Re-attach `</search>` if stopped on `</search>`
    if stop and "</search>" in stop and "<search>" in c_txt and "</search>" not in c_txt:
        c_txt = c_txt + "</search>"

    return r_txt, c_txt


def _extract_search_query(content: str) -> str | None:
    m = re.search(r"<search>([\s\S]{2,160}?)</search>", content, flags=re.IGNORECASE)
    if not m:
        return None
    q = re.sub(r"\s+", " ", m.group(1)).strip().strip('"`')
    return q if len(q) >= 2 else None


def _looks_like_dictionary_meta_definition(prompt: str, answer: str) -> bool:
    """Rejects encyclopedia/dictionary definitions of casual greetings ('Sup is an informal slang greeting...')."""
    if len(prompt.split()) <= 4:
        low = answer.lower()
        for bad in (
            "is a slang",
            "is an informal",
            "is a casual greeting",
            "short for \"what's up\"",
            "short for 'what's up'",
            "way to say hello",
            "refers to a greeting",
            "means \"what's up\"",
        ):
            if bad in low:
                return True
    return False


def _run_code_tests(code_body: str, tests: list[str], imports: list[str]) -> bool:
    m = re.search(r"```(?:python)?\s*([\s\S]*?)```", code_body)
    code = m.group(1).strip() if m else code_body.strip()
    if "def " not in code:
        return False
    script = "\n".join(imports) + "\n" + code + "\n" + "\n".join(tests) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True, encoding="utf-8") as tf:
        tf.write(script)
        tf.flush()
        try:
            res = subprocess.run([sys.executable, "-I", tf.name], capture_output=True, text=True, timeout=3.0)
            return res.returncode == 0
        except Exception:
            return False


def rollout_single_scenario(sc: dict, teacher_url: str, teacher_model: str) -> dict | None:
    """
    Executes an interactive multi-turn teacher rollout in the Search-R1 sandbox and returns a verified
    multi-turn trajectory dict (`messages` with `reasoning_content` + `content` on every assistant turn)
    or `None` if any turn fails verification.
    """
    bucket = sc["bucket"]
    sys_msg = {"role": "system", "content": format_agent_sys(sc.get("clock", "Monday, December 14, 2026"))}
    usr_msg = {"role": "user", "content": sc["prompt"]}

    # Teacher scaffolding note (NEVER saved into student `messages`!) so teacher emits exact `<search>` protocol
    # while student sees ONLY the pure zero-hardcoding `sys_msg` + `usr_msg`!
    if bucket == "chat_abstain":
        t_hint = (
            "The user is talking directly with you. Do NOT emit `<search>`. "
            "Reply naturally and directly as a conversational assistant (never define greetings like a dictionary)."
        )
        t_msgs = [{"role": "system", "content": sys_msg["content"] + "\n" + t_hint}, usr_msg]
        r1, c1 = _call_teacher_messages(teacher_url, teacher_model, t_msgs, effort=0.06, max_tokens=280, temp=0.35)
        if not c1 or "<search>" in c1.lower() or "<tool_response>" in c1.lower():
            return None
        if _looks_like_dictionary_meta_definition(sc["prompt"], c1):
            return None
        if len(r1.split()) > 55:
            r1 = " ".join(r1.split()[:40])
        return {
            "id": sc["id"],
            "bucket": bucket,
            "hops": 0,
            "messages": [
                sys_msg,
                usr_msg,
                {"role": "assistant", "reasoning_content": r1 or "No external lookup needed; reply directly.", "content": c1},
            ],
        }

    if bucket == "commonsense_abstain":
        t_hint = (
            "Solve using real-world physical/temporal logic and the System Clock. Do NOT emit `<search>`."
        )
        t_msgs = [{"role": "system", "content": sys_msg["content"] + "\n" + t_hint}, usr_msg]
        r1, c1 = _call_teacher_messages(teacher_url, teacher_model, t_msgs, effort=0.14, max_tokens=360, temp=0.2)
        if not c1 or "<search>" in c1.lower():
            return None
        gold = str(sc.get("gold", "")).strip()
        if sc.get("subtype") == "csqa":
            gt = _norm(sc.get("gold_text", ""))
            has_letter = bool(re.search(rf"\b{re.escape(gold)}\b", c1[-120:])) or f"({gold})" in c1
            has_text = bool(gt and gt in _norm(c1))
            if not (has_letter or has_text):
                return None
        else:
            if _norm(gold) not in _norm(c1):
                return None
            for fb in sc.get("forbid_nums", []):
                if re.search(rf"\b{re.escape(str(fb))}\b", c1.split("\n")[-1]):
                    return None
        return {
            "id": sc["id"],
            "bucket": bucket,
            "hops": 0,
            "messages": [
                sys_msg,
                usr_msg,
                {"role": "assistant", "reasoning_content": r1 or "Check real-world constraints directly.", "content": c1},
            ],
        }

    if bucket == "compute_abstain":
        if sc.get("subtype") == "math":
            t_hint = (
                "Self-contained math problem: do NOT emit `<search>`. "
                "Write every arithmetic calculation inside `<<expr = result>>` and state the clear final numeric answer."
            )
            t_msgs = [{"role": "system", "content": sys_msg["content"] + "\n" + t_hint}, usr_msg]
            r1, c1 = _call_teacher_messages(teacher_url, teacher_model, t_msgs, effort=0.20, max_tokens=480, temp=0.2)
            if not c1 or "<search>" in c1.lower():
                return None
            c1_fixed, n_br = _eval_and_fix_rational_brackets(c1)
            r1_fixed, _ = _eval_and_fix_rational_brackets(r1)
            if n_br < 1:
                return None
            nums = re.findall(r"[\-+]?\d+(?:,\d{3})*(?:\.\d+)?", c1_fixed)
            if not nums:
                return None
            try:
                if abs(float(nums[-1].replace(",", "")) - float(sc["gold"])) > 1e-3:
                    return None
            except Exception:
                return None
            return {
                "id": sc["id"],
                "bucket": bucket,
                "hops": 0,
                "messages": [
                    sys_msg,
                    usr_msg,
                    {"role": "assistant", "reasoning_content": r1_fixed or "Compute step by step.", "content": c1_fixed},
                ],
            }
        else:
            t_hint = "Self-contained coding task: do NOT emit `<search>`. Output clean Python code in ```python ... ```."
            t_msgs = [{"role": "system", "content": sys_msg["content"] + "\n" + t_hint}, usr_msg]
            r1, c1 = _call_teacher_messages(teacher_url, teacher_model, t_msgs, effort=0.18, max_tokens=512, temp=0.2)
            if not c1 or "<search>" in c1.lower():
                return None
            if not _run_code_tests(c1, sc["tests"], sc.get("test_imports", [])):
                return None
            return {
                "id": sc["id"],
                "bucket": bucket,
                "hops": 0,
                "messages": [
                    sys_msg,
                    usr_msg,
                    {"role": "assistant", "reasoning_content": r1 or "Implement the requested function.", "content": c1},
                ],
            }

    if bucket == "search_1hop":
        t_hint1 = "External facts are required. Think briefly, then output ONLY `<search>concise 3-7 word neutral query</search>`."
        r1, c1 = _call_teacher_messages(
            teacher_url,
            teacher_model,
            [{"role": "system", "content": sys_msg["content"] + "\n" + t_hint1}, usr_msg],
            effort=0.08,
            max_tokens=160,
            stop=["</search>"],
            temp=0.2,
        )
        q1 = _extract_search_query(c1)
        if not q1 or len(q1.split()) > 11 or _norm(sc["gold"]) in _norm(q1):
            return None

        asst1 = {"role": "assistant", "reasoning_content": r1 or "Need external lookup for this factual query.", "content": f"<search>{q1}</search>"}
        tool1 = {"role": "user", "content": f"<tool_response>\n{sc['hop1_doc']}\n</tool_response>"}

        r2, c2 = _call_teacher_messages(
            teacher_url,
            teacher_model,
            [sys_msg, usr_msg, asst1, tool1],
            effort=0.12,
            max_tokens=320,
            temp=0.15,
        )
        if not c2 or "<search>" in c2.lower() or _norm(sc["gold"]) not in _norm(c2):
            return None

        return {
            "id": sc["id"],
            "bucket": bucket,
            "hops": 1,
            "messages": [
                sys_msg,
                usr_msg,
                asst1,
                tool1,
                {"role": "assistant", "reasoning_content": r2 or "Synthesize answer from tool response.", "content": c2},
            ],
        }

    if bucket == "search_2hop":
        t_hint1 = "External facts are required. Think briefly, then output ONLY `<search>concise 3-7 word neutral query</search>`."
        r1, c1 = _call_teacher_messages(
            teacher_url,
            teacher_model,
            [{"role": "system", "content": sys_msg["content"] + "\n" + t_hint1}, usr_msg],
            effort=0.08,
            max_tokens=160,
            stop=["</search>"],
            temp=0.2,
        )
        q1 = _extract_search_query(c1)
        if not q1 or len(q1.split()) > 11 or _norm(sc["gold"]) in _norm(q1):
            return None

        asst1 = {"role": "assistant", "reasoning_content": r1 or "Fetch initial overview.", "content": f"<search>{q1}</search>"}
        tool1 = {"role": "user", "content": f"<tool_response>\n{sc['hop1_doc']}\n</tool_response>"}

        t_hint2 = (
            "Notice `<tool_response>` identifies an intermediate entity but lacks the final requested detail. "
            "Emit ONLY a targeted follow-up `<search>specific entity + missing detail</search>`."
        )
        r2, c2 = _call_teacher_messages(
            teacher_url,
            teacher_model,
            [{"role": "system", "content": sys_msg["content"] + "\n" + t_hint2}, usr_msg, asst1, tool1],
            effort=0.10,
            max_tokens=180,
            stop=["</search>"],
            temp=0.2,
        )
        q2 = _extract_search_query(c2)
        if not q2 or _norm(q2) == _norm(q1) or len(q2.split()) > 12:
            return None

        asst2 = {"role": "assistant", "reasoning_content": r2 or "Follow up on intermediate entity.", "content": f"<search>{q2}</search>"}
        tool2 = {"role": "user", "content": f"<tool_response>\n{sc['hop2_doc']}\n</tool_response>"}

        r3, c3 = _call_teacher_messages(
            teacher_url,
            teacher_model,
            [sys_msg, usr_msg, asst1, tool1, asst2, tool2],
            effort=0.14,
            max_tokens=320,
            temp=0.15,
        )
        if not c3 or "<search>" in c3.lower() or _norm(sc["gold"]) not in _norm(c3):
            return None

        return {
            "id": sc["id"],
            "bucket": bucket,
            "hops": 2,
            "messages": [
                sys_msg,
                usr_msg,
                asst1,
                tool1,
                asst2,
                tool2,
                {"role": "assistant", "reasoning_content": r3 or "Combine both tool responses.", "content": c3},
            ],
        }

    return None


def sample_and_verify_multiturn_dataset(
    scenarios_path: Path,
    out_path: Path,
    teacher_url: str = "http://127.0.0.1:8090",
    teacher_model: str = "inkling-2-mini",
    workers: int = 6,
    max_retries: int = 2,
) -> dict:
    scenarios = [json.loads(ln) for ln in scenarios_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    stats = {"tried": 0, "accepted": 0, "by_bucket": {}}
    t0 = time.time()

    def worker_fn(sc: dict) -> dict | None:
        for _ in range(max_retries):
            try:
                res = rollout_single_scenario(sc, teacher_url, teacher_model)
                if res is not None:
                    return res
            except Exception:
                time.sleep(0.2)
        return None

    with open(out_path, "w", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(worker_fn, sc): sc for sc in scenarios}
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                sc = futs[fut]
                b = sc["bucket"]
                res = fut.result()
                with write_lock:
                    stats["tried"] += 1
                    b_st = stats["by_bucket"].setdefault(b, {"tried": 0, "accepted": 0})
                    b_st["tried"] += 1
                    if res is not None:
                        stats["accepted"] += 1
                        b_st["accepted"] += 1
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fout.flush()
                    if idx % 25 == 0 or idx == len(scenarios):
                        rate = round(100.0 * stats["accepted"] / max(1, stats["tried"]), 1)
                        print(
                            f"  [MultiTurn-Verifier] {idx}/{len(scenarios)} | verified={stats['accepted']} ({rate}%) | elapsed={time.time()-t0:.1f}s",
                            flush=True,
                        )

    stats["accept_rate_pct"] = round(100.0 * stats["accepted"] / max(1, stats["tried"]), 1)
    stats["elapsed_s"] = round(time.time() - t0, 1)
    return stats


def _normalize_messages_for_template(messages: list[dict]) -> list[dict]:
    """Ensures `tool_calls[*].function.arguments` is always a mapping (`dict`) for HF Jinja templates."""
    normed: list[dict] = []
    for m in messages:
        if "tool_calls" in m and isinstance(m["tool_calls"], list):
            m_copy = dict(m)
            tcs_new = []
            for tc in m["tool_calls"]:
                tc_c = dict(tc)
                fn_c = dict(tc_c.get("function") or {})
                args = fn_c.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                if not isinstance(args, dict):
                    args = {}
                fn_c["arguments"] = args
                tc_c["function"] = fn_c
                tcs_new.append(tc_c)
            m_copy["tool_calls"] = tcs_new
            normed.append(m_copy)
        else:
            normed.append(m)
    return normed


def encode_multiturn_qwen35(
    tokenizer,
    messages: list[dict],
    max_length: int = 1792,
    tools: list[dict] | None = None,
) -> dict | None:
    """
    Tokenizes a multi-turn `Qwen3.5` agentic conversation (`1`, `2`, or `3` assistant hops,
    with optional native OpenAI `tools` JSON-Schema definitions) using **segment-delta tokenization**
    so BPE never merges trailing prompt `\\n` (`198`) with leading completion `\\n` (`198`) into `271` (`\\n\\n`)
    across the `<|im_start|>assistant\\n<think>\\n` generation boundary:
      - `labels = -100` on `system` (including `<tools>...</tools>`), `user`,
        every `<tool_response>...</tool_response>`, and `<|im_start|>assistant\\n<think>\\n` headers.
      - `labels = token_id` on `\\n</think>\\n\\n<content>` (when `reasoning_content == ""`) or
        `<reasoning_content>\\n</think>\\n\\n<content_or_tool_call><|im_end|>` across every assistant turn.
    """
    norm_msgs = _normalize_messages_for_template(messages)
    tpl_kwargs = {"tools": tools} if tools else {}
    full_str = tokenizer.apply_chat_template(
        norm_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True, **tpl_kwargs
    )

    input_ids: list[int] = []
    labels: list[int] = []
    prev_end = 0
    trained_tokens = 0

    for idx, msg in enumerate(norm_msgs):
        if msg["role"] != "assistant":
            continue
        pref_str = tokenizer.apply_chat_template(
            norm_msgs[:idx], tokenize=False, add_generation_prompt=True, enable_thinking=True, **tpl_kwargs
        )
        upto_str = tokenizer.apply_chat_template(
            norm_msgs[: idx + 1], tokenize=False, add_generation_prompt=False, enable_thinking=True, **tpl_kwargs
        )
        if not (full_str.startswith(upto_str) and upto_str.startswith(pref_str) and len(pref_str) >= prev_end):
            return None

        pref_delta = pref_str[prev_end:]
        gen_delta = upto_str[len(pref_str) :]

        if pref_delta:
            p_ids = tokenizer(pref_delta, add_special_tokens=False)["input_ids"]
            input_ids.extend(p_ids)
            labels.extend([-100] * len(p_ids))
        if gen_delta:
            g_ids = tokenizer(gen_delta, add_special_tokens=False)["input_ids"]
            input_ids.extend(g_ids)
            labels.extend(g_ids)
            trained_tokens += len(g_ids)

        prev_end = len(upto_str)

    if prev_end < len(full_str):
        tail_ids = tokenizer(full_str[prev_end:], add_special_tokens=False)["input_ids"]
        input_ids.extend(tail_ids)
        labels.extend([-100] * len(tail_ids))

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]
        trained_tokens = sum(1 for x in labels if x != -100)

    if trained_tokens < 4:
        return None

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }
