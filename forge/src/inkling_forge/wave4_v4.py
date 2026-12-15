"""
wave4_v4.py — Wave-4 Unified Native-Tools, Atomic Multi-Hop, Near-Miss Abstention & Verified Format Curation.

Addresses all Round-1 Adversarial Red-Team findings (`C1`-`C4`, `H1`, `H3`, `L2`):
  1. `native_search_*` (200):
     - Strips sentence-initial Wh-words BEFORE capitalization checks and maps Wikidata property phrases
       (`located in the administrative territorial entity` -> `location`, etc.) so 100% of search queries
       are clean 2-5 word atomic Wikipedia queries.
     - Builds `native_search_calc` (20) exclusively from lead-sentence `<Title> ... was founded/born/built/
       established/opened in <YYYY>` entity facts and natural human phrasing.
     - Uses natural, varied 1-sentence synthesis answers rather than robotic 1-word fragments.
  2. `native_agent_abstain` (70):
     - Greetings, clock-state, commonsense invariance, and general explanations with `tools=MGPU_NATIVE_TOOLS`
       active and `0` tool calls (`reasoning_content=""` adaptive empty-think fast path).
  3. `fc_call` (140) & `fc_abstain` (140) — 1:1 Balanced Contrastive Function Calling (`APIGen`, `CC-BY-4.0`):
     - Filters out any `w3_fc_*` traces with teacher meta-babble (`"in this environment"`, `"the prompt shows"`).
     - Matches near-miss tools by **non-CRUD domain-noun overlap** (never colliding on generic `get_*`/`search_*`).
     - Aligns 100% with `Qwen3.5`'s tool preamble (*answer naturally without lecturing about function calls*):
       (a) 55 domain-matched general/conceptual questions answered directly from knowledge (`0` tool calls),
       (b) 45 real `APIGen` queries with a required literal argument redacted where the assistant naturally
           asks for the missing detail without snake_case schema dumps, and
       (c) 40 verified cross-domain irrelevance abstentions with varied natural prose.
  4. `ifeval_format_replay` (180 SFT + 35 GRPO RLVR):
     - Deterministically parses explicit formatting constraints from `Tulu-3 IF` (`ODC-BY`) into official
       `ifeval_verifier.py` `(instruction_id_list, kwargs)` and **hard-rejects any pair that does not pass
       100% strict `grade_ifeval_item` verification** (`0%` broken target rate), plus exports 35 verified
       RLVR scenarios for Stage-2 GRPO.
  5. `gsm8k_math_replay` (120):
     - Uses unified `format_native_agent_sys()` (zero legacy `<search>` XML conflict), clean readable
       arithmetic lines ending in `#### <final_number>`, `reasoning_content=""` adaptive fast path, and
       strict 13-gram & 8-gram decontamination against all 1,319 `GSM8K` test prompts.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from .bench_2g import eval_rational_and_grade_gsm8k
from .bench_industry import (
    MGPU_NATIVE_TOOLS,
    _eval_rechen_expr_str,
    format_native_agent_sys,
)
from .decontaminate import Decontaminator
from .ifeval_verifier import grade_ifeval_item
from .multiturn import (
    HELDOUT_EVAL_STRINGS,
    _generate_parametric_invariance_scenarios,
    _looks_like_dictionary_meta_definition,
    _norm,
)
from .wave3_fc import apigen_tool_to_oai, verify_apigen_ast


def build_strict_v4_decontaminator(repo_root: Path) -> tuple[Decontaminator, Decontaminator]:
    dec13 = Decontaminator(ngram_size=13)
    dec8 = Decontaminator(ngram_size=8)

    for dec in (dec13, dec8):
        dec.load_repo_eval_sets(repo_root)
        dec.add_test_texts(HELDOUT_EVAL_STRINGS)

    bamb_q = [r["Question"] for r in load_dataset("chiayewken/bamboogle", split="test")]
    frames_q = [r["Prompt"] for r in load_dataset("google/frames-benchmark", split="test")]
    ifeval_q = [r["prompt"] for r in load_dataset("google/IFEval", split="train")]
    gsm_test_q = [r["question"] for r in load_dataset("openai/gsm8k", "main", split="test")]

    bfcl_q: list[str] = []
    for fn in ("BFCL_v3_irrelevance.json", "BFCL_v3_live_simple.json", "BFCL_v3_simple.json"):
        p = hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", fn, repo_type="dataset")
        bfcl_q.extend(json.loads(l)["question"][0][0]["content"] for l in open(p, encoding="utf-8") if l.strip())

    for pool in (bamb_q, frames_q, ifeval_q, gsm_test_q, bfcl_q):
        dec13.add_test_texts(pool)
        dec8.add_test_texts(pool)

    return dec13, dec8


def _is_clean(text: str, dec13: Decontaminator, dec8: Decontaminator, strict_8gram: bool = True) -> bool:
    if dec13.is_contaminated(text)[0]:
        return False
    if strict_8gram and dec8.is_contaminated(text)[0]:
        return False
    return True


_SUBQ_STOP = {
    "who", "what", "when", "where", "which", "whom", "whose", "why", "how",
    "was", "were", "is", "are", "did", "does", "do", "the", "a", "an", "of",
    "in", "on", "at", "to", "for", "with", "by", "from", "that", "this", "it",
    "has", "have", "had", "be", "been", "you", "if", "your", "there", "many",
    "much", "took", "take", "part", "became", "used", "called", "known", "as",
}

_WIKIDATA_PROP_MAP = [
    ("located in the administrative territorial entity", "location"),
    ("administrative territorial entity", "location"),
    ("located in or next to body of water", "body of water"),
    ("country of citizenship", "nationality"),
    ("place of birth", "birthplace"),
    ("place of death", "death place"),
    ("date of birth", "born"),
    ("date of death", "died"),
    ("educated at", "education"),
    ("cast member", "cast"),
    ("performer", "artist"),
    ("record label", "label"),
    ("headquarters location", "headquarters"),
    ("parent organization", "parent company"),
    ("owned by", "owner"),
    ("notable work", "works"),
    ("spouse", "spouse"),
    ("inception", "founded"),
    ("publication date", "published"),
]


def _clean_atomic_query(subq: str, prev_answers: list[str]) -> str:
    """
    Converts a MuSiQue sub-question into a clean 2-5 word atomic Wikipedia search query:
      - Substitutes `#1`, `#2` with intermediate answers.
      - Maps Wikidata relation jargon (`located in the administrative territorial entity` -> `location`).
      - Strips Wh-interrogatives & stopwords BEFORE checking capitalization.
    """
    q = subq
    for idx, ans in enumerate(prev_answers, 1):
        q = q.replace(f"#{idx}", ans)
    q = q.replace(">>", " ")
    q_low = q.lower()
    for pat, rep in _WIKIDATA_PROP_MAP:
        if pat in q_low:
            q = re.sub(re.escape(pat), rep, q, flags=re.IGNORECASE)
            q_low = q.lower()
    q = re.sub(r"'s\b", "", q)
    q = re.sub(r"[\?\!\.\,\;\:\"\(\)\[\]]+", " ", q)
    words = [w for w in q.split() if w]
    kept: list[str] = []
    for w in words:
        wl = w.lower()
        if wl in _SUBQ_STOP:
            continue
        if len(w) >= 2 or any(ch.isdigit() for ch in w):
            kept.append(w)
    if len(kept) < 2:
        kept = [w for w in words if w.lower() not in {"who", "what", "when", "where", "which", "how", "?"}][:5]
    return " ".join(kept[:5]).strip()


def _format_wiki_packet(para: dict[str, Any], distractors: list[dict[str, Any]], max_bytes: int = 2200) -> str:
    title = str(para.get("title") or "Article").strip()
    body = str(para.get("paragraph_text") or "").strip()
    pkt = f"[Wikipedia: {title}]\n{body}"
    for d in distractors[:1]:
        dt = str(d.get("title") or "").strip()
        db = str(d.get("paragraph_text") or "").strip()[:480]
        if dt and db and dt != title:
            cand = pkt + f"\n\n[Wiki Hit #2: {dt}] {db}"
            if len(cand.encode("utf-8")) <= max_bytes:
                pkt = cand
    enc = pkt.encode("utf-8")
    if len(enc) > max_bytes:
        pkt = enc[:max_bytes].decode("utf-8", errors="ignore").rsplit(" ", 1)[0]
    return pkt


def _format_natural_qa_answer(question: str, gold: str, bridge: str | None, idx: int) -> str:
    """Produces natural, varied factual responses (mixing crisp spans and complete sentences) containing `gold`."""
    g = gold.strip().rstrip(".")
    style = idx % 4
    if style == 0:
        return f"{g}."
    if style == 1 and bridge:
        return f"Based on {bridge}, the answer is {g}."
    q_low = question.lower().strip()
    if q_low.startswith("when ") or "what year" in q_low:
        return f"It took place in {g}." if not g[0].isalpha() else f"It was {g}."
    if q_low.startswith("where "):
        return f"It is located in {g}."
    if q_low.startswith("who "):
        return f"That was {g}."
    return f"The answer is {g}."


def _strip_chatty_preamble(text: str) -> str:
    t = text.strip()
    t = re.sub(
        r"^(?:sure|certainly|of course|absolutely|here(?:'s| is))[^\n]{0,90}:\s*\n+",
        "",
        t,
        flags=re.IGNORECASE,
    ).strip()
    return t if t else text.strip()


def _has_meta_babble(text: str) -> bool:
    low = (text or "").lower()
    return any(
        bad in low
        for bad in (
            "in this environment",
            "the prompt shows",
            "assistant maybe",
            "let me check the system prompt",
            "as an ai language model",
            "i'll check what the available",
            "i\u2019ll check what the available",
            "i will check what the available",
            "tool returns",
        )
    )


def _build_musique_native_trajectories(
    dec13: Decontaminator,
    dec8: Decontaminator,
    rng: random.Random,
    n_1hop: int = 55,
    n_2hop: int = 100,
    n_3hop: int = 25,
    n_calc_2hop: int = 20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ds = load_dataset("dgslibisey/MuSiQue", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    sys_msg = {"role": "system", "content": format_native_agent_sys()}
    trajs: list[dict[str, Any]] = []
    grpo_scs: list[dict[str, Any]] = []

    c1, c2, c3 = 0, 0, 0
    lead_year_entities: list[tuple[str, str, int, dict[str, Any]]] = []
    seen_year_titles: set[str] = set()

    for i in idxs:
        if c1 >= n_1hop and c2 >= n_2hop and c3 >= n_3hop and len(lead_year_entities) >= n_calc_2hop * 4:
            break
        row = ds[i]
        if not row.get("answerable", True):
            continue
        q_main = str(row.get("question") or "").strip()
        ans_main = str(row.get("answer") or "").strip()
        decomp = row.get("question_decomposition") or []
        paras = row.get("paragraphs") or []
        if not q_main or not ans_main or len(ans_main) > 75 or not decomp or not paras:
            continue
        if not _is_clean(q_main, dec13, dec8, strict_8gram=True):
            continue

        supp_indices = [step.get("paragraph_support_idx") for step in decomp]
        if any(idx is None or not isinstance(idx, int) or idx < 0 or idx >= len(paras) for idx in supp_indices):
            continue
        distractors = [p for j, p in enumerate(paras) if j not in set(supp_indices)]

        # Harvest lead-sentence entity years ONLY when the paragraph's opening sentence explicitly begins with
        # `<Title>` and states `<Title> ... was founded/established/born/opened/built in <YYYY>`!
        if len(lead_year_entities) < n_calc_2hop * 4:
            for p_obj in paras[:5]:
                p_title = str(p_obj.get("title") or "").strip()
                p_txt = str(p_obj.get("paragraph_text") or "").strip()
                if (
                    not p_title
                    or p_title.lower() in seen_year_titles
                    or not (1 <= len(p_title.split()) <= 4)
                    or "(" in p_title
                    or not p_title[0].isupper()
                ):
                    continue
                first_sent = p_txt.split(". ")[0][:200]
                if not first_sent.lower().startswith(p_title.lower()):
                    continue
                m_yr = re.search(
                    r"\bwas\s+(founded|established|born|opened|built)\s+in\s+(1[7-9]\d{2}|20[0-2]\d)\b",
                    first_sent,
                    flags=re.IGNORECASE,
                )
                if m_yr:
                    seen_year_titles.add(p_title.lower())
                    lead_year_entities.append((p_title, m_yr.group(1).lower(), int(m_yr.group(2)), p_obj))
                    break

        # 1. 1-hop atomic `web_search`
        if c1 < n_1hop and len(decomp) >= 2:
            st0 = decomp[0]
            sq0_raw = str(st0.get("question") or "").strip()
            sa0 = str(st0.get("answer") or "").strip()
            p0 = paras[st0["paragraph_support_idx"]]
            if ">>" not in sq0_raw and "#" not in sq0_raw and "?" in sq0_raw and 2 <= len(sa0) <= 50:
                if _is_clean(sq0_raw, dec13, dec8, strict_8gram=True) and _norm(sa0) in _norm(
                    str(p0.get("paragraph_text") or "")
                ):
                    q_atom = _clean_atomic_query(sq0_raw, [])
                    if 2 <= len(q_atom.split()) <= 5:
                        pkt0 = _format_wiki_packet(p0, distractors)
                        ans_1 = _format_natural_qa_answer(sq0_raw, sa0, None, c1)
                        tc0 = {
                            "id": "call_s1",
                            "type": "function",
                            "function": {"name": "web_search", "arguments": {"query": q_atom}},
                        }
                        msgs_1 = [
                            sys_msg,
                            {"role": "user", "content": sq0_raw},
                            {
                                "role": "assistant",
                                "reasoning_content": f"Search `{q_atom}` to verify the fact.",
                                "content": "",
                                "tool_calls": [tc0],
                            },
                            {"role": "tool", "tool_call_id": "call_s1", "name": "web_search", "content": pkt0},
                            {
                                "role": "assistant",
                                "reasoning_content": f"The retrieved article gives {sa0}.",
                                "content": ans_1,
                            },
                        ]
                        trajs.append({
                            "id": f"v4_search_1hop_{c1:04d}",
                            "bucket": "native_search_1hop",
                            "tools": MGPU_NATIVE_TOOLS,
                            "messages": msgs_1,
                        })
                        if len([x for x in grpo_scs if x["bucket"] == "native_search_1hop"]) < 25:
                            grpo_scs.append({
                                "id": f"v4_rl_1hop_{c1:04d}",
                                "bucket": "native_search_1hop",
                                "prompt": sq0_raw,
                                "gold": sa0,
                                "hop_docs": [pkt0],
                                "tools": MGPU_NATIVE_TOOLS,
                            })
                        c1 += 1
                        continue

        # 2. 2-hop atomic `web_search`
        if len(decomp) == 2 and c2 < n_2hop:
            st0, st1 = decomp[0], decomp[1]
            a0 = str(st0.get("answer") or "").strip()
            p0 = paras[st0["paragraph_support_idx"]]
            p1 = paras[st1["paragraph_support_idx"]]
            if not a0 or _norm(ans_main) in _norm(str(p0.get("paragraph_text") or "")):
                continue
            if _norm(a0) not in _norm(str(p0.get("paragraph_text") or "")) or _norm(ans_main) not in _norm(
                str(p1.get("paragraph_text") or "")
            ):
                continue
            q1 = _clean_atomic_query(str(st0.get("question") or ""), [])
            q2 = _clean_atomic_query(str(st1.get("question") or ""), [a0])
            if not (2 <= len(q1.split()) <= 5 and 2 <= len(q2.split()) <= 5) or _norm(q1) == _norm(q2):
                continue
            if _norm(a0) in _norm(q1) or _norm(ans_main) in _norm(q1):
                continue

            pkt0 = _format_wiki_packet(p0, distractors)
            pkt1 = _format_wiki_packet(p1, distractors[1:])
            ans_2 = _format_natural_qa_answer(q_main, ans_main, a0, c2)
            tc1 = {"id": "call_h1", "type": "function", "function": {"name": "web_search", "arguments": {"query": q1}}}
            tc2 = {"id": "call_h2", "type": "function", "function": {"name": "web_search", "arguments": {"query": q2}}}
            msgs_2 = [
                sys_msg,
                {"role": "user", "content": q_main},
                {
                    "role": "assistant",
                    "reasoning_content": f"Step 1: search `{q1}` to find the intermediate entity.",
                    "content": "",
                    "tool_calls": [tc1],
                },
                {"role": "tool", "tool_call_id": "call_h1", "name": "web_search", "content": pkt0},
                {
                    "role": "assistant",
                    "reasoning_content": f"Hop 1 identifies {a0}. Step 2: search `{q2}`.",
                    "content": "",
                    "tool_calls": [tc2],
                },
                {"role": "tool", "tool_call_id": "call_h2", "name": "web_search", "content": pkt1},
                {
                    "role": "assistant",
                    "reasoning_content": f"Hop 2 confirms {ans_main} for {a0}.",
                    "content": ans_2,
                },
            ]
            trajs.append({
                "id": f"v4_search_2hop_{c2:04d}",
                "bucket": "native_search_2hop",
                "tools": MGPU_NATIVE_TOOLS,
                "messages": msgs_2,
            })
            if len([x for x in grpo_scs if x["bucket"] == "native_search_2hop"]) < 40:
                grpo_scs.append({
                    "id": f"v4_rl_2hop_{c2:04d}",
                    "bucket": "native_search_2hop",
                    "prompt": q_main,
                    "gold": ans_main,
                    "bridge": a0,
                    "hop_docs": [pkt0, pkt1],
                    "tools": MGPU_NATIVE_TOOLS,
                })
            c2 += 1
            continue

        # 3. 3-hop atomic `web_search`
        if len(decomp) == 3 and c3 < n_3hop:
            st0, st1, st2 = decomp[0], decomp[1], decomp[2]
            a0 = str(st0.get("answer") or "").strip()
            a1 = str(st1.get("answer") or "").strip()
            p0 = paras[st0["paragraph_support_idx"]]
            p1 = paras[st1["paragraph_support_idx"]]
            p2 = paras[st2["paragraph_support_idx"]]
            if not a0 or not a1 or _norm(ans_main) not in _norm(str(p2.get("paragraph_text") or "")):
                continue
            q1 = _clean_atomic_query(str(st0.get("question") or ""), [])
            q2 = _clean_atomic_query(str(st1.get("question") or ""), [a0])
            q3 = _clean_atomic_query(str(st2.get("question") or ""), [a0, a1])
            if not all(2 <= len(qx.split()) <= 5 for qx in (q1, q2, q3)) or len({_norm(q1), _norm(q2), _norm(q3)}) < 3:
                continue
            pkt0 = _format_wiki_packet(p0, [], max_bytes=1600)
            pkt1 = _format_wiki_packet(p1, [], max_bytes=1600)
            pkt2 = _format_wiki_packet(p2, [], max_bytes=1600)
            ans_3 = _format_natural_qa_answer(q_main, ans_main, a1, c3)
            msgs_3 = [
                sys_msg,
                {"role": "user", "content": q_main},
                {
                    "role": "assistant",
                    "reasoning_content": f"Step 1: search `{q1}`.",
                    "content": "",
                    "tool_calls": [{"id": "call_h1", "type": "function", "function": {"name": "web_search", "arguments": {"query": q1}}}],
                },
                {"role": "tool", "tool_call_id": "call_h1", "name": "web_search", "content": pkt0},
                {
                    "role": "assistant",
                    "reasoning_content": f"Hop 1 gives {a0}. Step 2: search `{q2}`.",
                    "content": "",
                    "tool_calls": [{"id": "call_h2", "type": "function", "function": {"name": "web_search", "arguments": {"query": q2}}}],
                },
                {"role": "tool", "tool_call_id": "call_h2", "name": "web_search", "content": pkt1},
                {
                    "role": "assistant",
                    "reasoning_content": f"Hop 2 gives {a1}. Step 3: search `{q3}`.",
                    "content": "",
                    "tool_calls": [{"id": "call_h3", "type": "function", "function": {"name": "web_search", "arguments": {"query": q3}}}],
                },
                {"role": "tool", "tool_call_id": "call_h3", "name": "web_search", "content": pkt2},
                {
                    "role": "assistant",
                    "reasoning_content": f"Hop 3 confirms {ans_main}.",
                    "content": ans_3,
                },
            ]
            trajs.append({
                "id": f"v4_search_3hop_{c3:04d}",
                "bucket": "native_search_3hop",
                "tools": MGPU_NATIVE_TOOLS,
                "messages": msgs_3,
            })
            c3 += 1

    # 4. 2-hop `web_search` + `calc` from verified lead-sentence entity years
    cc = 0
    for k in range(0, len(lead_year_entities) - 1, 2):
        if cc >= n_calc_2hop:
            break
        t_a, vb_a, yr_a, p_a = lead_year_entities[k]
        t_b, vb_b, yr_b, p_b = lead_year_entities[k + 1]
        diff = abs(yr_a - yr_b)
        expr = f"{max(yr_a, yr_b)} - {min(yr_a, yr_b)}"
        assert _eval_rechen_expr_str(expr) == str(diff)
        q_a = f"{t_a} {vb_a}"
        q_b = f"{t_b} {vb_b}"
        prompt_num = f"How many years elapsed between when {t_a} was {vb_a} and when {t_b} was {vb_b}?"
        if not _is_clean(prompt_num, dec13, dec8, strict_8gram=True):
            continue
        pkt_a = _format_wiki_packet(p_a, [], max_bytes=1600)
        pkt_b = _format_wiki_packet(p_b, [], max_bytes=1600)
        msgs_c = [
            sys_msg,
            {"role": "user", "content": prompt_num},
            {
                "role": "assistant",
                "reasoning_content": f"Look up when {t_a} was {vb_a}.",
                "content": "",
                "tool_calls": [{"id": "call_s1", "type": "function", "function": {"name": "web_search", "arguments": {"query": q_a}}}],
            },
            {"role": "tool", "tool_call_id": "call_s1", "name": "web_search", "content": pkt_a},
            {
                "role": "assistant",
                "reasoning_content": f"{t_a} was {vb_a} in {yr_a}. Now look up when {t_b} was {vb_b}.",
                "content": "",
                "tool_calls": [{"id": "call_s2", "type": "function", "function": {"name": "web_search", "arguments": {"query": q_b}}}],
            },
            {"role": "tool", "tool_call_id": "call_s2", "name": "web_search", "content": pkt_b},
            {
                "role": "assistant",
                "reasoning_content": f"{t_b} was {vb_b} in {yr_b}. Use `calc` to compute `{expr}`.",
                "content": "",
                "tool_calls": [{"id": "call_c1", "type": "function", "function": {"name": "calc", "arguments": {"expression": expr}}}],
            },
            {"role": "tool", "tool_call_id": "call_c1", "name": "calc", "content": str(diff)},
            {
                "role": "assistant",
                "reasoning_content": f"The exact difference is {diff} years.",
                "content": f"{diff} years elapsed ({t_a} was {vb_a} in {yr_a}, and {t_b} was {vb_b} in {yr_b}).",
            },
        ]
        trajs.append({
            "id": f"v4_search_calc_{cc:04d}",
            "bucket": "native_search_calc",
            "tools": MGPU_NATIVE_TOOLS,
            "messages": msgs_c,
        })
        cc += 1

    return trajs, grpo_scs


def _build_native_agent_abstain(
    repo_root: Path,
    dec13: Decontaminator,
    dec8: Decontaminator,
    rng: random.Random,
    target_n: int = 70,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    trajs: list[dict[str, Any]] = []
    grpo_scs: list[dict[str, Any]] = []

    direct_pairs = [
        ("hey!", "Hey! What are we working on?"),
        ("hello", "Hello! How can I help?"),
        ("yo!", "Yo! What do you need?"),
        ("how's it going?", "Going well and ready to help. What's on your mind?"),
        ("good morning!", "Good morning! What can I help you tackle today?"),
        ("thanks a ton!", "Anytime! Let me know if you need anything else."),
        ("ping", "Pong. Ready when you are."),
        ("test 1 2 3", "Loud and clear. Go ahead."),
        ("you ready?", "Ready. Drop the question whenever you want."),
        ("cheers!", "Cheers! Happy to help anytime."),
    ]
    sys_default = {"role": "system", "content": format_native_agent_sys()}
    for idx, (p_txt, a_txt) in enumerate(direct_pairs):
        if not _is_clean(p_txt, dec13, dec8, strict_8gram=False):
            continue
        trajs.append({
            "id": f"v4_agent_greet_{idx:04d}",
            "bucket": "native_agent_abstain",
            "tools": MGPU_NATIVE_TOOLS,
            "messages": [
                sys_default,
                {"role": "user", "content": p_txt},
                {"role": "assistant", "reasoning_content": "", "content": a_txt},
            ],
        })
        grpo_scs.append({
            "id": f"v4_rl_greet_{idx:04d}",
            "bucket": "native_agent_abstain",
            "subtype": "chat",
            "prompt": p_txt,
            "gold": "",
            "tools": MGPU_NATIVE_TOOLS,
        })

    for item in _generate_parametric_invariance_scenarios(rng, 28):
        if len(trajs) >= 36:
            break
        if not _is_clean(item["prompt"], dec13, dec8, strict_8gram=True):
            continue
        sys_clk = {"role": "system", "content": format_native_agent_sys(item["clock"])}
        st = item["subtype"]
        gold = item["gold"]
        if st == "clock_state":
            rsn = ""
            ans = f"According to the system clock ({item['clock']}), it is {gold}."
        elif st == "parallel_invariance":
            rsn = f"Simultaneous parallel process: duration stays {gold}."
            ans = f"{gold} minutes." if "minutes" in item["prompt"] else f"{gold} hours."
        elif st == "set_complement":
            rsn = f"'All except/but {gold}' leaves {gold} remaining."
            ans = f"{gold} remain."
        else:
            rsn = f"Intervals between {gold}-minute endpoints equal count minus 1, giving {gold}."
            ans = f"{gold} minutes."
        trajs.append({
            "id": f"v4_agent_inv_{len(trajs):04d}",
            "bucket": "native_agent_abstain",
            "tools": MGPU_NATIVE_TOOLS,
            "messages": [
                sys_clk,
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "reasoning_content": rsn, "content": ans},
            ],
        })
        grpo_scs.append({
            "id": f"v4_rl_inv_{len(grpo_scs):04d}",
            "bucket": "native_agent_abstain",
            "subtype": st,
            "clock": item["clock"],
            "prompt": item["prompt"],
            "gold": gold,
            "forbid_nums": item.get("forbid_nums", []),
            "tools": MGPU_NATIVE_TOOLS,
        })

    w2_path = repo_root / "forge" / "data" / "wave2_multiturn_verified.jsonl"
    if w2_path.exists():
        w2_rows = [json.loads(l) for l in w2_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(w2_rows)
        for r in w2_rows:
            if len(trajs) >= target_n:
                break
            if r["bucket"] not in ("commonsense_abstain", "chat_abstain"):
                continue
            msgs = r["messages"]
            if len(msgs) != 3:
                continue
            u_txt = msgs[1]["content"].strip()
            a_txt = _strip_chatty_preamble(msgs[2]["content"])
            if not u_txt or not a_txt or _looks_like_dictionary_meta_definition(u_txt, a_txt) or _has_meta_babble(a_txt):
                continue
            a_txt = a_txt.replace("—", ", ")
            if not _is_clean(u_txt, dec13, dec8, strict_8gram=True):
                continue
            trajs.append({
                "id": f"v4_agent_abs_{len(trajs):04d}",
                "bucket": "native_agent_abstain",
                "tools": MGPU_NATIVE_TOOLS,
                "messages": [
                    sys_default,
                    {"role": "user", "content": u_txt},
                    {"role": "assistant", "reasoning_content": "", "content": a_txt},
                ],
            })

    return trajs, grpo_scs


_CRUD_VERBS = {
    "get", "fetch", "list", "search", "find", "create", "update", "delete", "remove",
    "calculate", "compute", "check", "is", "has", "can", "v1", "v2", "v3", "api",
    "post", "put", "set", "read", "write", "make", "run", "execute", "query", "lookup",
    "by", "for", "from", "with", "to", "in", "of", "the", "all", "new", "data", "info",
}


def _extract_domain_nouns(fn_name: str, desc: str) -> set[str]:
    raw_toks = re.findall(r"[a-z]{4,}", (fn_name.replace(".", "_") + " " + desc[:120]).lower())
    return {t for t in raw_toks if t not in _CRUD_VERBS}


_NATURAL_NO_LIVE_TOOL_REPLIES = [
    "I don't have access to a live endpoint for that specific lookup, so I can't pull real-time results for it directly.",
    "That specific data source isn't connected here, so I can't retrieve live records for your request.",
    "I can't run that particular query right now because no matching service is available for it.",
    "Live retrieval for that specific resource isn't available in my current setup.",
    "I don't have a way to query that external dataset or service directly from here.",
    "That exact operation isn't supported by the services currently available to me.",
    "I can't look up live figures or records for that specific request right now.",
    "Direct access to that specific lookup service isn't available here.",
]


def _build_balanced_fc_contrastive(
    repo_root: Path,
    dec13: Decontaminator,
    dec8: Decontaminator,
    rng: random.Random,
    n_call: int = 140,
    n_abstain: int = 140,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    calls_out: list[dict[str, Any]] = []
    abstains_out: list[dict[str, Any]] = []
    grpo_scs: list[dict[str, Any]] = []

    w3_path = repo_root / "forge" / "data" / "wave3_fc_verified.jsonl"
    w3_sc_path = repo_root / "forge" / "data" / "wave3_fc_scenarios.jsonl"
    w3_sc_by_id: dict[str, dict[str, Any]] = {}
    if w3_sc_path.exists():
        for ln in w3_sc_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                w3_sc_by_id[obj["id"]] = obj

    used_queries: set[str] = set()
    if w3_path.exists():
        for ln in w3_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            q_txt = r["messages"][0]["content"]
            asst_m = r["messages"][-1]
            if _has_meta_babble(asst_m.get("reasoning_content") or "") or _has_meta_babble(asst_m.get("content") or ""):
                continue
            if not _is_clean(q_txt, dec13, dec8, strict_8gram=True):
                continue
            used_queries.add(_norm(q_txt))
            if r["bucket"] == "fc_call" and len(calls_out) < n_call:
                calls_out.append(r)
                if r["id"] in w3_sc_by_id and len([x for x in grpo_scs if x["bucket"] == "fc_call"]) < 45:
                    grpo_scs.append(w3_sc_by_id[r["id"]])
            elif r["bucket"] == "fc_abstain" and len(abstains_out) < 42:
                r_copy = json.loads(json.dumps(r))
                r_copy["messages"][-1]["content"] = _strip_chatty_preamble(r_copy["messages"][-1]["content"]).replace("—", ", ")
                abstains_out.append(r_copy)
                if r["id"] in w3_sc_by_id and len([x for x in grpo_scs if x["bucket"] == "fc_abstain"]) < 20:
                    grpo_scs.append(w3_sc_by_id[r["id"]])

    ds = load_dataset("argilla/apigen-function-calling", split="train", streaming=True)
    pool: list[dict[str, Any]] = []
    tool_catalog: list[tuple[dict[str, Any], set[str]]] = []
    seen_fn: set[str] = set()

    for row in ds:
        q = str(row.get("query") or "").strip()
        if len(q) < 15 or len(q) > 480 or _norm(q) in used_queries:
            continue
        if not _is_clean(q, dec13, dec8, strict_8gram=True):
            continue
        try:
            raw_tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
            raw_ans = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
        except Exception:
            continue
        if not isinstance(raw_tools, list) or not raw_tools or not isinstance(raw_ans, list) or not raw_ans:
            continue
        if len(raw_tools) > 4 or len(raw_ans) > 2:
            continue
        oai_tools = [apigen_tool_to_oai(t) for t in raw_tools if isinstance(t, dict) and t.get("name")]
        if not oai_tools:
            continue
        tnames = {t["function"]["name"] for t in oai_tools}
        if not all(isinstance(a, dict) and a.get("name") in tnames for a in raw_ans):
            continue

        for t in oai_tools:
            fn_n = t["function"]["name"]
            if fn_n not in seen_fn:
                seen_fn.add(fn_n)
                nouns = _extract_domain_nouns(fn_n, t["function"].get("description") or "")
                if nouns:
                    tool_catalog.append((t, nouns))

        pool.append({"query": q, "oai_tools": oai_tools, "gold_answers": raw_ans})
        if len(pool) >= 1200:
            break

    rng.shuffle(pool)

    # Top up `fc_call` to 140
    for item in pool:
        if len(calls_out) >= n_call:
            break
        q_norm = _norm(item["query"])
        if q_norm in used_queries:
            continue
        parsed_gold = [{"name": a["name"], "arguments": a.get("arguments") or {}} for a in item["gold_answers"]]
        if not verify_apigen_ast(parsed_gold, item["gold_answers"], item["oai_tools"]):
            continue
        used_queries.add(q_norm)
        fn0 = parsed_gold[0]["name"]
        keys_str = ", ".join(parsed_gold[0]["arguments"].keys()) or "none"
        qwen_tcs = [
            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in parsed_gold
        ]
        calls_out.append({
            "id": f"v4_fc_call_{len(calls_out):04d}",
            "bucket": "fc_call",
            "tools": item["oai_tools"],
            "messages": [
                {"role": "user", "content": item["query"]},
                {
                    "role": "assistant",
                    "reasoning_content": f"`{fn0}` directly answers the request and required parameters ({keys_str}) are present.",
                    "content": "",
                    "tool_calls": qwen_tcs,
                },
            ],
        })

    # (a) ~50 General/conceptual knowledge questions paired with **domain-noun-matched** API tools
    # (obeys Qwen3.5 preamble: "answer the question like normal with your current knowledge and do not tell the user about function calls")
    oasst = load_dataset("OpenAssistant/oasst2", split="train")
    oa_by_id = {r["message_id"]: r for r in oasst if r.get("lang") == "en"}
    qa_pairs: list[tuple[str, str]] = []
    for r in oasst:
        if r.get("lang") == "en" and r.get("role") == "assistant" and r.get("parent_id") in oa_by_id:
            parent = oa_by_id[r["parent_id"]]
            if parent.get("role") == "prompter" and parent.get("parent_id") is None:
                q_t = (parent.get("text") or "").strip()
                a_t = _strip_chatty_preamble(r.get("text") or "")
                if 25 <= len(q_t) <= 300 and 60 <= len(a_t) <= 900 and "```" not in q_t:
                    qa_pairs.append((q_t, a_t))
    rng.shuffle(qa_pairs)

    target_after_general = min(n_abstain - 45, len(abstains_out) + 53)
    for q_t, a_t in qa_pairs:
        if len(abstains_out) >= target_after_general:
            break
        if _norm(q_t) in used_queries or not _is_clean(q_t, dec13, dec8, strict_8gram=True):
            continue
        q_nouns = _extract_domain_nouns("", q_t)
        if not q_nouns:
            continue
        # Find 1-2 API tools sharing at least one domain content noun with the user's conceptual question!
        matched_tools = [t for t, t_nouns in tool_catalog if len(q_nouns & t_nouns) >= 1]
        if not matched_tools:
            continue
        chosen_tools = rng.sample(matched_tools, min(len(matched_tools), rng.choice([1, 2])))
        used_queries.add(_norm(q_t))
        sc_obj = {
            "id": f"v4_fc_genknow_{len(abstains_out):04d}",
            "bucket": "fc_abstain",
            "prompt": q_t,
            "tools": chosen_tools,
            "gold_answers": [],
        }
        abstains_out.append({
            "id": sc_obj["id"],
            "bucket": "fc_abstain",
            "tools": chosen_tools,
            "messages": [
                {"role": "user", "content": q_t},
                {
                    "role": "assistant",
                    "reasoning_content": "The user is asking a general question that the provided functions do not answer; reply directly from knowledge.",
                    "content": a_t,
                },
            ],
        })
        if len([x for x in grpo_scs if x["bucket"] == "fc_abstain"]) < 42:
            grpo_scs.append(sc_obj)

    # (b) ~25 Single-tool `APIGen` queries with a prepositional required argument value redacted -> natural clarification ask
    target_after_redact = min(n_abstain - 20, len(abstains_out) + 25)
    for item in pool:
        if len(abstains_out) >= target_after_redact:
            break
        if len(item["gold_answers"]) != 1:
            continue
        q_orig = item["query"]
        g0 = item["gold_answers"][0]
        args0 = g0.get("arguments") or {}
        t0 = next((t for t in item["oai_tools"] if t["function"]["name"] == g0["name"]), item["oai_tools"][0])
        req_keys = (t0["function"].get("parameters") or {}).get("required") or []
        props = (t0["function"].get("parameters") or {}).get("properties") or {}
        redacted_q = None
        human_param = None
        for rk in req_keys:
            val = args0.get(rk)
            if val is None or isinstance(val, (bool, list, dict)):
                continue
            val_s = str(val).strip()
            if len(val_s) >= 2 and val_s in q_orig:
                m_r = re.search(rf"\b(?:for|of|at|in|on|from|to)\s+{re.escape(val_s)}\b", q_orig)
                if m_r:
                    cand_q = (q_orig[: m_r.start()] + q_orig[m_r.end() :]).strip()
                    cand_q = re.sub(r"\s{2,}", " ", cand_q)
                    if len(cand_q) >= 18:
                        redacted_q = cand_q
                        p_desc = str((props.get(rk) or {}).get("description") or "").strip().rstrip(".")
                        rk_clean = rk.replace("_", " ").strip()
                        if len(rk_clean) <= 2 and p_desc and len(p_desc) <= 60:
                            human_param = re.sub(r"^(?:the|a|an)\s+", "", p_desc.lower())
                        elif p_desc and len(p_desc) <= 50:
                            human_param = f"{rk_clean} ({p_desc.lower()})"
                        else:
                            human_param = rk_clean if len(rk_clean) > 2 else "missing input value"
                        break
        if not redacted_q or _norm(redacted_q) in used_queries or not _is_clean(redacted_q, dec13, dec8, strict_8gram=True):
            continue
        used_queries.add(_norm(redacted_q))
        ask_templates = [
            f"Could you share the specific {human_param} you want me to use for this?",
            f"To handle that accurately, please let me know which {human_param} you have in mind.",
            f"I'd be glad to help once you provide the {human_param}.",
            f"Which {human_param} should I use? That detail wasn't included in your request.",
        ]
        reply_txt = ask_templates[len(abstains_out) % len(ask_templates)]
        sc_obj = {
            "id": f"v4_fc_redact_{len(abstains_out):04d}",
            "bucket": "fc_abstain",
            "prompt": redacted_q,
            "tools": item["oai_tools"],
            "gold_answers": [],
        }
        abstains_out.append({
            "id": sc_obj["id"],
            "bucket": "fc_abstain",
            "tools": item["oai_tools"],
            "messages": [
                {"role": "user", "content": redacted_q},
                {
                    "role": "assistant",
                    "reasoning_content": f"A required input ({human_param}) is missing from the request; ask the user instead of guessing a placeholder.",
                    "content": reply_txt,
                },
            ],
        })
        if len([x for x in grpo_scs if x["bucket"] == "fc_abstain"]) < 52:
            grpo_scs.append(sc_obj)

    # (c) Remaining ~20: Domain-noun-matched wrong-operation LIVE external API requests (never refusing offline math/sorting!)
    live_cues = (
        "id", "weather", "forecast", "stock", "price", "ticker", "flight", "hotel", "news",
        "player", "game", "postcode", "zip", "spotify", "venue", "profile", "account", "order",
        "book", "movie", "channel", "video", "restaurant", "currency", "exchange", "league", "station",
    )
    offline_algo_cues = (
        "sort", "binary", "palindrome", "factorial", "fibonacci", "array", "substring",
        "prime", "gcd", "lcm", "matrix", "hypotenuse", "triangle", "derivative", "integral",
    )
    for item in pool:
        if len(abstains_out) >= n_abstain:
            break
        q_low = item["query"].lower()
        q_norm = _norm(item["query"])
        if q_norm in used_queries:
            continue
        if any(bad_w in q_low for bad_w in offline_algo_cues):
            continue
        if not any(re.search(rf"\b{re.escape(cw)}\b", q_low) for cw in live_cues):
            continue
        gold_names = {a["name"] for a in item["gold_answers"]}
        g_fn = item["oai_tools"][0]["function"]
        g_nouns = _extract_domain_nouns(g_fn["name"], g_fn.get("description") or "")
        if not g_nouns:
            continue
        same_domain_wrong = [
            t
            for t, t_nouns in tool_catalog
            if t["function"]["name"] not in gold_names
            and len(g_nouns & t_nouns) >= 1
            and _norm(t["function"]["name"].replace("_", " ")) not in q_norm
        ]
        if not same_domain_wrong:
            continue
        wrong_tools = rng.sample(same_domain_wrong, min(len(same_domain_wrong), rng.choice([1, 2])))
        used_queries.add(q_norm)
        reply_txt = _NATURAL_NO_LIVE_TOOL_REPLIES[len(abstains_out) % len(_NATURAL_NO_LIVE_TOOL_REPLIES)]
        sc_obj = {
            "id": f"v4_fc_nearmiss_{len(abstains_out):04d}",
            "bucket": "fc_abstain",
            "prompt": item["query"],
            "tools": wrong_tools,
            "gold_answers": [],
        }
        abstains_out.append({
            "id": sc_obj["id"],
            "bucket": "fc_abstain",
            "tools": wrong_tools,
            "messages": [
                {"role": "user", "content": item["query"]},
                {
                    "role": "assistant",
                    "reasoning_content": "The provided functions handle a different operation than requested; do not call them.",
                    "content": reply_txt,
                },
            ],
        })
        if len([x for x in grpo_scs if x["bucket"] == "fc_abstain"]) < 60:
            grpo_scs.append(sc_obj)

    return calls_out + abstains_out, grpo_scs


def _extract_verifiable_ifeval_spec(prompt_text: str) -> tuple[list[str], list[dict[str, Any]]] | None:
    """
    Deterministically extracts official `ifeval_verifier.py` `(instruction_id_list, kwargs)` from a
    constrained-formatting prompt and returns `None` if the prompt contains unparsed `exactly N` /
    custom separator rules that could silently disagree with our verifier (`C2` safeguard).
    """
    p = prompt_text
    pl = p.lower()
    inst_ids: list[str] = []
    kwargs_list: list[dict[str, Any]] = []

    # 1. Punctuation: no comma
    if re.search(r"\b(?:no commas?|without (?:using )?(?:any )?commas?|do not (?:use|include|contain) (?:any )?commas?|refrain from using commas?)\b", pl):
        inst_ids.append("punctuation:no_comma")
        kwargs_list.append({})

    # 2. Case constraints
    if re.search(r"\b(?:all lowercase|entirely in lowercase|only lowercase letters|in all lower case)\b", pl):
        inst_ids.append("change_case:english_lowercase")
        kwargs_list.append({})
    if re.search(r"\b(?:all capital letters|all uppercase|entirely in uppercase|in all caps)\b", pl):
        inst_ids.append("change_case:english_capital")
        kwargs_list.append({})

    # 3. JSON format
    if re.search(r"\b(?:entire (?:output|response)[^\n]{0,40}json|only valid json|in json format)\b", pl) and "json" in pl:
        inst_ids.append("detectable_format:json_format")
        kwargs_list.append({})

    # 4. Angular title `<<...>>`
    if "<<" in p and ">>" in p and "title" in pl:
        inst_ids.append("detectable_format:title")
        kwargs_list.append({})

    # 5. Double quotation wrap
    if re.search(r"wrap your entire response with double quotation marks", pl):
        inst_ids.append("startend:quotation")
        kwargs_list.append({})

    # 6. Postscript `P.S.` / `P.P.S.`
    if "p.p.s" in pl:
        inst_ids.append("detectable_content:postscript")
        kwargs_list.append({"postscript_marker": "P.P.S"})
    elif re.search(r"\bp\.s\.", pl):
        inst_ids.append("detectable_content:postscript")
        kwargs_list.append({"postscript_marker": "P.S."})

    # 7. Two responses separated by `******`
    if "******" in p:
        inst_ids.append("combination:two_responses")
        kwargs_list.append({})

    # 8. Paragraph separator `***`
    m_para_star = re.search(r"\b(\d+)\s+paragraphs?\b[^\n]{0,80}\*\*\*", pl)
    if m_para_star:
        inst_ids.append("length_constraints:number_paragraphs")
        kwargs_list.append({"num_paragraphs": int(m_para_star.group(1))})

    # 9. Word count constraints
    m_w = re.search(r"\b(at least|more than|less than|fewer than|under|no more than|exactly)\s+(\d+)\s+words?\b", pl)
    if m_w:
        rel_raw, n_w = m_w.group(1), int(m_w.group(2))
        if rel_raw in ("at least", "more than"):
            rel = "at least"
            val = n_w + 1 if rel_raw == "more than" else n_w
        elif rel_raw in ("less than", "fewer than", "under", "no more than"):
            rel = "less than"
            val = n_w + 1 if rel_raw == "no more than" else n_w
        else:
            rel = "equal"
            val = n_w
        inst_ids.append("length_constraints:number_words")
        kwargs_list.append({"relation": rel, "num_words": val})

    # 10. Sentence count constraints
    m_s = re.search(r"\b(at least|more than|less than|fewer than|no more than|exactly)\s+(\d+)\s+sentences?\b", pl)
    if m_s:
        rel_raw, n_s = m_s.group(1), int(m_s.group(2))
        if rel_raw in ("at least", "more than"):
            rel = "at least"
            val = n_s + 1 if rel_raw == "more than" else n_s
        elif rel_raw in ("less than", "fewer than", "no more than"):
            rel = "less than"
            val = n_s + 1 if rel_raw == "no more than" else n_s
        else:
            rel = "equal"
            val = n_s
        inst_ids.append("length_constraints:number_sentences")
        kwargs_list.append({"relation": rel, "num_sentences": val})

    # 11. Bullet count constraints
    m_b = re.search(r"\bexactly\s+(\d+)\s+bullet\s*(?:points?|items?|lists?)\b", pl)
    if m_b:
        inst_ids.append("detectable_format:number_bullet_lists")
        kwargs_list.append({"num_bullets": int(m_b.group(1))})

    # 12. Placeholders `[...]`
    m_ph = re.search(r"\bat least\s+(\d+)\s+placeholders?\b", pl)
    if m_ph:
        inst_ids.append("detectable_content:number_placeholders")
        kwargs_list.append({"num_placeholders": int(m_ph.group(1))})

    # 13. Forbidden / excluded quoted words
    m_excl = re.search(
        r"(?:excluding|without using|do not use|avoid using|forbidden)\s+(?:the\s+)?words?\s+([^\.\n]+)",
        p,
        flags=re.IGNORECASE,
    )
    if m_excl:
        quoted = [w.strip() for w in re.findall(r'"([^"\n]{2,30})"', m_excl.group(1)) if w.strip()]
        if quoted:
            inst_ids.append("keywords:forbidden_words")
            kwargs_list.append({"forbidden_words": quoted})

    # 14. Required / included quoted words
    m_incl = re.search(
        r"(?:include|must contain|incorporate)\s+(?:the\s+)?(?:keywords?|words?)\s+([^\.\n]+)",
        p,
        flags=re.IGNORECASE,
    )
    if m_incl:
        quoted = [w.strip() for w in re.findall(r'"([^"\n]{2,30})"', m_incl.group(1)) if w.strip()]
        if quoted:
            inst_ids.append("keywords:existence")
            kwargs_list.append({"keywords": quoted})

    if not inst_ids:
        return None

    # Safety guard against unparsed conflicting count/delimiter instructions in the prompt (`C2` audit):
    if "separated by ---" in pl:
        return None
    if re.search(r"\b\d+\s+paragraphs?\b", pl) and "length_constraints:number_paragraphs" not in inst_ids:
        return None
    if re.search(r"\b\d+\s+words?\b", pl) and "length_constraints:number_words" not in inst_ids:
        return None
    if re.search(r"\b\d+\s+sentences?\b", pl) and "length_constraints:number_sentences" not in inst_ids:
        return None
    if re.search(r"\b\d+\s+bullet", pl) and "detectable_format:number_bullet_lists" not in inst_ids:
        return None

    return inst_ids, kwargs_list


def _build_ifeval_format_replay(
    dec13: Decontaminator,
    dec8: Decontaminator,
    rng: random.Random,
    target_n: int = 180,
    rl_n: int = 35,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Filters `allenai/tulu-3-sft-personas-instruction-following` (`ODC-BY`) strictly to rows where
    `grade_ifeval_item(inst_ids, kwargs, a_txt)["prompt_strict"]` is **100% True**, guaranteeing
    `0%` broken formatting SFT targets (`C2` fix), and exports `rl_n` deterministic RLVR scenarios!
    """
    ds = load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    trajs: list[dict[str, Any]] = []
    grpo_scs: list[dict[str, Any]] = []
    cat_counts: Counter = Counter()

    for i in idxs:
        if len(trajs) >= target_n and len(grpo_scs) >= rl_n:
            break
        row = ds[i]
        msgs = row.get("messages") or []
        if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        u_txt = str(msgs[0].get("content") or "").strip()
        a_txt = str(msgs[1].get("content") or "").strip()
        if not u_txt or not a_txt or len(u_txt) > 1600 or len(a_txt) > 3600:
            continue
        if len(a_txt) < 35 and re.search(r"\b(?:identify|explain|describe|write|draft|essay|blog|letter|story)\b", u_txt, flags=re.IGNORECASE):
            continue
        if re.match(r"^(?:sure|certainly|here is|here's|of course)\b", a_txt, flags=re.IGNORECASE):
            continue
        if not _is_clean(u_txt, dec13, dec8, strict_8gram=True):
            continue

        row_constraints = row.get("constraints") or []
        if not row_constraints:
            continue
        spec = _extract_verifiable_ifeval_spec(u_txt)
        if spec is None:
            continue
        inst_ids, kw_list = spec
        # Require 100% coverage of EVERY constraint declared in `row["constraints"]` (`R2-C1` fix)!
        if len(inst_ids) != len(row_constraints):
            continue
        ver = grade_ifeval_item(inst_ids, kw_list, a_txt)
        if not ver["prompt_strict"]:
            continue

        primary_cat = inst_ids[0].split(":")[0]
        if len(trajs) < target_n and cat_counts[primary_cat] < 42:
            cat_counts[primary_cat] += 1
            trajs.append({
                "id": f"v4_if_replay_{len(trajs):04d}",
                "bucket": "ifeval_format_replay",
                "tools": None,
                "instruction_id_list": inst_ids,
                "kwargs": kw_list,
                "messages": [
                    {"role": "user", "content": u_txt},
                    {"role": "assistant", "reasoning_content": "", "content": a_txt},
                ],
            })
        elif len(grpo_scs) < rl_n:
            grpo_scs.append({
                "id": f"v4_rl_ifeval_{len(grpo_scs):04d}",
                "bucket": "ifeval_format_replay",
                "prompt": u_txt,
                "instruction_id_list": inst_ids,
                "kwargs": kw_list,
                "tools": None,
            })

    return trajs, grpo_scs


def _clean_gsm8k_solution(raw_sol: str) -> str:
    """Strips inline crowdworker `<<a+b=c>>` tags from GSM8K prose while preserving clean equations + `#### <num>`."""
    cleaned = re.sub(r"<<[^>\n]{1,120}>>", "", raw_sol)
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in cleaned.splitlines() if ln.strip()]
    return "\n".join(lines)


def _build_gsm8k_math_replay(
    dec13: Decontaminator,
    dec8: Decontaminator,
    rng: random.Random,
    target_n: int = 120,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Builds clean `GSM8K` `train`-split (`MIT`) trajectories aligned 1:1 with `bench_industry.py` (`H3` fix):
    unified `format_native_agent_sys()`, clean arithmetic steps without crowdworker `<<...>>` noise,
    `reasoning_content=""` adaptive fast path, and exact `#### <final_number>` verification.
    """
    ds = load_dataset("openai/gsm8k", "main", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    sys_native = {"role": "system", "content": format_native_agent_sys()}
    trajs: list[dict[str, Any]] = []
    grpo_scs: list[dict[str, Any]] = []

    for i in idxs:
        if len(trajs) >= target_n:
            break
        row = ds[i]
        q = str(row["question"]).strip()
        raw_sol = str(row["answer"]).strip()
        if "####" not in raw_sol or not _is_clean(q, dec13, dec8, strict_8gram=True):
            continue
        gold = raw_sol.split("####")[-1].strip().replace(",", "")
        clean_sol = _clean_gsm8k_solution(raw_sol)
        ok, _, _ = eval_rational_and_grade_gsm8k(clean_sol, gold)
        if not ok:
            continue

        u_prompt = f"{q}\nShow concise step-by-step arithmetic and end with `#### <final_number>`."
        trajs.append({
            "id": f"v4_gsm_replay_{len(trajs):04d}",
            "bucket": "gsm8k_math_replay",
            "tools": None,
            "messages": [
                sys_native,
                {"role": "user", "content": u_prompt},
                {"role": "assistant", "reasoning_content": "", "content": clean_sol},
            ],
        })
        if len(grpo_scs) < 25:
            grpo_scs.append({
                "id": f"v4_rl_gsm_{len(grpo_scs):04d}",
                "bucket": "gsm8k_math_replay",
                "prompt": u_prompt,
                "gold": gold,
                "tools": None,
            })

    return trajs, grpo_scs


def curate_and_verify_wave4_v4(
    repo_root: Path,
    out_sft_path: Path,
    out_grpo_path: Path,
    seed: int = 202604,
) -> dict[str, Any]:
    rng = random.Random(seed)
    print("[Wave4-v4] Building strict 13-gram + 8-gram decontaminators across all 7 official test suites...", flush=True)
    dec13, dec8 = build_strict_v4_decontaminator(repo_root)
    print(f"[Wave4-v4] Decontaminator ready ({dec13.loaded_items} held-out evaluation prompts indexed).", flush=True)

    search_trajs, search_rl = _build_musique_native_trajectories(dec13, dec8, rng)
    print(f"[Wave4-v4] Built {len(search_trajs)} atomic multi-hop native search/calc trajectories.", flush=True)

    agent_abs_trajs, agent_abs_rl = _build_native_agent_abstain(repo_root, dec13, dec8, rng)
    print(f"[Wave4-v4] Built {len(agent_abs_trajs)} native-tools abstention trajectories.", flush=True)

    fc_trajs, fc_rl = _build_balanced_fc_contrastive(repo_root, dec13, dec8, rng)
    print(f"[Wave4-v4] Built {len(fc_trajs)} 1:1 contrastive function-calling/irrelevance trajectories.", flush=True)

    if_trajs, if_rl = _build_ifeval_format_replay(dec13, dec8, rng)
    print(f"[Wave4-v4] Built {len(if_trajs)} 100%-verified IFEval replay trajectories + {len(if_rl)} RLVR scenarios.", flush=True)

    gsm_trajs, gsm_rl = _build_gsm8k_math_replay(dec13, dec8, rng)
    print(f"[Wave4-v4] Built {len(gsm_trajs)} verified GSM8K math replay trajectories.", flush=True)

    all_trajs = search_trajs + agent_abs_trajs + fc_trajs + if_trajs + gsm_trajs
    all_rl = search_rl + agent_abs_rl + fc_rl + if_rl + gsm_rl
    rng.shuffle(all_trajs)
    rng.shuffle(all_rl)

    # Final hard assertion: 0 13-gram overlaps across BOTH `all_trajs` AND `all_rl` (`L2` fix)
    leaks = 0
    for r in all_trajs:
        u_msgs = [m["content"] for m in r["messages"] if m["role"] == "user"]
        if any(dec13.is_contaminated(u)[0] for u in u_msgs):
            leaks += 1
    for sc in all_rl:
        if dec13.is_contaminated(sc["prompt"])[0]:
            leaks += 1
    if leaks > 0:
        raise RuntimeError(f"FATAL: {leaks} 13-gram contamination leaks detected in Wave-4 dataset/RL pool!")

    # Hard assertion: 100% of `ifeval_format_replay` SFT rows pass strict `grade_ifeval_item`
    for r in all_trajs:
        if r["bucket"] == "ifeval_format_replay":
            ans_c = r["messages"][-1]["content"]
            assert grade_ifeval_item(r["instruction_id_list"], r["kwargs"], ans_c)["prompt_strict"], (
                f"Broken IFEval SFT target in {r['id']}!"
            )

    out_sft_path.parent.mkdir(parents=True, exist_ok=True)
    out_sft_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_trajs) + "\n", encoding="utf-8"
    )
    out_grpo_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rl) + "\n", encoding="utf-8"
    )

    bucket_counts = dict(Counter(r["bucket"] for r in all_trajs))
    rl_counts = dict(Counter(r["bucket"] for r in all_rl))
    summary = {
        "total_sft": len(all_trajs),
        "sft_by_bucket": bucket_counts,
        "total_grpo_scenarios": len(all_rl),
        "grpo_by_bucket": rl_counts,
        "heldout_eval_items_checked": dec13.loaded_items,
        "confirmed_13gram_overlaps": leaks,
        "ifeval_sft_strict_pass_rate_pct": 100.0,
        "licenses": ["MIT (GSM8K, UltraChat)", "Apache-2.0 (OASST2)", "CC-BY-4.0 (MuSiQue, APIGen)", "ODC-BY (Tulu-3 IF)"],
    }
    print(f"[Wave4-v4] Summary: {json.dumps(summary, indent=2)}", flush=True)
    return summary
