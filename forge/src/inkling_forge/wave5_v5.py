"""
wave5_v5.py — Wave-5 Unified `No-Think` (`enable_thinking=False`) Seed & On-Policy ReST-EM Scenario Curation.

Fixes the two root causes that left `v4` (`50.38%` on `2B`, `39.47%` on `0.8B`) behind `Base (No-Think)`
(`52.95%` on `2B`, `39.73%` on `0.8B`):
  1. Eliminates the `<think> == tool_call` / `no_think == abstain` spurious correlation by unifying 100% of
     trajectories (`native_search_*`, `native_agent_abstain`, `fc_call`, `fc_abstain`, `ifeval_rest_em`,
     `gsm8k_calc_rest_em`) on `reasoning_content=""` (`enable_thinking=False` native fast mode).
  2. Eliminates foreign-model prose forgetting (`Tulu-3` GPT-4o / `OASST2` / crowdworker `GSM8K` overwriting
     `Qwen3.5`'s `66.17%` `IFEval` weights) by exporting strictly decontaminated **prompt + verifier seeds**
     whose completions are synthesized **on-policy from `Qwen3.5` itself (`enable_thinking=False`)** via
     greedy-only (`temp=0.0`, `KL=0`) pass-or-drop filtering — NO best-of-K rejection sampling against the
     evaluation verifier — paired with real multi-turn `calc(expression)` offloading on `GSM8K` train problems.

NOTE: Wave-5 is experimental and UNRELEASED. No v5 weights or dedicated v5 eval are published; do not promote
v5 checkpoints until the dedicated eval gate is satisfied.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset

from .bench_industry import (
    MGPU_NATIVE_TOOLS,
    _eval_rechen_expr_str,
    format_native_agent_sys,
)
from .decontaminate import Decontaminator
from .multiturn import (
    _generate_parametric_invariance_scenarios,
    _norm,
)
from .wave3_fc import apigen_tool_to_oai, verify_apigen_ast
from .wave4_v4 import (
    _clean_atomic_query,
    _extract_domain_nouns,
    _format_natural_qa_answer,
    _format_wiki_packet,
    _has_meta_babble,
    _is_clean,
    build_strict_v4_decontaminator,
)


def extract_verifiable_ifeval_spec_v5(
    prompt_text: str,
    declared_constraints: list[str] | None = None,
) -> tuple[list[str], list[dict[str, Any]]] | None:
    """
    Parses 21 official `ifeval_verifier.py` constraint types from `Tulu-3 IF` (`ODC-BY`) prompts
    and rejects prompts with non-standard sub-clauses (`"each sentence must..."`, `"separate field..."`)
    or unparsed constraint counts (`len(inst_ids) != len(declared_constraints)`).
    """
    p = prompt_text
    pl = p.lower()

    # Reject non-standard per-sentence / schema-field compound instructions that `ifeval_verifier` does not model
    if re.search(
        r"\b(?:each sentence must|every sentence must|each paragraph must|every paragraph must|"
        r"separate field named|separated by ---|sentences? per section|words? per paragraph|words? per sentence)\b",
        pl,
    ):
        return None

    inst_ids: list[str] = []
    kwargs_list: list[dict[str, Any]] = []

    # 1. Punctuation: no comma
    if re.search(
        r"\b(?:no commas?|without (?:using )?(?:any )?commas?|do not (?:use|include|contain) (?:any )?commas?|"
        r"refrain from using commas?|avoid (?:using )?(?:any )?commas?)\b",
        pl,
    ):
        inst_ids.append("punctuation:no_comma")
        kwargs_list.append({})

    # 2. Case constraints (`english_lowercase`, `english_capital`, `capital_word_frequency`)
    if re.search(r"\b(?:all lowercase|entirely in lowercase|only lowercase letters|in all lower case)\b", pl):
        inst_ids.append("change_case:english_lowercase")
        kwargs_list.append({})
    if re.search(
        r"\b(?:entire response[^\n]{0,35}(?:all capital|all caps|uppercase)|entirely in (?:uppercase|capital letters|all caps)|in all capital letters throughout)\b",
        pl,
    ):
        inst_ids.append("change_case:english_capital")
        kwargs_list.append({})

    m_cap_freq = re.search(
        r"\b(at least|more than|less than|fewer than|no more than|at most|exactly)\s+(\d+)\s+words?\s+in\s+all\s+capital\s+letters\b",
        pl,
    )
    if not m_cap_freq:
        m_cap_freq = re.search(
            r"\bcapitalized\s+words?[^\n\.]{0,30}\b(at least|more than|less than|fewer than|no more than|at most|exactly)\s+(\d+)\b",
            pl,
        )
    if m_cap_freq and "change_case:english_capital" not in inst_ids:
        rel_raw, n_c = m_cap_freq.group(1), int(m_cap_freq.group(2))
        if rel_raw in ("at least", "more than"):
            rel, val = "at least", (n_c + 1 if rel_raw == "more than" else n_c)
        elif rel_raw in ("less than", "fewer than", "no more than", "at most"):
            rel, val = "less than", (n_c + 1 if rel_raw in ("no more than", "at most") else n_c)
        else:
            rel, val = "equal", n_c
        inst_ids.append("change_case:capital_word_frequency")
        kwargs_list.append({"capital_relation": rel, "capital_frequency": val})

    # 3. JSON format
    if re.search(r"\b(?:entire (?:output|response)[^\n]{0,45}json|only valid json|in json format|format[^\n]{0,25}in json)\b", pl):
        inst_ids.append("detectable_format:json_format")
        kwargs_list.append({})

    # 4. Angular title `<<...>>`
    if "<<" in p and ">>" in p and "title" in pl:
        inst_ids.append("detectable_format:title")
        kwargs_list.append({})

    # 5. Double quotation wrap
    if re.search(r"(?:wrap your entire response with double quotation marks|enclose your entire response in double quotes)", pl):
        inst_ids.append("startend:quotation")
        kwargs_list.append({})

    # 6. Exact ending phrase (`startend:end_checker`)
    m_end = re.search(
        r"end your (?:entire )?response with (?:the (?:exact )?(?:phrase|sentence|words?)\s+)?[\"']([^\"'\n]{3,90})[\"']",
        p,
        flags=re.IGNORECASE,
    )
    if m_end:
        end_p = m_end.group(1).strip().rstrip(".")
        # Preserve trailing punctuation if inside quotes in prompt
        raw_inside = m_end.group(1).strip()
        if raw_inside:
            inst_ids.append("startend:end_checker")
            kwargs_list.append({"end_phrase": raw_inside})
            _ = end_p

    # 7. Postscript `P.S.` / `P.P.S.`
    if "p.p.s" in pl:
        inst_ids.append("detectable_content:postscript")
        kwargs_list.append({"postscript_marker": "P.P.S"})
    elif re.search(r"\bp\.s\.", pl):
        inst_ids.append("detectable_content:postscript")
        kwargs_list.append({"postscript_marker": "P.S."})

    # 8. Two responses separated by `******`
    if "******" in p:
        inst_ids.append("combination:two_responses")
        kwargs_list.append({})

    # 9. Highlighted sections (`*...*`)
    m_hi = re.search(
        r"\b(?:at least|include|contain|with)\s+(\d+)\s+highlighted\s+sections?\b",
        pl,
    )
    if m_hi:
        inst_ids.append("detectable_format:number_highlighted_sections")
        kwargs_list.append({"num_highlights": int(m_hi.group(1))})

    # 10. Multiple sections (`SECTION N` / `Section N`)
    m_sec = re.search(
        r"\b(\d+)\s+sections?,?\s+each\s+(?:marked|labeled|starting)\s+with\s+(SECTION|Section)\b",
        p,
    )
    if m_sec:
        inst_ids.append("detectable_format:multiple_sections")
        kwargs_list.append({"num_sections": int(m_sec.group(1)), "section_spliter": m_sec.group(2)})

    # 11. Paragraph separator `***`
    m_para_star = re.search(r"\b(\d+)\s+paragraphs?\b[^\n]{0,90}\*\*\*", pl)
    if m_para_star:
        inst_ids.append("length_constraints:number_paragraphs")
        kwargs_list.append({"num_paragraphs": int(m_para_star.group(1))})

    # 12. Word count constraints
    m_w = re.search(r"\b(at least|more than|less than|fewer than|under|no more than|exactly)\s+(\d+)\s+words?\b", pl)
    if m_w:
        rel_raw, n_w = m_w.group(1), int(m_w.group(2))
        if rel_raw in ("at least", "more than"):
            rel, val = "at least", (n_w + 1 if rel_raw == "more than" else n_w)
        elif rel_raw in ("less than", "fewer than", "under", "no more than"):
            rel, val = "less than", (n_w + 1 if rel_raw == "no more than" else n_w)
        else:
            rel, val = "equal", n_w
        inst_ids.append("length_constraints:number_words")
        kwargs_list.append({"relation": rel, "num_words": val})

    # 13. Sentence count constraints
    m_s = re.search(r"\b(at least|more than|less than|fewer than|no more than|exactly|in)\s+(\d+)\s+sentences?\b", pl)
    if m_s:
        rel_raw, n_s = m_s.group(1), int(m_s.group(2))
        if rel_raw in ("at least", "more than"):
            rel, val = "at least", (n_s + 1 if rel_raw == "more than" else n_s)
        elif rel_raw in ("less than", "fewer than", "no more than"):
            rel, val = "less than", (n_s + 1 if rel_raw == "no more than" else n_s)
        else:
            rel, val = "equal", n_s
        inst_ids.append("length_constraints:number_sentences")
        kwargs_list.append({"relation": rel, "num_sentences": val})

    # 14. Bullet count constraints
    m_b = re.search(r"\bexactly\s+(\d+)\s+bullet\s*(?:points?|items?|lists?)\b", pl)
    if m_b:
        inst_ids.append("detectable_format:number_bullet_lists")
        kwargs_list.append({"num_bullets": int(m_b.group(1))})

    # 15. Placeholders `[...]`
    m_ph = re.search(r"\bat least\s+(\d+)\s+placeholders?\b", pl)
    if m_ph:
        inst_ids.append("detectable_content:number_placeholders")
        kwargs_list.append({"num_placeholders": int(m_ph.group(1))})

    # 16. Constrained response (`My answer is yes.` / `no.` / `maybe.`)
    if "my answer is yes." in pl and "my answer is no." in pl:
        inst_ids.append("detectable_format:constrained_response")
        kwargs_list.append({})

    # 17. Keyword frequency (`use the word 'X' at least/exactly/less than N times`)
    m_kf = re.search(
        r"(?:use|include|appear)\s+the\s+word\s+[\"']([A-Za-z\-]{2,25})[\"']\s+"
        r"(at least|more than|less than|fewer than|no more than|exactly)\s+(\d+)\s+times?",
        p,
        flags=re.IGNORECASE,
    )
    if m_kf:
        kw_word, rel_raw, n_kf = m_kf.group(1), m_kf.group(2).lower(), int(m_kf.group(3))
        if rel_raw in ("at least", "more than"):
            rel, val = "at least", (n_kf + 1 if rel_raw == "more than" else n_kf)
        elif rel_raw in ("less than", "fewer than", "no more than"):
            rel, val = "less than", (n_kf + 1 if rel_raw == "no more than" else n_kf)
        else:
            rel, val = "equal", n_kf
        inst_ids.append("keywords:frequency")
        kwargs_list.append({"keyword": kw_word, "frequency": val, "relation": rel})

    # 18. Letter frequency (`letter 'x' appears at least/less than/exactly N times`)
    m_lf = re.search(
        r"letter\s+[\"']([A-Za-z])[\"']\s+(?:must\s+)?(?:appear|be used|occur)s?\s+"
        r"(at least|more than|less than|fewer than|no more than|exactly)\s+(\d+)\s+times?",
        p,
        flags=re.IGNORECASE,
    )
    if m_lf:
        let_ch, rel_raw, n_lf = m_lf.group(1).lower(), m_lf.group(2).lower(), int(m_lf.group(3))
        if rel_raw in ("at least", "more than"):
            rel, val = "at least", (n_lf + 1 if rel_raw == "more than" else n_lf)
        elif rel_raw in ("less than", "fewer than", "no more than"):
            rel, val = "less than", (n_lf + 1 if rel_raw == "no more than" else n_lf)
        else:
            rel, val = "equal", n_lf
        inst_ids.append("keywords:letter_frequency")
        kwargs_list.append({"letter": let_ch, "let_frequency": val, "let_relation": rel})

    # 19. Forbidden / excluded quoted words
    m_excl = re.search(
        r"(?:excluding|without using|do not use|avoid using|forbidden)\s+(?:the\s+)?words?\s+([^\.\n]+)",
        p,
        flags=re.IGNORECASE,
    )
    if m_excl:
        quoted = [w.strip().strip(",.") for w in re.findall(r'["\']([^"\'\n]{2,30})["\']', m_excl.group(1)) if w.strip()]
        if quoted:
            inst_ids.append("keywords:forbidden_words")
            kwargs_list.append({"forbidden_words": quoted})

    # 20. Required / included quoted words
    m_incl = re.search(
        r"(?:include|must contain|incorporate)\s+(?:the\s+)?(?:keywords?|words?)\s+([^\.\n]+)",
        p,
        flags=re.IGNORECASE,
    )
    if m_incl and "keywords:frequency" not in inst_ids:
        quoted = [w.strip().strip(",.") for w in re.findall(r'["\']([^"\'\n]{2,30})["\']', m_incl.group(1)) if w.strip()]
        if quoted:
            inst_ids.append("keywords:existence")
            kwargs_list.append({"keywords": quoted})

    if not inst_ids:
        return None

    # Guard against unparsed count constraints
    if re.search(r"\b\d+\s+paragraphs?\b", pl) and "length_constraints:number_paragraphs" not in inst_ids:
        return None
    if re.search(r"\b\d+\s+words?\b", pl) and not any(
        k in inst_ids for k in ("length_constraints:number_words", "change_case:capital_word_frequency")
    ):
        return None
    if re.search(r"\b\d+\s+sentences?\b", pl) and "length_constraints:number_sentences" not in inst_ids:
        return None
    if re.search(r"\b\d+\s+bullet", pl) and "detectable_format:number_bullet_lists" not in inst_ids:
        return None

    if declared_constraints is not None and len(inst_ids) != len(declared_constraints):
        return None

    return inst_ids, kwargs_list


def _build_musique_nothink_seeds(
    dec13: Decontaminator,
    dec8: Decontaminator,
    rng: random.Random,
    n_1hop: int = 55,
    n_2hop: int = 110,
    n_3hop: int = 25,
    n_calc_2hop: int = 25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Builds unified `No-Think` (`reasoning_content=""` on every turn!) multi-hop search + calc seeds.
    Every intermediate `web_search` / `calc` turn is exact, and `remote_wave5_synth.py` replaces the
    fallback final synthesis message with `Qwen3.5 (No-Think)`'s own verified grounded response!
    """
    ds = load_dataset("dgslibisey/MuSiQue", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    sys_msg = {"role": "system", "content": format_native_agent_sys()}
    seeds: list[dict[str, Any]] = []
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

        # 1-hop atomic `web_search` (`reasoning_content=""`!)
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
                            {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [tc0]},
                            {"role": "tool", "tool_call_id": "call_s1", "name": "web_search", "content": pkt0},
                            {"role": "assistant", "reasoning_content": "", "content": ans_1},
                        ]
                        seeds.append({
                            "id": f"v5_search_1hop_{c1:04d}",
                            "bucket": "native_search_1hop",
                            "synth_mode": "qa_final_turn",
                            "gold": sa0,
                            "tools": MGPU_NATIVE_TOOLS,
                            "messages": msgs_1,
                        })
                        if len([x for x in grpo_scs if x["bucket"] == "native_search_1hop"]) < 25:
                            grpo_scs.append({
                                "id": f"v5_rl_1hop_{c1:04d}",
                                "bucket": "native_search_1hop",
                                "prompt": sq0_raw,
                                "gold": sa0,
                                "hop_docs": [pkt0],
                                "tools": MGPU_NATIVE_TOOLS,
                            })
                        c1 += 1
                        continue

        # 2-hop atomic `web_search` (`reasoning_content=""`!)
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
                {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [tc1]},
                {"role": "tool", "tool_call_id": "call_h1", "name": "web_search", "content": pkt0},
                {"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [tc2]},
                {"role": "tool", "tool_call_id": "call_h2", "name": "web_search", "content": pkt1},
                {"role": "assistant", "reasoning_content": "", "content": ans_2},
            ]
            seeds.append({
                "id": f"v5_search_2hop_{c2:04d}",
                "bucket": "native_search_2hop",
                "synth_mode": "qa_final_turn",
                "gold": ans_main,
                "tools": MGPU_NATIVE_TOOLS,
                "messages": msgs_2,
            })
            if len([x for x in grpo_scs if x["bucket"] == "native_search_2hop"]) < 45:
                grpo_scs.append({
                    "id": f"v5_rl_2hop_{c2:04d}",
                    "bucket": "native_search_2hop",
                    "prompt": q_main,
                    "gold": ans_main,
                    "bridge": a0,
                    "hop_docs": [pkt0, pkt1],
                    "tools": MGPU_NATIVE_TOOLS,
                })
            c2 += 1
            continue

        # 3-hop atomic `web_search` (`reasoning_content=""`!)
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
                    "reasoning_content": "",
                    "content": "",
                    "tool_calls": [{"id": "call_h1", "type": "function", "function": {"name": "web_search", "arguments": {"query": q1}}}],
                },
                {"role": "tool", "tool_call_id": "call_h1", "name": "web_search", "content": pkt0},
                {
                    "role": "assistant",
                    "reasoning_content": "",
                    "content": "",
                    "tool_calls": [{"id": "call_h2", "type": "function", "function": {"name": "web_search", "arguments": {"query": q2}}}],
                },
                {"role": "tool", "tool_call_id": "call_h2", "name": "web_search", "content": pkt1},
                {
                    "role": "assistant",
                    "reasoning_content": "",
                    "content": "",
                    "tool_calls": [{"id": "call_h3", "type": "function", "function": {"name": "web_search", "arguments": {"query": q3}}}],
                },
                {"role": "tool", "tool_call_id": "call_h3", "name": "web_search", "content": pkt2},
                {"role": "assistant", "reasoning_content": "", "content": ans_3},
            ]
            seeds.append({
                "id": f"v5_search_3hop_{c3:04d}",
                "bucket": "native_search_3hop",
                "synth_mode": "qa_final_turn",
                "gold": ans_main,
                "tools": MGPU_NATIVE_TOOLS,
                "messages": msgs_3,
            })
            c3 += 1

    # 2-hop `web_search` + `calc` (`reasoning_content=""`!)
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
                "reasoning_content": "",
                "content": "",
                "tool_calls": [{"id": "call_s1", "type": "function", "function": {"name": "web_search", "arguments": {"query": q_a}}}],
            },
            {"role": "tool", "tool_call_id": "call_s1", "name": "web_search", "content": pkt_a},
            {
                "role": "assistant",
                "reasoning_content": "",
                "content": "",
                "tool_calls": [{"id": "call_s2", "type": "function", "function": {"name": "web_search", "arguments": {"query": q_b}}}],
            },
            {"role": "tool", "tool_call_id": "call_s2", "name": "web_search", "content": pkt_b},
            {
                "role": "assistant",
                "reasoning_content": "",
                "content": "",
                "tool_calls": [{"id": "call_c1", "type": "function", "function": {"name": "calc", "arguments": {"expression": expr}}}],
            },
            {"role": "tool", "tool_call_id": "call_c1", "name": "calc", "content": str(diff)},
            {
                "role": "assistant",
                "reasoning_content": "",
                "content": f"{diff} years elapsed ({t_a} was {vb_a} in {yr_a}, and {t_b} was {vb_b} in {yr_b}).",
            },
        ]
        seeds.append({
            "id": f"v5_search_calc_{cc:04d}",
            "bucket": "native_search_calc",
            "synth_mode": "ready",
            "gold": str(diff),
            "tools": MGPU_NATIVE_TOOLS,
            "messages": msgs_c,
        })
        cc += 1

    return seeds, grpo_scs


def _build_native_agent_abstain_seeds(
    dec13: Decontaminator,
    dec8: Decontaminator,
    rng: random.Random,
    target_n: int = 70,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seeds: list[dict[str, Any]] = []
    grpo_scs: list[dict[str, Any]] = []

    direct_greetings = [
        "hey!", "hello", "yo!", "how's it going?", "good morning!",
        "thanks a ton!", "ping", "test 1 2 3", "you ready?", "cheers!",
        "sup whatup", "hi there, can you help me out?",
    ]
    sys_default = {"role": "system", "content": format_native_agent_sys()}
    for idx, p_txt in enumerate(direct_greetings):
        if not _is_clean(p_txt, dec13, dec8, strict_8gram=False):
            continue
        seeds.append({
            "id": f"v5_agent_greet_{idx:04d}",
            "bucket": "native_agent_abstain",
            "synth_mode": "abstain_onpolicy",
            "subtype": "chat",
            "gold": "",
            "tools": MGPU_NATIVE_TOOLS,
            "messages": [
                sys_default,
                {"role": "user", "content": p_txt},
            ],
        })
        grpo_scs.append({
            "id": f"v5_rl_greet_{idx:04d}",
            "bucket": "native_agent_abstain",
            "subtype": "chat",
            "prompt": p_txt,
            "gold": "",
            "tools": MGPU_NATIVE_TOOLS,
        })

    for item in _generate_parametric_invariance_scenarios(rng, 28):
        if len(seeds) >= 34:
            break
        if not _is_clean(item["prompt"], dec13, dec8, strict_8gram=True):
            continue
        clk = item.get("clock", "Monday, December 14, 2026")
        seeds.append({
            "id": f"v5_agent_inv_{len(seeds):04d}",
            "bucket": "native_agent_abstain",
            "synth_mode": "abstain_onpolicy",
            "subtype": "invariance",
            "gold": str(item.get("gold") or ""),
            "forbid_nums": item.get("forbid_nums", []),
            "tools": MGPU_NATIVE_TOOLS,
            "messages": [
                {"role": "system", "content": format_native_agent_sys(clk)},
                {"role": "user", "content": item["prompt"]},
            ],
        })
        grpo_scs.append({
            "id": f"v5_rl_inv_{len(grpo_scs):04d}",
            "bucket": "native_agent_abstain",
            "subtype": "invariance",
            "clock": clk,
            "prompt": item["prompt"],
            "gold": str(item.get("gold") or ""),
            "forbid_nums": item.get("forbid_nums", []),
            "tools": MGPU_NATIVE_TOOLS,
        })

    # Clean conceptual / coding / science questions from UltraChat (`MIT`) — prompts ONLY, Qwen3.5 generates answers!
    uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    for row in uc:
        if len(seeds) >= target_n:
            break
        msgs = row.get("messages") or []
        if not msgs or msgs[0].get("role") != "user":
            continue
        u_txt = str(msgs[0].get("content") or "").strip()
        if not (25 <= len(u_txt) <= 320):
            continue
        if any(w in u_txt.lower() for w in ("latest", "current", "today", "2023", "2024", "2025", "2026", "stock price", "weather in")):
            continue
        if not _is_clean(u_txt, dec13, dec8, strict_8gram=True):
            continue
        seeds.append({
            "id": f"v5_agent_abs_{len(seeds):04d}",
            "bucket": "native_agent_abstain",
            "synth_mode": "abstain_onpolicy",
            "subtype": "general",
            "gold": "",
            "tools": MGPU_NATIVE_TOOLS,
            "messages": [
                sys_default,
                {"role": "user", "content": u_txt},
            ],
        })
        if len(grpo_scs) < 32:
            grpo_scs.append({
                "id": f"v5_rl_abs_{len(grpo_scs):04d}",
                "bucket": "native_agent_abstain",
                "subtype": "chat",
                "prompt": u_txt,
                "gold": "",
                "tools": MGPU_NATIVE_TOOLS,
            })

    return seeds, grpo_scs


def _build_fc_nothink_contrastive_seeds(
    repo_root: Path,
    dec13: Decontaminator,
    dec8: Decontaminator,
    rng: random.Random,
    n_call: int = 160,
    n_abstain: int = 150,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Builds `1:1` balanced `No-Think` (`reasoning_content=""`!) function-calling (`fc_call`) and
    abstention (`fc_abstain`) seeds. All `fc_call` targets are AST-verified `APIGen` JSON-Schema calls
    with `reasoning_content=""`, and `fc_abstain` general/clarification replies are generated on-policy
    from `Qwen3.5 (No-Think)` in `remote_wave5_synth.py` so zero foreign prose enters SFT!
    """
    calls_out: list[dict[str, Any]] = []
    abstains_out: list[dict[str, Any]] = []
    grpo_scs: list[dict[str, Any]] = []
    used_queries: set[str] = set()

    w3_path = repo_root / "forge" / "data" / "wave3_fc_verified.jsonl"
    if w3_path.exists():
        for ln in w3_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            q_txt = r["messages"][0]["content"]
            asst_m = r["messages"][-1]
            if _has_meta_babble(asst_m.get("content") or ""):
                continue
            if not _is_clean(q_txt, dec13, dec8, strict_8gram=True):
                continue
            if r["bucket"] == "fc_call" and len(calls_out) < n_call:
                r_nt = json.loads(json.dumps(r))
                for m in r_nt["messages"]:
                    if m["role"] == "assistant":
                        m["reasoning_content"] = ""
                r_nt["synth_mode"] = "ready"
                used_queries.add(_norm(q_txt))
                calls_out.append(r_nt)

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
        if len(pool) >= 1600:
            break

    rng.shuffle(pool)

    for item in pool:
        q_norm = _norm(item["query"])
        if q_norm in used_queries:
            continue
        parsed_gold = [{"name": a["name"], "arguments": a.get("arguments") or {}} for a in item["gold_answers"]]
        if not verify_apigen_ast(parsed_gold, item["gold_answers"], item["oai_tools"]):
            continue
        if len(calls_out) < n_call:
            used_queries.add(q_norm)
            qwen_tcs = [
                {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in parsed_gold
            ]
            calls_out.append({
                "id": f"v5_fc_call_{len(calls_out):04d}",
                "bucket": "fc_call",
                "synth_mode": "ready",
                "tools": item["oai_tools"],
                "messages": [
                    {"role": "user", "content": item["query"]},
                    {
                        "role": "assistant",
                        "reasoning_content": "",
                        "content": "",
                        "tool_calls": qwen_tcs,
                    },
                ],
            })
        elif len([x for x in grpo_scs if x["bucket"] == "fc_call"]) < 60:
            used_queries.add(q_norm)
            grpo_scs.append({
                "id": f"v5_rl_fccall_{len(grpo_scs):04d}",
                "bucket": "fc_call",
                "prompt": item["query"],
                "tools": item["oai_tools"],
                "gold_answers": item["gold_answers"],
            })

    # (a) ~80 Domain-noun-matched general/conceptual questions (`OASST2` prompts ONLY -> Qwen3.5 answers!)
    oasst = load_dataset("OpenAssistant/oasst2", split="train")
    q_cands: list[str] = []
    for r in oasst:
        if r.get("lang") == "en" and r.get("role") == "prompter" and r.get("parent_id") is None:
            qt = (r.get("text") or "").strip()
            if 25 <= len(qt) <= 300 and "```" not in qt:
                q_cands.append(qt)
    rng.shuffle(q_cands)

    for q_t in q_cands:
        if len(abstains_out) >= 80:
            break
        if _norm(q_t) in used_queries or not _is_clean(q_t, dec13, dec8, strict_8gram=True):
            continue
        q_nouns = _extract_domain_nouns("", q_t)
        if not q_nouns:
            continue
        matched_tools = [t for t, t_nouns in tool_catalog if len(q_nouns & t_nouns) >= 1]
        if not matched_tools:
            continue
        chosen_tools = rng.sample(matched_tools, min(len(matched_tools), rng.choice([1, 2, 3])))
        used_queries.add(_norm(q_t))
        sc_id = f"v5_fc_genknow_{len(abstains_out):04d}"
        abstains_out.append({
            "id": sc_id,
            "bucket": "fc_abstain",
            "synth_mode": "fc_abstain_onpolicy",
            "abstain_kind": "general_knowledge",
            "tools": chosen_tools,
            "messages": [{"role": "user", "content": q_t}],
        })
        if len([x for x in grpo_scs if x["bucket"] == "fc_abstain"]) < 32:
            grpo_scs.append({
                "id": sc_id,
                "bucket": "fc_abstain",
                "prompt": q_t,
                "tools": chosen_tools,
                "gold_answers": [],
            })

    # (b) ~35 Single-tool `APIGen` queries with a prepositional required argument redacted
    for item in pool:
        if len(abstains_out) >= 115:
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
                    cand_q = re.sub(r"\s{2,}", " ", (q_orig[: m_r.start()] + q_orig[m_r.end() :]).strip())
                    if len(cand_q) >= 18:
                        redacted_q = cand_q
                        p_desc = str((props.get(rk) or {}).get("description") or "").strip().rstrip(".")
                        rk_clean = rk.replace("_", " ").strip()
                        human_param = p_desc.lower() if (len(rk_clean) <= 2 and p_desc) else rk_clean
                        break
        if not redacted_q or _norm(redacted_q) in used_queries or not _is_clean(redacted_q, dec13, dec8, strict_8gram=True):
            continue
        used_queries.add(_norm(redacted_q))
        sc_id = f"v5_fc_redact_{len(abstains_out):04d}"
        abstains_out.append({
            "id": sc_id,
            "bucket": "fc_abstain",
            "synth_mode": "fc_abstain_onpolicy",
            "abstain_kind": "missing_required_arg",
            "missing_param": human_param,
            "tools": item["oai_tools"],
            "messages": [{"role": "user", "content": redacted_q}],
        })
        if len([x for x in grpo_scs if x["bucket"] == "fc_abstain"]) < 46:
            grpo_scs.append({
                "id": sc_id,
                "bucket": "fc_abstain",
                "prompt": redacted_q,
                "tools": item["oai_tools"],
                "gold_answers": [],
            })

    # (c) Remaining ~35: Same-domain wrong-operation LIVE external API requests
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
        if q_norm in used_queries or any(bad_w in q_low for bad_w in offline_algo_cues):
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
        sc_id = f"v5_fc_nearmiss_{len(abstains_out):04d}"
        abstains_out.append({
            "id": sc_id,
            "bucket": "fc_abstain",
            "synth_mode": "fc_abstain_onpolicy",
            "abstain_kind": "wrong_live_tool",
            "tools": wrong_tools,
            "messages": [{"role": "user", "content": item["query"]}],
        })
        if len([x for x in grpo_scs if x["bucket"] == "fc_abstain"]) < 60:
            grpo_scs.append({
                "id": sc_id,
                "bucket": "fc_abstain",
                "prompt": item["query"],
                "tools": wrong_tools,
                "gold_answers": [],
            })

    return calls_out + abstains_out, grpo_scs


def _build_ifeval_rest_em_seeds(
    dec13: Decontaminator,
    dec8: Decontaminator,
    rng: random.Random,
    target_n: int = 250,
    rl_n: int = 65,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Extracts strictly decontaminated `Tulu-3 IF` (`ODC-BY`) **prompts + verified 21-rule specs ONLY**
    (discarding Tulu-3's off-policy GPT-4o responses!) so `remote_wave5_synth.py` populates them with
    `Qwen3.5 (No-Think)`'s own Greedy-First + Best-of-12 ReST-EM verified completions (`KL=0` anchor!).
    """
    ds = load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    seeds: list[dict[str, Any]] = []
    grpo_scs: list[dict[str, Any]] = []
    cat_counts: Counter = Counter()

    for i in idxs:
        if len(seeds) >= target_n and len(grpo_scs) >= rl_n:
            break
        row = ds[i]
        msgs = row.get("messages") or []
        if len(msgs) != 2 or msgs[0].get("role") != "user":
            continue
        u_txt = str(msgs[0].get("content") or "").strip()
        if not u_txt or len(u_txt) > 1500:
            continue
        if not _is_clean(u_txt, dec13, dec8, strict_8gram=True):
            continue

        row_constraints = row.get("constraints") or []
        if not row_constraints:
            continue
        spec = extract_verifiable_ifeval_spec_v5(u_txt, declared_constraints=row_constraints)
        if spec is None:
            continue
        inst_ids, kw_list = spec

        primary_cat = inst_ids[0]
        if len(seeds) < target_n and cat_counts[primary_cat] < 32:
            cat_counts[primary_cat] += 1
            seeds.append({
                "id": f"v5_if_rest_{len(seeds):04d}",
                "bucket": "ifeval_rest_em",
                "synth_mode": "ifeval_rest_em",
                "tools": None,
                "instruction_id_list": inst_ids,
                "kwargs": kw_list,
                "messages": [{"role": "user", "content": u_txt}],
            })
        elif len(grpo_scs) < rl_n:
            grpo_scs.append({
                "id": f"v5_rl_ifeval_{len(grpo_scs):04d}",
                "bucket": "ifeval_rest_em",
                "prompt": u_txt,
                "instruction_id_list": inst_ids,
                "kwargs": kw_list,
                "tools": None,
            })

    return seeds, grpo_scs


def _build_gsm8k_calc_rest_em_seeds(
    dec13: Decontaminator,
    dec8: Decontaminator,
    rng: random.Random,
    target_n: int = 155,
    rl_n: int = 50,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Builds decontaminated `GSM8K` `train`-split (`MIT`) seeds aligned 1:1 with `bench_industry.py:_eval_gsm`
    (`format_native_agent_sys()`, `tools=[CALC_TOOL]`). `remote_wave5_synth.py` synthesizes real on-policy
    `Qwen3.5 (No-Think)` multi-turn `calc(expression)` trajectories verified against `gold`!
    """
    ds = load_dataset("openai/gsm8k", "main", split="train")
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    calc_only_tools = [MGPU_NATIVE_TOOLS[1]]
    sys_native = {"role": "system", "content": format_native_agent_sys()}
    seeds: list[dict[str, Any]] = []
    grpo_scs: list[dict[str, Any]] = []

    for i in idxs:
        if len(seeds) >= target_n and len(grpo_scs) >= rl_n:
            break
        row = ds[i]
        q = str(row["question"]).strip()
        raw_sol = str(row["answer"]).strip()
        if "####" not in raw_sol or not _is_clean(q, dec13, dec8, strict_8gram=True):
            continue
        gold = raw_sol.split("####")[-1].strip().replace(",", "")
        u_prompt = f"{q}\nShow concise step-by-step arithmetic and end with `#### <final_number>`."

        if len(seeds) < target_n:
            seeds.append({
                "id": f"v5_gsm_calc_{len(seeds):04d}",
                "bucket": "gsm8k_calc_rest_em",
                "synth_mode": "gsm8k_calc_onpolicy",
                "gold": gold,
                "tools": calc_only_tools,
                "messages": [
                    sys_native,
                    {"role": "user", "content": u_prompt},
                ],
            })
        elif len(grpo_scs) < rl_n:
            grpo_scs.append({
                "id": f"v5_rl_gsm_{len(grpo_scs):04d}",
                "bucket": "gsm8k_calc_rest_em",
                "prompt": u_prompt,
                "gold": gold,
                "tools": calc_only_tools,
            })

    return seeds, grpo_scs


def curate_wave5_v5_seeds(
    repo_root: Path,
    out_seeds_path: Path,
    out_grpo_path: Path,
    seed: int = 202605,
) -> dict[str, Any]:
    rng = random.Random(seed)
    print("[Wave5-v5] Building strict 13-gram + 8-gram decontaminators across all 7 official test suites...", flush=True)
    dec13, dec8 = build_strict_v4_decontaminator(repo_root)
    print(f"[Wave5-v5] Decontaminator ready ({dec13.loaded_items} held-out evaluation prompts indexed).", flush=True)

    search_seeds, search_rl = _build_musique_nothink_seeds(dec13, dec8, rng)
    print(f"[Wave5-v5] Built {len(search_seeds)} No-Think atomic multi-hop search/calc seeds + {len(search_rl)} RL scenarios.")

    agent_abs_seeds, agent_abs_rl = _build_native_agent_abstain_seeds(dec13, dec8, rng)
    print(f"[Wave5-v5] Built {len(agent_abs_seeds)} No-Think native-agent abstention seeds + {len(agent_abs_rl)} RL scenarios.")

    fc_seeds, fc_rl = _build_fc_nothink_contrastive_seeds(repo_root, dec13, dec8, rng)
    print(f"[Wave5-v5] Built {len(fc_seeds)} No-Think 1:1 contrastive function-calling/abstention seeds + {len(fc_rl)} RL scenarios.")

    if_seeds, if_rl = _build_ifeval_rest_em_seeds(dec13, dec8, rng)
    print(f"[Wave5-v5] Built {len(if_seeds)} 21-rule ReST-EM IFEval seeds + {len(if_rl)} RLVR scenarios.")

    gsm_seeds, gsm_rl = _build_gsm8k_calc_rest_em_seeds(dec13, dec8, rng)
    print(f"[Wave5-v5] Built {len(gsm_seeds)} GSM8K + calc() ReST-EM seeds + {len(gsm_rl)} RLVR scenarios.")

    all_seeds = search_seeds + agent_abs_seeds + fc_seeds + if_seeds + gsm_seeds
    all_rl = search_rl + agent_abs_rl + fc_rl + if_rl + gsm_rl
    rng.shuffle(all_seeds)
    rng.shuffle(all_rl)

    # Hard assertion 1: 0 13-gram overlaps across ALL seeds AND ALL GRPO RL prompts
    leaks = 0
    for r in all_seeds:
        u_msgs = [m["content"] for m in r["messages"] if m["role"] == "user"]
        if any(dec13.is_contaminated(u)[0] for u in u_msgs):
            leaks += 1
    for sc in all_rl:
        if dec13.is_contaminated(sc["prompt"])[0]:
            leaks += 1
    if leaks > 0:
        raise RuntimeError(f"FATAL: {leaks} 13-gram contamination leaks detected in Wave-5 seed/RL pool!")

    # Hard assertion 2: 0 non-empty `reasoning_content` turns anywhere in `all_seeds`
    non_empty_think = sum(
        1
        for r in all_seeds
        for m in r["messages"]
        if m.get("role") == "assistant" and (m.get("reasoning_content") or "").strip() != ""
    )
    if non_empty_think > 0:
        raise RuntimeError(f"FATAL: {non_empty_think} non-empty reasoning_content turns leaked into No-Think v5 seeds!")

    out_seeds_path.parent.mkdir(parents=True, exist_ok=True)
    out_seeds_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_seeds) + "\n", encoding="utf-8")
    out_grpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rl) + "\n", encoding="utf-8")

    summary = {
        "total_seeds": len(all_seeds),
        "seeds_by_bucket": dict(Counter(r["bucket"] for r in all_seeds)),
        "seeds_by_synth_mode": dict(Counter(r["synth_mode"] for r in all_seeds)),
        "total_grpo_scenarios": len(all_rl),
        "grpo_by_bucket": dict(Counter(r["bucket"] for r in all_rl)),
        "heldout_eval_items_checked": dec13.loaded_items,
        "confirmed_13gram_overlaps": leaks,
        "non_empty_reasoning_turns": non_empty_think,
    }
    print(f"[Wave5-v5] Summary: {json.dumps(summary, indent=2)}", flush=True)
    return summary
