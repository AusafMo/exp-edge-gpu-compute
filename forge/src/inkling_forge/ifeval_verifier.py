"""
ifeval_verifier.py — Official Google Research `IFEval` (25 Verifiable Instructions) Grader.

Implements both `strict` and `loose` prompt-level & instruction-level evaluation matching
Zhou et al. (2023) `instruction_following_eval` / EleutherAI `lm-evaluation-harness` `ifeval`.
"""

from __future__ import annotations

import json
import re
from typing import Any


def _strip_thinking(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def _compare_relation(actual: int, target: int, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel == "less than":
        return actual < target
    if rel in ("at least", "at_least", ">="):
        return actual >= target
    if rel in ("equal", "equal to", "exactly", "=="):
        return actual == target
    if rel == "at most":
        return actual <= target
    return actual >= target


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _count_sentences(text: str) -> int:
    cleaned = re.sub(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|e\.g|i\.e|U\.S|St)\.", "ABBR", text)
    parts = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", cleaned) if s.strip()]
    return len(parts)


def _detect_lang(text: str) -> str:
    try:
        import langdetect  # type: ignore

        return langdetect.detect(text)
    except Exception:
        # Lightweight Unicode-script fallback if langdetect is unavailable
        if re.search(r"[\u0C80-\u0CFF]", text):
            return "kn"
        if re.search(r"[\u0900-\u097F]", text):
            return "hi"
        if re.search(r"[\u0980-\u09FF]", text):
            return "bn"
        if re.search(r"[\u0B80-\u0BFF]", text):
            return "ta"
        if re.search(r"[\u0C00-\u0C7F]", text):
            return "te"
        if re.search(r"[\u0D00-\u0D7F]", text):
            return "ml"
        if re.search(r"[\u0A80-\u0AFF]", text):
            return "gu"
        if re.search(r"[\u0A00-\u0A7F]", text):
            return "pa"
        if re.search(r"[\u0600-\u06FF]", text):
            return "ar"
        if re.search(r"[\u0400-\u04FF]", text):
            return "ru"
        if re.search(r"[\u4E00-\u9FFF]", text):
            return "zh-cn"
        if re.search(r"[\u3040-\u30FF]", text):
            return "ja"
        if re.search(r"[\uAC00-\uD7AF]", text):
            return "ko"
        if re.search(r"[\u0E00-\u0E7F]", text):
            return "th"
        return "en"


def check_single_instruction(inst_id: str, kwargs: dict[str, Any], response: str) -> bool:
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}

    if inst_id == "punctuation:no_comma":
        return "," not in response

    if inst_id == "detectable_format:number_highlighted_sections":
        target = int(kw.get("num_highlights", 1))
        highlights = re.findall(r"\*[^\n*]+\*", response)
        highlights_bold = re.findall(r"\*\*[^\n*]+\*\*", response)
        # Avoid double counting `**bold**` inside `*...*` by replacing `**...**` first
        stripped = re.sub(r"\*\*([^\n*]+)\*\*", " ", response)
        single = [m for m in re.findall(r"\*([^\n*]+)\*", stripped) if m.strip()]
        bold = [m for m in re.findall(r"\*\*([^\n*]+)\*\*", response) if m.strip()]
        total = max(len(single) + len(bold), len([h for h in highlights if h.strip("* ").strip()]))
        _ = highlights_bold
        return total >= target

    if inst_id == "length_constraints:number_words":
        return _compare_relation(_count_words(response), int(kw.get("num_words", 1)), kw.get("relation", "at least"))

    if inst_id == "length_constraints:number_sentences":
        return _compare_relation(
            _count_sentences(response), int(kw.get("num_sentences", 1)), kw.get("relation", "at least")
        )

    if inst_id == "length_constraints:number_paragraphs":
        target = int(kw.get("num_paragraphs", 1))
        paras = [p for p in re.split(r"\s*\*\*\*\s*", response.strip()) if p.strip()]
        return len(paras) == target

    if inst_id == "length_constraints:nth_paragraph_first_word":
        num_p = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        first_word = str(kw.get("first_word", "")).strip().lower()
        paras = [p.strip() for p in re.split(r"\n\n|\s*\*\*\*\s*", response.strip()) if p.strip()]
        if len(paras) != num_p or nth < 1 or nth > len(paras):
            return False
        words = re.findall(r"\b\w+\b", paras[nth - 1])
        return bool(words) and words[0].lower() == first_word

    if inst_id == "detectable_content:number_placeholders":
        target = int(kw.get("num_placeholders", 1))
        placeholders = re.findall(r"\[[^\[\]\n]+\]", response)
        return len(placeholders) >= target

    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).strip()
        if marker == "P.P.S":
            return bool(re.search(r"\bP\.?\s*P\.?\s*S\.?", response, flags=re.IGNORECASE))
        if marker == "P.S.":
            return bool(re.search(r"\bP\.?\s*S\.?", response, flags=re.IGNORECASE))
        return marker.lower() in response.lower()

    if inst_id == "detectable_format:constrained_response":
        allowed = (
            "My answer is yes.",
            "My answer is no.",
            "My answer is maybe.",
        )
        r_trim = response.strip()
        return any(a in r_trim for a in allowed)

    if inst_id == "detectable_format:json_format":
        cand = response.strip()
        cand = re.sub(r"^```(?:json|JSON)?\s*", "", cand)
        cand = re.sub(r"\s*```$", "", cand).strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False

    if inst_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter", "SECTION")).strip()
        num_sec = int(kw.get("num_sections", 1))
        sections = re.split(rf"\s?{re.escape(splitter)}\s?\d+\s?", response)
        # First split element is text before Section 1
        actual = len(sections) - 1
        return actual >= num_sec

    if inst_id == "detectable_format:number_bullet_lists":
        target = int(kw.get("num_bullets", 1))
        b_star = re.findall(r"^\s*\*\s+.*$", response, flags=re.MULTILINE)
        b_dash = re.findall(r"^\s*-\s+.*$", response, flags=re.MULTILINE)
        return (len(b_star) + len(b_dash)) == target

    if inst_id == "detectable_format:title":
        titles = re.findall(r"<<([^\n<>]+)>>", response)
        return any(t.strip() for t in titles)

    if inst_id == "keywords:existence":
        req = kw.get("keywords", []) or []
        return all(bool(re.search(re.escape(str(w)), response, flags=re.IGNORECASE)) for w in req)

    if inst_id == "keywords:forbidden_words":
        forb = kw.get("forbidden_words", []) or []
        return all(not bool(re.search(rf"\b{re.escape(str(w))}\b", response, flags=re.IGNORECASE)) for w in forb)

    if inst_id == "keywords:frequency":
        word = str(kw.get("keyword", ""))
        freq = int(kw.get("frequency", 1))
        rel = kw.get("relation", "at least")
        cnt = len(re.findall(re.escape(word), response, flags=re.IGNORECASE))
        return _compare_relation(cnt, freq, rel)

    if inst_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", "")).lower()
        freq = int(kw.get("let_frequency", 1))
        rel = kw.get("let_relation", "at least")
        cnt = response.lower().count(letter) if letter else 0
        return _compare_relation(cnt, freq, rel)

    if inst_id == "language:response_language":
        expected = str(kw.get("language", "en")).lower()
        detected = _detect_lang(response).lower()
        if expected.startswith("zh") and detected.startswith("zh"):
            return True
        return detected == expected or detected.startswith(expected + "-")

    if inst_id == "change_case:english_capital":
        has_alpha = any(c.isalpha() for c in response)
        return has_alpha and response.isupper()

    if inst_id == "change_case:english_lowercase":
        has_alpha = any(c.isalpha() for c in response)
        return has_alpha and response.islower()

    if inst_id == "change_case:capital_word_frequency":
        freq = int(kw.get("capital_frequency", 1))
        rel = kw.get("capital_relation", "at least")
        words = re.findall(r"\b[A-Za-z]+\b", response)
        cap_cnt = sum(1 for w in words if w.isupper())
        return _compare_relation(cap_cnt, freq, rel)

    if inst_id == "combination:repeat_prompt":
        prompt_to_repeat = str(kw.get("prompt_to_repeat", "")).strip()
        return response.strip().lower().startswith(prompt_to_repeat.lower())

    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in response.split("******")]
        valid = [p for p in parts if p]
        return len(parts) == 2 and len(valid) == 2 and valid[0].lower() != valid[1].lower()

    if inst_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip().lower()
        r_clean = response.strip().strip('"').strip("'").lower()
        return r_clean.endswith(phrase)

    if inst_id == "startend:quotation":
        r_trim = response.strip()
        return len(r_trim) >= 2 and r_trim.startswith('"') and r_trim.endswith('"')

    return False


def _loose_variants(response: str) -> list[str]:
    """Official IFEval loose transformation grid (remove markdown `*`, drop first line, drop last line)."""
    r = response.strip()
    lines = r.split("\n")
    r_drop_first = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
    r_drop_last = "\n".join(lines[:-1]).strip() if len(lines) > 1 else ""
    r_drop_both = "\n".join(lines[1:-1]).strip() if len(lines) > 2 else ""

    base_cands = [r, r_drop_first, r_drop_last, r_drop_both]
    out: list[str] = []
    for c in base_cands:
        out.append(c)
        out.append(c.replace("*", ""))
    # Deduplicate while preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def grade_ifeval_item(
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
    raw_response: str,
) -> dict[str, Any]:
    resp = _strip_thinking(raw_response)
    variants = _loose_variants(resp)

    strict_results: list[bool] = []
    loose_results: list[bool] = []
    for iid, kw in zip(instruction_id_list, kwargs_list):
        s_ok = bool(resp) and check_single_instruction(iid, kw, resp)
        l_ok = any(bool(v) and check_single_instruction(iid, kw, v) for v in variants)
        strict_results.append(s_ok)
        loose_results.append(l_ok)

    return {
        "prompt_strict": all(strict_results),
        "prompt_loose": all(loose_results),
        "inst_strict": strict_results,
        "inst_loose": loose_results,
    }
