"""
ifeval_verifier.py — IFEval grader backed by vendored Google Research
`instruction_following_eval` code (Apache-2.0).

The previous homegrown re-implementation had small but measurable disagreements with
the official checker (sentence/word tokenization, `langdetect` checks on case
constraints, paragraph separator handling, placeholder/highlight regexes). This
module runs the official instruction classes directly, while keeping the same
`grade_ifeval_item(...)` API for the rest of inkling-forge.

Two reproducibility/correctness pinning changes relative to a verbatim upstream run:
  * `langdetect` is seeded deterministically (`DetectorFactory.seed = 0`); upstream
    leaves it unseeded, so borderline language detections can swing scores by ~0.2-0.4 pts.
  * `keywords:letter_frequency` accepts single-character non-alpha `letter` values
    ('!', '#') as specified by the dataset; upstream samples a random ASCII letter
    for those items, which makes their result nondeterministic. (Patched in
    `official_ifeval/instructions.py`; documented in `bench/industry/GRADER_VALIDATION.md`.)
"""

from __future__ import annotations

from typing import Any

try:  # Official IFEval uses langdetect for language + English-case checks.
    import langdetect  # noqa: F401
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
except Exception:  # pragma: no cover - dependency is declared in pyproject.toml
    pass

from .official_ifeval import instructions_registry


def _strip_thinking(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def _make_instruction(inst_id: str, kwargs: dict[str, Any] | None):
    instruction_cls = instructions_registry.INSTRUCTION_DICT[inst_id]
    instruction = instruction_cls(inst_id)
    instruction.build_description(**(kwargs or {}))
    return instruction


def check_single_instruction(inst_id: str, kwargs: dict[str, Any], response: str) -> bool:
    """Run one official IFEval instruction check on a response string."""
    instruction = _make_instruction(inst_id, kwargs)
    return bool(instruction.check_following(response))


def _loose_variants(response: str) -> list[str]:
    """Exact official IFEval loose-transformation grid."""
    r = response.split("\n")
    response_remove_first = "\n".join(r[1:]).strip()
    response_remove_last = "\n".join(r[:-1]).strip()
    response_remove_both = "\n".join(r[1:-1]).strip()
    revised_response = response.replace("*", "")
    revised_response_remove_first = response_remove_first.replace("*", "")
    revised_response_remove_last = response_remove_last.replace("*", "")
    revised_response_remove_both = response_remove_both.replace("*", "")
    return [
        response,
        revised_response,
        response_remove_first,
        response_remove_last,
        response_remove_both,
        revised_response_remove_first,
        revised_response_remove_last,
        revised_response_remove_both,
    ]


def grade_ifeval_item(
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
    raw_response: str,
) -> dict[str, Any]:
    """Grade one response with the official strict and loose IFEval checkers.

    Thinking content before `</think>` is stripped first, matching the rest of the
    inkling-forge harness (the official CLI itself would grade the raw string).
    Instructions are constructed once per strict/loose pass, matching upstream.
    """
    resp = _strip_thinking(raw_response)
    variants = _loose_variants(resp)

    strict_instrs = [_make_instruction(i, k) for i, k in zip(instruction_id_list, kwargs_list)]
    strict_results = [bool(resp) and bool(instr.check_following(resp)) for instr in strict_instrs]

    loose_instrs = [_make_instruction(i, k) for i, k in zip(instruction_id_list, kwargs_list)]
    loose_results = [
        any(bool(v) and bool(instr.check_following(v)) for v in variants) for instr in loose_instrs
    ]

    return {
        "prompt_strict": all(strict_results),
        "prompt_loose": all(loose_results),
        "inst_strict": strict_results,
        "inst_loose": loose_results,
    }
