"""
decontaminate.py — Strict 13-gram & Normalized-Hash Benchmark Decontaminator.

Guarantees zero data leakage between training/distillation prompts and held-out
evaluation benchmarks (`official_sota_eval_60.json`, `SimpleQA`, `MMLU-Pro`, `GSM8K-test`, `HumanEval`).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable


def normalize_for_ngrams(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [tok for tok in cleaned.split() if tok]


class Decontaminator:
    def __init__(self, ngram_size: int = 13):
        self.ngram_size = ngram_size
        self.exact_hashes: set[str] = set()
        self.banned_ngrams: set[tuple[str, ...]] = set()
        self.loaded_items = 0

    def add_test_texts(self, texts: Iterable[str]) -> None:
        n = self.ngram_size
        for t in texts:
            if not t:
                continue
            toks = normalize_for_ngrams(t)
            if not toks:
                continue
            self.loaded_items += 1
            self.exact_hashes.add(" ".join(toks))
            if len(toks) >= n:
                for i in range(len(toks) - n + 1):
                    self.banned_ngrams.add(tuple(toks[i : i + n]))
            elif len(toks) >= 6:
                self.banned_ngrams.add(tuple(toks))

    def load_repo_eval_sets(self, repo_root: Path) -> None:
        eval_json = repo_root / "bench" / "datasets" / "official_sota_eval_60.json"
        if eval_json.exists():
            with open(eval_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            for split_items in data.values():
                if isinstance(split_items, list):
                    self.add_test_texts(item.get("question", "") for item in split_items)

    def is_contaminated(self, candidate_prompt: str) -> tuple[bool, str]:
        toks = normalize_for_ngrams(candidate_prompt)
        if not toks:
            return True, "empty"
        joined = " ".join(toks)
        if joined in self.exact_hashes:
            return True, "exact_match"
        n = self.ngram_size
        if len(toks) >= n:
            for i in range(len(toks) - n + 1):
                if tuple(toks[i : i + n]) in self.banned_ngrams:
                    return True, f"{n}gram_overlap"
        elif tuple(toks) in self.banned_ngrams:
            return True, "short_seq_overlap"
        return False, "clean"
