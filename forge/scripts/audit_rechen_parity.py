#!/usr/bin/env python3
"""
audit_rechen_parity.py — Compare the Python `_eval_rechen_expr_str` fallback with
the C daemon `/api/calc` Rechen engine across committed training expressions plus
a deterministic synthetic arithmetic corpus.

Usage:
  python3 forge/scripts/audit_rechen_parity.py --daemon-url http://127.0.0.1:18099
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "forge" / "src"))
from inkling_forge.bench_industry import _eval_rechen_expr_str  # noqa: E402


def post_calc(daemon_url: str, expr: str) -> dict[str, Any]:
    data = json.dumps({"expr": expr}).encode()
    req = urllib.request.Request(
        f"{daemon_url.rstrip('/')}/api/calc",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode())


def training_calc_expressions() -> list[str]:
    out: list[str] = []
    for path in sorted((REPO_ROOT / "forge" / "data").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            for m in d.get("messages") or []:
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    if fn.get("name") != "calc":
                        continue
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    e = (args or {}).get("expression")
                    if e:
                        out.append(str(e).strip())
    return sorted(set(out))


def synthetic_expressions(seed: int = 42, n: int = 400) -> list[str]:
    rng = random.Random(seed)
    exprs: list[str] = []
    for _ in range(n):
        a = rng.randint(1, 2000)
        b = rng.randint(1, 500)
        c = rng.randint(1, 50)
        d = rng.choice([2, 3, 4, 5, 8, 10, 25, 100])
        form = rng.randrange(7)
        if form == 0:
            exprs.append(f"({a} - {b}) / {d}")
        elif form == 1:
            exprs.append(f"{a} * {d} + {b}")
        elif form == 2:
            exprs.append(f"{a} / {c} + {b} / {d}")
        elif form == 3:
            exprs.append(f"({a} + {b}) * ({c} - {d})")
        elif form == 4:
            exprs.append(f"{a} // {c} + {d}")
        elif form == 5:
            exprs.append(f"{rng.randint(0, 100)}.{rng.randint(0, 99)} * {d}")
        else:
            exprs.append(f"({a} + {b} - {c}) / ({d} * 2)")
    return exprs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--daemon-url", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    corpus = [("training", e) for e in training_calc_expressions()]
    corpus += [("synthetic", e) for e in synthetic_expressions()]

    checked = 0
    mismatches = []
    c_errors = []
    for kind, expr in corpus:
        py = _eval_rechen_expr_str(expr)
        try:
            c_res = post_calc(args.daemon_url, expr)
        except Exception as e:
            c_errors.append({"expr": expr, "error": repr(e)})
            continue
        c_ok = bool(c_res.get("ok"))
        c_val = str(c_res.get("val") or "")
        if not c_ok:
            c_val = "error: invalid arithmetic expression"
        checked += 1
        if py != c_val:
            mismatches.append({"kind": kind, "expr": expr, "python": py, "c_daemon": c_val})

    report = {
        "checked": checked,
        "training_expressions": len({e for k, e in corpus if k == "training"}),
        "synthetic_expressions": len({e for k, e in corpus if k == "synthetic"}),
        "mismatches": len(mismatches),
        "daemon_errors": len(c_errors),
        "mismatch_examples": mismatches[:30],
        "daemon_error_examples": c_errors[:10],
    }
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
