#!/usr/bin/env python3
"""
run_rechen_ab.py — Evaluates 100% Phone-Direct C-TLS Wikitext+Tables Search
(zero Firecrawl) and Rechen-C Q64 Exact Rational + Fail-Closed Grounding/Fit Audit.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_sota_eval as E


def main():
    with open(E.DATASET_PATH, "r", encoding="utf-8") as f:
        ds = json.load(f)

    E.select_model("qwen")
    summary = {}

    for bname in ("simpleqa", "gsm8k"):
        hits = 0
        times = []
        print(f"\n=== [PHONE-DIRECT C + RECHEN-Q64] {bname.upper()} (N=10) ===", flush=True)
        for i, item in enumerate(ds[bname][:10]):
            pred, ms, tools = E.run_mgpu_agent(bname, item["question"], search_mode="phone")
            gold = item["answer"]
            if bname == "simpleqa":
                ok = E.grade_simpleqa(pred, gold)
                short = pred.replace("\n", " ")[-75:]
            else:
                ok, short = E.grade_gsm8k(pred, gold)
            hits += int(ok)
            times.append(ms)
            parts = []
            for t in tools:
                tag = t.get("audit") or t.get("provider") or ""
                parts.append(f"{t['type']}({tag}):{t.get('ms', 0):.2f}ms")
            tdesc = ",".join(parts) or "none"
            status = "PASS" if ok else "FAIL"
            print(
                f"  [{i+1:02d}/10] gold={gold!r} | {status} ({ms/1000:.1f}s [{tdesc}], {short!r})",
                flush=True,
            )
        acc = hits * 10.0
        avg_s = sum(times) / len(times) / 1000.0
        summary[bname] = {"hits": hits, "acc_pct": acc, "avg_s": round(avg_s, 2)}
        print(
            f"==> {bname.upper()} PHONE-DIRECT + RECHEN-Q64: {hits}/10 ({acc:.1f}%, avg {avg_s:.2f}s)",
            flush=True,
        )

    out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rechen_phone_direct_results.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
