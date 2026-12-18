#!/usr/bin/env python3
"""
run_pinned_wallclock.py — Reproducible matched-cache wall-clock protocol for the
6-benchmark industry suite.

Protocol:
  1. Warm-up run (timed run NOT used): runs `inkling-forge bench-industry` once
     with a chosen cache file so all search queries encountered by this model are
     populated into the cache.
  2. Record SHA-256 of the cache. Save a frozen copy in --out-dir.
  3. Run the same benchmark --repeats times with `--cache-read-only
     --cache-sha256 <hash>`; any cache miss or cache mutation aborts the run.
  4. Report per-run `total_elapsed_s`, split timings, completion-token totals,
     and median/min/max wall-clock time in `wallclock_summary.json`.

Usage (from any directory; `--` passes remaining bench-industry flags through):

  python forge/scripts/run_pinned_wallclock.py \
    --label "Inkling-2-Distill-Qwen3.5-2B-v4" --slug inkling_2b_v4 \
    --engine-url http://127.0.0.1:18081 --daemon-url http://127.0.0.1:18080 \
    --cache-path bench/wiki_wallclock_cache.json \
    --out-dir bench/wallclock_out --repeats 3 -- --frames-n 150
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cmd(cmd: list[str], log_path: Path) -> float:
    env = os.environ.copy()
    forge_src = str(REPO_ROOT / "forge" / "src")
    env["PYTHONPATH"] = forge_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    t0 = time.perf_counter()
    with log_path.open("wb") as log:
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise SystemExit(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n" + "\n".join(tail))
    return elapsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--cache-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--engine-url", default="http://127.0.0.1:8081")
    ap.add_argument("--daemon-url", default="http://127.0.0.1:8080")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--extra-args", default="", help="Extra flags passed to bench-industry (shell-quoted)")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.cache_path
    if not cache_path.is_absolute():
        cache_path = (REPO_ROOT / cache_path).resolve() if (REPO_ROOT / cache_path).exists() else Path.cwd() / cache_path
    extra = shlex.split(args.extra_args)

    def cmd_for(out_json: Path, cache_args: list[str]) -> list[str]:
        cmd = [
            sys.executable, "-m", "inkling_forge.cli", "bench-industry",
            "--label", args.label,
            "--slug", args.slug,
            "--engine-url", args.engine_url,
            "--daemon-url", args.daemon_url,
            "--out-json", str(out_json),
            "--submissions-dir", str(out_dir / "submissions"),
            "--cache-path", str(cache_path),
            "--workers", str(args.workers),
            *cache_args,
            *extra,
        ]
        return cmd

    print(f"[Wallclock] Warm-up run to populate pinned cache: {cache_path}", flush=True)
    warm_elapsed = run_cmd(cmd_for(out_dir / "warmup.json", []), out_dir / "warmup.log")
    if not cache_path.exists():
        raise SystemExit(f"warm-up did not create cache file: {cache_path}")
    cache_hash = sha256_file(cache_path)
    frozen = out_dir / f"pinned_cache_{cache_hash[:12]}.json"
    shutil.copyfile(cache_path, frozen)
    print(f"[Wallclock] Cache SHA-256 = {cache_hash} ({frozen.name}); warm-up wall={warm_elapsed:.1f}s", flush=True)

    runs: list[dict[str, Any]] = []
    for i in range(1, args.repeats + 1):
        out_json = out_dir / f"run_{i}.json"
        print(f"[Wallclock] Timed run {i}/{args.repeats} ...", flush=True)
        elapsed = run_cmd(
            cmd_for(out_json, ["--cache-read-only", "--cache-sha256", cache_hash]),
            out_dir / f"run_{i}.log",
        )
        after = sha256_file(cache_path)
        if after != cache_hash:
            raise SystemExit(f"pinned cache mutated during timed run {i}: {after} != {cache_hash}")
        summary = json.loads(out_json.read_text(encoding="utf-8"))
        splits = summary.get("splits", {})
        split_elapsed = round(sum(float(v.get("elapsed_s", 0.0)) for v in splits.values() if isinstance(v, dict)), 1)
        completion_tokens = 0
        for v in splits.values():
            if isinstance(v, dict) and "mean_completion_tokens" in v and "n" in v:
                completion_tokens += int(round(float(v["mean_completion_tokens"]) * int(v["n"])))
        runs.append(
            {
                "run": i,
                "wall_s": round(elapsed, 1),
                "total_elapsed_s": summary.get("total_elapsed_s"),
                "split_elapsed_sum_s": split_elapsed,
                "macro_avg_pct": summary.get("industry_macro_avg_pct"),
                "completion_tokens": completion_tokens,
            }
        )

    wall_values = [r["wall_s"] for r in runs]
    summary = {
        "label": args.label,
        "slug": args.slug,
        "cache_path": str(cache_path),
        "cache_sha256": cache_hash,
        "frozen_cache_copy": str(frozen),
        "warmup_wall_s": round(warm_elapsed, 1),
        "repeats": args.repeats,
        "runs": runs,
        "wall_s_median": round(statistics.median(wall_values), 1),
        "wall_s_min": min(wall_values),
        "wall_s_max": max(wall_values),
        "total_elapsed_s_median": round(
            statistics.median([float(r["total_elapsed_s"] or 0) for r in runs]), 1
        ),
        "protocol": "warm cache once, freeze sha256, read-only timed repeats; cache miss or mutation aborts",
    }
    (out_dir / "wallclock_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[Wallclock] Wrote {out_dir / 'wallclock_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
