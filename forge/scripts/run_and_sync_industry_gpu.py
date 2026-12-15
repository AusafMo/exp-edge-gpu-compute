#!/usr/bin/env python3
"""
run_and_sync_industry_gpu.py — Pushes updated `remote_industry_bench.sh` + `forge_src` + `0600` `.hf_tok`
                               (tiny <150 KB control scripts), launches the 10 Gbps HF-accelerated
                               4-model x 6-benchmark CUDA GPU run, and syncs `bench_out` continuously.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def _read_hf_tok() -> str:
    env_p = Path.home() / ".env"
    for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip().startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--key", default=os.path.expanduser("~/.ssh/runpod_personal"))
    ap.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = ap.parse_args()

    ssh_opts = [
        "-i", args.key,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        "-o", "IPQoS=none",
        "-o", "ServerAliveInterval=20",
    ]
    ssh_cmd = ["ssh", *ssh_opts, "-p", str(args.port), f"root@{args.host}"]

    root = args.repo_root
    local_out = root / "bench" / "industry"
    local_out.mkdir(parents=True, exist_ok=True)

    # Push tiny (<60 KB) updated python/bash scripts + ephemeral 0600 .hf_tok
    tok = _read_hf_tok()
    assert tok, "Missing HF_TOKEN in ~/.env"
    subprocess.run(
        [*ssh_cmd, "umask 077 && cat > /workspace/.hf_tok && chmod 600 /workspace/.hf_tok"],
        input=tok.encode("utf-8"),
        check=True,
    )
    subprocess.run(
        [*ssh_cmd, "cat > /workspace/remote_industry_bench.sh && chmod +x /workspace/remote_industry_bench.sh"],
        input=(root / "forge" / "scripts" / "remote_industry_bench.sh").read_bytes(),
        check=True,
    )
    # Sync updated forge_src (<50 KB gzipped)
    tar_src = subprocess.run(
        ["tar", "-czf", "-", "-C", str(root / "forge" / "src"), "inkling_forge"],
        capture_output=True,
        check=True,
    )
    subprocess.run(
        [*ssh_cmd, "mkdir -p /workspace/forge_src && tar --no-same-owner -xzf - -C /workspace/forge_src"],
        input=tar_src.stdout,
        check=True,
    )

    seed_cache = root / "bench" / "wiki_search_cache.json"
    if seed_cache.exists():
        subprocess.run(
            [*ssh_cmd, "mkdir -p /workspace/bench_out && cat > /workspace/bench_out/wiki_search_cache.json"],
            input=seed_cache.read_bytes(),
            check=True,
        )

    subprocess.run(
        [
            *ssh_cmd,
            "pkill -f remote_industry_bench.sh 2>/dev/null || true; "
            "nohup bash /workspace/remote_industry_bench.sh >/workspace/industry_bench.log 2>&1 </dev/null & "
            "sleep 1 && pgrep -af remote_industry_bench.sh",
        ],
        check=True,
    )
    print("[Launch] remote_industry_bench.sh running on 16-slot CUDA GPU + 10 Gbps HF uplink!", flush=True)

    seen_lines = 0
    while True:
        time.sleep(15)
        r = subprocess.run(
            [*ssh_cmd, "cat /workspace/industry_bench.log 2>/dev/null || true"],
            capture_output=True,
            text=True,
        )
        lines = r.stdout.splitlines()
        if len(lines) > seen_lines:
            for ln in lines[seen_lines:]:
                print(f"[Pod] {ln}", flush=True)
            seen_lines = len(lines)

        pull = subprocess.run(
            [*ssh_cmd, "tar -czf - -C /workspace/bench_out --exclude='wiki_search_cache.json' . 2>/dev/null"],
            capture_output=True,
        )
        if pull.returncode == 0 and pull.stdout:
            ex = subprocess.Popen(["tar", "-xzf", "-", "-C", str(local_out)], stdin=subprocess.PIPE)
            ex.communicate(pull.stdout)

        if any("INDUSTRY_BENCH_ALL_COMPLETE" in ln for ln in lines):
            (local_out / "industry_bench.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
            print("[Complete] All 4 models x 6 industry splits finished & synced!", flush=True)
            return

        alive = subprocess.run(
            [*ssh_cmd, "pgrep -f remote_industry_bench.sh >/dev/null && echo ALIVE || echo DEAD"],
            capture_output=True,
            text=True,
        )
        if "DEAD" in alive.stdout:
            r2 = subprocess.run([*ssh_cmd, "cat /workspace/industry_bench.log"], capture_output=True, text=True)
            (local_out / "industry_bench.log").write_text(r2.stdout, encoding="utf-8")
            if "INDUSTRY_BENCH_ALL_COMPLETE" in r2.stdout:
                pull2 = subprocess.run(
                    [*ssh_cmd, "tar -czf - -C /workspace/bench_out --exclude='wiki_search_cache.json' ."],
                    capture_output=True,
                )
                if pull2.returncode == 0 and pull2.stdout:
                    ex = subprocess.Popen(["tar", "-xzf", "-", "-C", str(local_out)], stdin=subprocess.PIPE)
                    ex.communicate(pull2.stdout)
                print("[Complete] All 4 models x 6 industry splits finished & synced!", flush=True)
                return
            print("[Error] remote_industry_bench.sh exited:\n" + "\n".join(r2.stdout.splitlines()[-40:]), flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
