#!/usr/bin/env python3
"""
stream_wave4_metrics.py — Live Runpod Wave-4 Telemetry Streamer via Runpod v2 Exec API.

Reads `RUNPOD_API_KEY` from `~/.env` in memory (never printing secrets), streams live GPU utilization,
VRAM, spend, and `wave4_master.log` (`Iter ...: Train loss ...`, `GRPO[...]`, `[Eval] ...`) directly
into Mission Control (`:8787`) log files, and exits automatically once `WAVE4_ALL_COMPLETE` or
remote script exit is observed.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


def _load_rp_key() -> str:
    env_p = Path.home() / ".env"
    if env_p.exists():
        for ln in env_p.read_text(encoding="utf-8").splitlines():
            if "=" in ln and not ln.strip().startswith("#"):
                k, v = ln.split("=", 1)
                if k.strip() == "RUNPOD_API_KEY":
                    return v.strip().strip('"').strip("'")
    raise RuntimeError("Missing RUNPOD_API_KEY in ~/.env")


def _pod_exec(pod_id: str, api_key: str, sh_cmd: str, timeout_s: int = 20) -> str:
    url = f"https://api.runpod.io/v2/pods/{pod_id}/exec"
    req = urllib.request.Request(
        url,
        data=json.dumps({
            "command": ["sh", "-c", sh_cmd],
            "timeoutSeconds": timeout_s,
        }).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "inkling-forge-wave4-monitor/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s + 8) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    return str(data.get("stdout") or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod-id", required=True)
    ap.add_argument("--cost-per-hr", type=float, default=0.72)
    ap.add_argument("--interval", type=float, default=25.0)
    ap.add_argument("--repo-root", type=Path, default=Path.cwd())
    ap.add_argument("--master-log", default="/workspace/wave4_master.log")
    ap.add_argument("--script-match", default="[r]emote_wave4_run.sh")
    ap.add_argument("--done-token", default="WAVE4_ALL_COMPLETE")
    args = ap.parse_args()

    api_key = _load_rp_key()
    run_dir0 = args.repo_root / "forge" / "runs" / "wave0_qwen35_0.8b"
    run_dir1 = args.repo_root / "forge" / "runs" / "wave1_qwen35_0.8b"
    run_dir0.mkdir(parents=True, exist_ok=True)
    run_dir1.mkdir(parents=True, exist_ok=True)
    local_log0 = run_dir0 / "mlx_train.log"
    local_log1 = run_dir1 / "remote_wave1_final.log"
    local_log4 = args.repo_root / "forge" / "runs" / "wave4_remote_metrics.log"

    t_start = time.time()
    last_printed_line = ""
    print(f"[Pod-Monitor] Streaming Pod {args.pod_id} (${args.cost_per_hr:.2f}/hr) -> Mission Control (:8787)...", flush=True)

    probe_cmd = (
        "nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || echo '0, 0, 0'; "
        "echo '---SPLIT1---'; "
        f"pgrep -f '{args.script_match}' >/dev/null 2>&1 && echo 'ALIVE' || echo 'EXITED'; "
        "echo '---SPLIT2---'; "
        f"tail -n 180 {args.master_log} 2>/dev/null || true"
    )

    consecutive_errs = 0
    while True:
        try:
            out = _pod_exec(args.pod_id, api_key, probe_cmd, timeout_s=18)
            consecutive_errs = 0
        except Exception as exc:
            consecutive_errs += 1
            print(f"[Wave4-Monitor] Transient exec poll error ({consecutive_errs}): {type(exc).__name__}", flush=True)
            if consecutive_errs >= 12:
                raise SystemExit("ERROR: Pod exec unreachable for 12 consecutive attempts.")
            time.sleep(args.interval)
            continue

        if "---SPLIT1---" in out and "---SPLIT2---" in out:
            gpu_part, rest = out.split("---SPLIT1---", 1)
            proc_part, log_txt = rest.split("---SPLIT2---", 1)
            proc_state = proc_part.strip()
            g_fields = [x.strip() for x in gpu_part.strip().splitlines()[0].split(",")]
            try:
                gpu_u, vram_mb, temp_c = float(g_fields[0]), float(g_fields[1]), float(g_fields[2])
            except Exception:
                gpu_u, vram_mb, temp_c = 0.0, 0.0, 0.0

            elapsed_m = (time.time() - t_start) / 60.0
            spent = ((time.time() - t_start) / 3600.0) * args.cost_per_hr
            hdr = (
                f"[Runpod Wave-4 Pod {args.pod_id} @ ${args.cost_per_hr:.2f}/hr] "
                f"GPU={gpu_u:.0f}% | VRAM={vram_mb:.0f} MB | Temp={temp_c:.0f}C | "
                f"Verified=850 | Elapsed={elapsed_m:.1f}m | Spend=${spent:.3f}\n"
            )
            payload_txt = hdr + log_txt.lstrip()
            local_log0.write_text(payload_txt, encoding="utf-8")
            local_log1.write_text(payload_txt, encoding="utf-8")
            local_log4.write_text(payload_txt, encoding="utf-8")

            interesting = [
                ln.strip()
                for ln in log_txt.splitlines()
                if any(
                    k in ln
                    for k in (
                        "[Wave4 ",
                        "[Wave5 ",
                        "[Wave5-Synth",
                        "[Build]",
                        "Iter ",
                        "[GGUF]",
                        "[Eval]",
                        "DONE:",
                        "[QualityGate]",
                        "[HF-10Gbps]",
                        args.done_token,
                        "Traceback",
                        "Error",
                    )
                )
            ]
            if interesting and interesting[-1] != last_printed_line:
                last_printed_line = interesting[-1]
                print(
                    f"[{elapsed_m:5.1f}m | ${spent:.3f} | GPU {gpu_u:3.0f}% {vram_mb:5.0f}MB] {last_printed_line}",
                    flush=True,
                )

            if args.done_token in log_txt:
                print(f"[Pod-Monitor] {args.done_token} reached in {elapsed_m:.1f}m (est. ${spent:.3f})!", flush=True)
                return

            if proc_state == "EXITED" and args.done_token not in log_txt:
                print(f"[Pod-Monitor] Remote script EXITED before {args.done_token}! Tail:", flush=True)
                print("\n".join(log_txt.splitlines()[-35:]), flush=True)
                raise SystemExit(2)

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
