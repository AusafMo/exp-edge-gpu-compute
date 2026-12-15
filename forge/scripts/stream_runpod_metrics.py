#!/usr/bin/env python3
"""
stream_runpod_metrics.py — Zero-GPU Local Telemetry Bridge from Runpod Pod -> Local SwanLab (:5092),
                           Local Offline W&B (`./wandb`), and `inkling-forge` Mission Control (:8787).

Polls `/workspace/train.log` + `nvidia-smi` on the remote Runpod Pod via SSH every 2.5s:
  1. Logs every `METRIC_JSON:` step + GPU % + VRAM MB + cumulative `$` cost into BOTH:
     - Local `SwanLab` (`./swanlog` -> live at `http://127.0.0.1:5092`)
     - Official `wandb` (`mode="offline"` -> `./wandb`, or online if `WANDB_API_KEY` is present)
  2. Mirrors `/workspace/train.log` to `forge/runs/wave0_qwen35_0.8b/mlx_train.log` so
     `http://127.0.0.1:8787` (`inkling-forge · Mission Control`) renders the live SVG loss curve!
  3. Exits cleanly once `TRAIN_COMPLETE_SAVED_ADAPTER` (or fatal traceback) appears.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod-id", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--key", default=os.path.expanduser("~/.ssh/runpod_personal"))
    ap.add_argument("--cost-per-hr", type=float, default=0.57)
    ap.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = ap.parse_args()

    run_dir = args.repo_root / "forge" / "runs" / "wave0_qwen35_0.8b"
    run_dir.mkdir(parents=True, exist_ok=True)
    local_log = run_dir / "mlx_train.log"

    # Initialize both SwanLab (live local :5092 web UI) and W&B (offline or online if key set)
    import swanlab
    import wandb

    swan_run = swanlab.init(
        project="inkling-forge",
        experiment_name=f"qwen3.5-0.8b-runpod-{args.pod_id}",
        logdir=str(args.repo_root / "swanlog"),
        mode="local",
        config={
            "student": "Qwen/Qwen3.5-0.8B",
            "teacher": "Inkling-2-Mini (2.4bpw + DSpark)",
            "gpu": "NVIDIA RTX PRO 4000 Blackwell (24GB)",
            "cost_per_hr": args.cost_per_hr,
            "loss_mask_packets": True,
            "lora_rank": 16,
            "epochs": 5,
        },
    )

    wb_mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
    wb_run = wandb.init(
        project="inkling-forge",
        name=f"qwen3.5-0.8b-runpod-{args.pod_id}",
        dir=str(args.repo_root),
        mode=wb_mode,
        config={
            "student": "Qwen/Qwen3.5-0.8B",
            "gpu": "NVIDIA RTX PRO 4000 Blackwell (24GB)",
            "loss_mask_packets": True,
        },
    )

    seen_steps: set[tuple[int, str]] = set()
    t_start = time.time()

    ssh_base = [
        "ssh",
        "-i",
        args.key,
        "-o",
        f"HostKeyAlias=runpod-{args.pod_id}",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=8",
        "-p",
        str(args.port),
        f"root@{args.host}",
    ]

    print(f"[Monitor] Streaming live Runpod metrics -> SwanLab (:5092), W&B ({wb_mode}), Mission Control (:8787)", flush=True)
    while True:
        cmd = ssh_base + [
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || echo '0, 0, 0'; "
            "echo '---LOG_SPLIT---'; "
            "cat /workspace/train.log 2>/dev/null || true"
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and "---LOG_SPLIT---" in res.stdout:
            gpu_line, log_txt = res.stdout.split("---LOG_SPLIT---", 1)
            parts = [p.strip() for p in gpu_line.strip().splitlines()[0].split(",")]
            try:
                gpu_util = float(parts[0])
                vram_mb = float(parts[1])
                gpu_temp = float(parts[2])
            except Exception:
                gpu_util, vram_mb, gpu_temp = 0.0, 0.0, 0.0

            spent_usd = round(((time.time() - t_start) / 3600.0) * args.cost_per_hr, 4)
            header = (
                f"[Runpod Pod {args.pod_id} · RTX PRO 4000 Blackwell 24GB @ ${args.cost_per_hr:.2f}/hr] "
                f"GPU={gpu_util:.0f}% | VRAM={vram_mb:.0f} MB | Temp={gpu_temp:.0f}C | Spend=${spent_usd:.4f}\n"
            )
            local_log.write_text(header + log_txt.lstrip(), encoding="utf-8")

            for ln in log_txt.splitlines():
                if ln.startswith("METRIC_JSON: "):
                    try:
                        m = json.loads(ln[len("METRIC_JSON: "):])
                        step = int(m["step"])
                        kind = "eval" if "eval_loss" in m else "train"
                        if (step, kind) not in seen_steps:
                            seen_steps.add((step, kind))
                            metrics = {
                                "gpu/util_pct": gpu_util,
                                "gpu/vram_mb": vram_mb,
                                "gpu/temp_c": gpu_temp,
                                "billing/cumulative_usd": spent_usd,
                            }
                            for k in ("loss", "eval_loss", "learning_rate", "grad_norm", "epoch"):
                                if k in m:
                                    metrics[f"train/{k}"] = m[k]
                            swanlab.log(metrics, step=step)
                            wandb.log(metrics, step=step)
                            print(f"  [Step {step:02d}] {metrics}", flush=True)
                    except Exception:
                        pass

            if "TRAIN_COMPLETE_SAVED_ADAPTER" in log_txt:
                print("[Monitor] Remote training completed cleanly!", flush=True)
                break
            if "Traceback (most recent call last):" in log_txt and "TRAIN_COMPLETE" not in log_txt:
                # Check if python process already exited
                chk = subprocess.run(ssh_base + ["pgrep -f remote_train_qwen35.py >/dev/null && echo ALIVE || echo DEAD"], capture_output=True, text=True)
                if "DEAD" in chk.stdout:
                    print("[Monitor] Remote trainer exited with error:\n" + log_txt[-1500:], flush=True)
                    swan_run.finish()
                    wb_run.finish()
                    sys.exit(1)

        time.sleep(2.5)

    swan_run.finish()
    wb_run.finish()


if __name__ == "__main__":
    main()
