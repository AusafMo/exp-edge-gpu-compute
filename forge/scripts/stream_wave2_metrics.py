#!/usr/bin/env python3
"""
stream_wave2_metrics.py — Live Runpod Wave-2 Telemetry Streamer (Multi-Turn Search-R1 Verifier +
                          All-Linear r=64 SFT + On-Policy Multi-Turn GRPO) -> TensorBoard (:5092)
                          & Mission Control (:8787).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod-id", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--key", default=os.path.expanduser("~/.ssh/runpod_personal"))
    ap.add_argument("--cost-per-hr", type=float, default=0.72)
    ap.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = ap.parse_args()

    run_dir = args.repo_root / "forge" / "runs" / "wave0_qwen35_0.8b"
    run_dir.mkdir(parents=True, exist_ok=True)
    local_log = run_dir / "mlx_train.log"
    w1_full_override = args.repo_root / "forge" / "runs" / "wave1_qwen35_0.8b" / "remote_wave1_final.log"
    local_verified = args.repo_root / "forge" / "data" / "wave2_multiturn_verified.jsonl"

    tb_writers = {
        "Qwen3.5-2B-v2": SummaryWriter(log_dir=str(args.repo_root / "forge" / "runs" / "tb" / "Inkling-2-Distill-Qwen3.5-2B-v2")),
        "Qwen3.5-0.8B-v2": SummaryWriter(log_dir=str(args.repo_root / "forge" / "runs" / "tb" / "Inkling-2-Distill-Qwen3.5-0.8B-v2")),
    }

    seen_metrics: set[tuple[str, int, str]] = set()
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
        "ConnectTimeout=10",
        "-p",
        str(args.port),
        f"root@{args.host}",
    ]

    print(f"[Wave2-Monitor] Streaming live Pod {args.pod_id} -> TensorBoard (:5092) & Mission Control (:8787)", flush=True)
    poll_idx = 0
    while True:
        poll_idx += 1
        cmd = ssh_base + [
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || echo '0, 0, 0'; "
            "echo '---SPLIT1---'; "
            "wc -l /workspace/wave2_multiturn_verified.jsonl 2>/dev/null || echo '0'; "
            "echo '---SPLIT2---'; "
            "tail -n 160 /workspace/wave2.log 2>/dev/null || true"
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and "---SPLIT1---" in res.stdout and "---SPLIT2---" in res.stdout:
            gpu_part, rest = res.stdout.split("---SPLIT1---", 1)
            ver_part, log_txt = rest.split("---SPLIT2---", 1)
            g_fields = [x.strip() for x in gpu_part.strip().splitlines()[0].split(",")]
            try:
                gpu_u, vram_mb, temp_c = float(g_fields[0]), float(g_fields[1]), float(g_fields[2])
            except Exception:
                gpu_u, vram_mb, temp_c = 0.0, 0.0, 0.0

            spent = round(((time.time() - t_start) / 3600.0) * args.cost_per_hr, 4)
            ver_cnt_str = ver_part.strip().split()[0] if ver_part.strip() else "0"

            hdr = (
                f"[Runpod Wave-2 Pod {args.pod_id} @ ${args.cost_per_hr:.2f}/hr] "
                f"GPU={gpu_u:.0f}% | VRAM={vram_mb:.0f} MB | Temp={temp_c:.0f}C | "
                f"MultiTurnVerified={ver_cnt_str} | Spend=${spent:.4f}\n"
            )
            local_log.write_text(hdr + log_txt.lstrip(), encoding="utf-8")
            if w1_full_override.exists():
                w1_full_override.write_text(hdr + log_txt.lstrip(), encoding="utf-8")

            if poll_idx % 6 == 0 and ver_cnt_str != "0" and "Post-Training Qwen/Qwen3.5-2B" not in log_txt:
                subprocess.run(
                    [
                        "scp",
                        "-q",
                        "-i",
                        args.key,
                        "-o",
                        f"HostKeyAlias=runpod-{args.pod_id}",
                        "-P",
                        str(args.port),
                        f"root@{args.host}:/workspace/wave2_multiturn_verified.jsonl",
                        str(local_verified),
                    ],
                    check=False,
                )

            for ln in log_txt.splitlines():
                if "METRIC_JSON: " in ln:
                    try:
                        m = json.loads(ln.split("METRIC_JSON: ", 1)[1].strip())
                        tag = m.get("model_tag", "Qwen3.5-2B-v2")
                        l_step = int(m.get("local_step", m["step"]))
                        kind = "eval" if "eval_loss" in m else ("grpo" if "grpo_reward" in m else "train")
                        if (tag, l_step, kind) not in seen_metrics:
                            seen_metrics.add((tag, l_step, kind))
                            w = tb_writers.get(tag)
                            if w is not None:
                                for k, tname in (
                                    ("loss", "train/loss"),
                                    ("eval_loss", "eval/loss"),
                                    ("grpo_reward", "rl/grpo_reward"),
                                    ("learning_rate", "train/lr"),
                                    ("grad_norm", "train/grad_norm"),
                                    ("vram_peak_mb", "gpu/vram_peak_mb"),
                                ):
                                    if k in m:
                                        w.add_scalar(tname, float(m[k]), l_step)
                                w.add_scalar("gpu/util_pct", gpu_u, l_step)
                                w.add_scalar("billing/cumulative_usd", spent, l_step)
                                w.flush()
                            msg_v = f"grpo_r={m['grpo_reward']}" if "grpo_reward" in m else f"loss={m.get('loss', m.get('eval_loss'))}"
                            print(f"  [{tag} step={l_step}] {msg_v} | VRAM={vram_mb:.0f}MB | ${spent:.4f}", flush=True)
                    except Exception:
                        pass

            if "WAVE2_ALL_COMPLETE" in log_txt:
                print(f"[Wave2-Monitor] WAVE2_ALL_COMPLETE! Total spend ~${spent:.4f}", flush=True)
                break

            if poll_idx % 4 == 0:
                chk = subprocess.run(
                    ssh_base + ["pgrep -f '[r]emote_wave2_' >/dev/null && echo ALIVE || echo DEAD"],
                    capture_output=True,
                    text=True,
                )
                if "DEAD" in chk.stdout and "WAVE2_ALL_COMPLETE" not in log_txt:
                    print("[Wave2-Monitor] Remote pipeline exited unexpectedly!\n" + log_txt[-2000:], flush=True)
                    for w in tb_writers.values():
                        w.close()
                    sys.exit(1)

        time.sleep(3.5)

    for w in tb_writers.values():
        w.close()


if __name__ == "__main__":
    main()
