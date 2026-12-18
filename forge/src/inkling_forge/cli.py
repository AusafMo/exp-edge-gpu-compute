"""
cli.py — Unified Command-Line Interface for `inkling-forge`.

Subcommands:
  - `inkling-forge curate`         : Build 13-gram decontaminated 4-pillar 2G Orchestrator prompt set
  - `inkling-forge sample-teacher` : Sample & deterministically verify `Inkling-2-Mini` rollouts
  - `inkling-forge train-mlx`      : Loss-masked LoRA distillation & BF16 fusion on Apple Silicon Metal
  - `inkling-forge train-cuda`     : Loss-masked LoRA distillation on CUDA/RunPod + HF push + pod auto-stop
  - `inkling-forge export-gguf`    : Convert fused Safetensors -> `Q4_K_M` / `Q8_0` edge GGUFs
  - `inkling-forge bench-2g`       : Run Rural 2G (`50 kbps / 550 ms RTT`) A/B evaluation suite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bench_2g import evaluate_model_2g
from .bench_industry import run_industry_benchmark_suite
from .curate import curate_orchestrator_prompts
from .dashboard import serve_dashboard
from .export_gguf import export_to_gguf
from .teacher import sample_and_verify_dataset
from .train_cuda import run_cuda_distillation
from .train_mlx import run_mlx_distillation


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="inkling-forge",
        description="Distill & package 2G-grade edge orchestrator models from Inkling-2.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. curate
    p_cur = sub.add_parser("curate", help="Curate & 13-gram-decontaminate 4-pillar 2G prompts.")
    p_cur.add_argument("--out", type=Path, required=True)
    p_cur.add_argument("--limit", type=int, default=320)
    p_cur.add_argument("--seed", type=int, default=42)
    p_cur.add_argument("--repo-root", type=Path, default=Path.cwd())

    # 2. sample-teacher
    p_smp = sub.add_parser("sample-teacher", help="Sample & deterministically verify teacher rollouts.")
    p_smp.add_argument("--prompts", type=Path, required=True)
    p_smp.add_argument("--out", type=Path, required=True)
    p_smp.add_argument("--teacher-url", type=str, default="http://127.0.0.1:8090")
    p_smp.add_argument("--teacher-model", type=str, default="inkling-2-mini")
    p_smp.add_argument("--api-key", type=str, default="")
    p_smp.add_argument("--k-rollouts", type=int, default=2)
    p_smp.add_argument("--workers", type=int, default=4)

    # 3. train-mlx
    p_mlx = sub.add_parser("train-mlx", help="Apple Silicon MLX loss-masked LoRA training + fusion.")
    p_mlx.add_argument("--data", type=Path, required=True)
    p_mlx.add_argument("--work-dir", type=Path, required=True)
    p_mlx.add_argument("--student", type=str, default="Qwen/Qwen3.5-0.8B")
    p_mlx.add_argument("--iters", type=int, default=240)
    p_mlx.add_argument("--batch-size", type=int, default=2)
    p_mlx.add_argument("--grad-accum", type=int, default=4)
    p_mlx.add_argument("--lr", type=float, default=1e-4)
    p_mlx.add_argument("--rank", type=int, default=16)
    p_mlx.add_argument("--layers", type=int, default=16)
    p_mlx.add_argument("--report-to", type=str, default="swanlab", help="Tracker: swanlab (local), wandb, or none")
    p_mlx.add_argument("--fuse-out", type=Path, default=None)

    # 4. train-cuda
    p_cuda = sub.add_parser("train-cuda", help="CUDA / RunPod loss-masked training + HF push + pod auto-stop.")
    p_cuda.add_argument("--data", type=Path, required=True)
    p_cuda.add_argument("--out-dir", type=Path, required=True)
    p_cuda.add_argument("--student", type=str, default="Qwen/Qwen3.5-0.8B")
    p_cuda.add_argument("--epochs", type=float, default=2.0)
    p_cuda.add_argument("--batch-size", type=int, default=4)
    p_cuda.add_argument("--grad-accum", type=int, default=4)
    p_cuda.add_argument("--lr", type=float, default=1.5e-4)
    p_cuda.add_argument("--rank", type=int, default=32)
    p_cuda.add_argument("--hf-push-repo", type=str, default="")
    p_cuda.add_argument("--auto-stop-runpod", action="store_true")

    # 5. export-gguf
    p_exp = sub.add_parser("export-gguf", help="Convert fused HF model to edge GGUF quantizations.")
    p_exp.add_argument("--hf-dir", type=Path, required=True)
    p_exp.add_argument("--out-dir", type=Path, required=True)
    p_exp.add_argument("--stem", type=str, required=True)
    p_exp.add_argument("--llama-cpp-dir", type=Path, default=Path("third_party/llama.cpp"))
    p_exp.add_argument("--quantize-bin", type=Path, default=Path("build/llama-host/bin/llama-quantize"))
    p_exp.add_argument("--quants", type=str, default="Q4_K_M,Q8_0")
    p_exp.add_argument("--imatrix", type=Path, default=None)

    # 6. bench-2g
    p_ben = sub.add_parser("bench-2g", help="Evaluate model under simulated 50kbps/550ms 2G budget.")
    p_ben.add_argument("--label", type=str, required=True)
    p_ben.add_argument("--engine-url", type=str, default="http://127.0.0.1:8081")
    p_ben.add_argument("--daemon-url", type=str, default="http://127.0.0.1:8080")
    p_ben.add_argument("--dataset", type=Path, default=Path("bench/datasets/official_sota_eval_60.json"))
    p_ben.add_argument("--n-per-task", type=int, default=10)
    p_ben.add_argument("--search-mode", type=str, default="direct")
    p_ben.add_argument("--max-tokens", type=int, default=512)
    p_ben.add_argument("--disable-thinking", action="store_true")
    p_ben.add_argument("--out-json", type=Path, default=None)

    # 7. dashboard
    p_dash = sub.add_parser("dashboard", help="Serve live HTML Mission Control telemetry UI.")
    p_dash.add_argument("--repo-root", type=Path, default=Path.cwd())
    p_dash.add_argument("--host", type=str, default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8787)

    # 8. bench-industry
    p_ind = sub.add_parser(
        "bench-industry",
        help="Run official 6-pillar Industry Benchmark & Leaderboard Suite (Bamboogle, FRAMES, BFCL, IFEval, GSM8K).",
    )
    p_ind.add_argument("--label", type=str, required=True)
    p_ind.add_argument("--slug", type=str, required=True)
    p_ind.add_argument("--engine-url", type=str, default="http://127.0.0.1:8081")
    p_ind.add_argument("--daemon-url", type=str, default="http://127.0.0.1:8080")
    p_ind.add_argument("--out-json", type=Path, required=True)
    p_ind.add_argument("--submissions-dir", type=Path, default=Path("bench/submissions"))
    p_ind.add_argument("--cache-path", type=Path, default=Path("bench/wiki_search_cache.json"))
    p_ind.add_argument("--workers", type=int, default=16)
    p_ind.add_argument("--bamboogle-n", type=int, default=125)
    p_ind.add_argument("--frames-n", type=int, default=200)
    p_ind.add_argument("--bfcl-irrelevance-n", type=int, default=240)
    p_ind.add_argument("--bfcl-simple-n", type=int, default=258)
    p_ind.add_argument("--ifeval-n", type=int, default=541)
    p_ind.add_argument("--gsm8k-n", type=int, default=200)
    p_ind.add_argument("--no-think", action="store_true", help="Pass enable_thinking=False for fair iso-budget base evaluation.")
    p_ind.add_argument("--cache-read-only", action="store_true", help="Pinned-cache mode: fail on any search-cache miss and never write the cache.")
    p_ind.add_argument("--cache-sha256", type=str, default=None, help="Expected SHA-256 of the pinned search cache (verified before/after run).")

    args = parser.parse_args()

    if args.cmd == "curate":
        res = curate_orchestrator_prompts(args.out, total_limit=args.limit, seed=args.seed, repo_root=args.repo_root)
    elif args.cmd == "sample-teacher":
        res = sample_and_verify_dataset(
            prompts_path=args.prompts,
            out_path=args.out,
            teacher_url=args.teacher_url,
            teacher_model=args.teacher_model,
            api_key=args.api_key,
            k_rollouts=args.k_rollouts,
            workers=args.workers,
        )
    elif args.cmd == "train-mlx":
        res = run_mlx_distillation(
            verified_jsonl=args.data,
            work_dir=args.work_dir,
            student_model=args.student,
            iters=args.iters,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            learning_rate=args.lr,
            lora_rank=args.rank,
            num_layers=args.layers,
            fuse_out_dir=args.fuse_out,
            report_to=args.report_to,
        )
    elif args.cmd == "train-cuda":
        res = run_cuda_distillation(
            verified_jsonl=args.data,
            out_dir=args.out_dir,
            student_model=args.student,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            learning_rate=args.lr,
            lora_rank=args.rank,
            hf_push_repo=args.hf_push_repo,
            auto_stop_runpod=args.auto_stop_runpod,
        )
    elif args.cmd == "export-gguf":
        quants = tuple(q.strip() for q in args.quants.split(",") if q.strip())
        res = export_to_gguf(
            hf_dir=args.hf_dir,
            out_dir=args.out_dir,
            model_stem=args.stem,
            llama_cpp_dir=args.llama_cpp_dir,
            quantize_bin=args.quantize_bin,
            quants=quants,
            imatrix_path=args.imatrix,
        )
    elif args.cmd == "bench-2g":
        res = evaluate_model_2g(
            label=args.label,
            engine_url=args.engine_url,
            daemon_url=args.daemon_url,
            dataset_path=args.dataset,
            n_per_task=args.n_per_task,
            search_mode=args.search_mode,
            max_tokens=args.max_tokens,
            disable_thinking=args.disable_thinking,
        )
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
    elif args.cmd == "dashboard":
        serve_dashboard(repo_root=args.repo_root, host=args.host, port=args.port)
        return
    elif args.cmd == "bench-industry":
        res = run_industry_benchmark_suite(
            model_label=args.label,
            model_id_slug=args.slug,
            engine_url=args.engine_url,
            daemon_url=args.daemon_url,
            out_path=args.out_json,
            submissions_dir=args.submissions_dir,
            cache_path=args.cache_path,
            workers=args.workers,
            bamboogle_n=args.bamboogle_n,
            frames_n=args.frames_n,
            bfcl_irrelevance_n=args.bfcl_irrelevance_n,
            bfcl_simple_n=args.bfcl_simple_n,
            ifeval_n=args.ifeval_n,
            gsm8k_n=args.gsm8k_n,
            enable_thinking=not args.no_think,
            cache_read_only=args.cache_read_only,
            cache_sha256=args.cache_sha256,
        )
    else:
        raise SystemExit(f"Unknown command: {args.cmd}")

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
