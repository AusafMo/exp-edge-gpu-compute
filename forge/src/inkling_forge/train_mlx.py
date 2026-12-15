"""
train_mlx.py — Apple Silicon (M3 Pro Metal) Loss-Masked LoRA Distillation & BF16 Fusion.

Strict Synthesizer Loss-Masking Invariant:
  Converts verified trajectories into `mlx-lm` prompt/completion splits (`train.jsonl`, `valid.jsonl`)
  using the student model's native `apply_chat_template`, placing:
    - `prompt`:     system + user (including `[2G Retrieved Packet]`) + `<|im_start|>assistant\n`
    - `completion`: assistant (`<think>...</think>\n...`) + `<|im_end|>`
  Invokes `mlx_lm.lora --mask-prompt` so 0% of gradient updates memorize retrieved encyclopedia packets,
  then fuses adapters into standalone BF16 Safetensors via `mlx_lm.fuse`.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer


def split_think_and_content(raw_assistant: str) -> tuple[str, str]:
    """Splits `<think>...</think>\n<body>` into `(reasoning_content, content)` for Qwen3.5/native thinking templates."""
    m = re.match(r"^\s*<think>([\s\S]*?)</think>\s*([\s\S]*)$", raw_assistant)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", raw_assistant.strip()


def prepare_mlx_masked_splits(
    verified_jsonl: Path,
    student_model: str,
    data_dir: Path,
    val_ratio: float = 0.08,
    seed: int = 42,
) -> dict:
    tok = AutoTokenizer.from_pretrained(student_model, trust_remote_code=True)
    rows = []
    with open(verified_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    if len(rows) < 8:
        raise ValueError(f"Need at least 8 verified trajectories for MLX training, got {len(rows)}")

    formatted = []
    for r in rows:
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        prefix_msgs = msgs[:-1]
        assistant_msg = msgs[-1]
        if assistant_msg["role"] != "assistant":
            continue

        think_str, body_str = split_think_and_content(assistant_msg["content"])
        structured_msgs = prefix_msgs + [
            {"role": "assistant", "reasoning_content": think_str, "content": body_str}
        ]

        # Render exact chat prefix up to `<|im_start|>assistant\n<think>\n` (all loss-masked!)
        try:
            prompt_str = tok.apply_chat_template(
                prefix_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            full_str = tok.apply_chat_template(
                structured_msgs,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=True,
            )
        except TypeError:
            prompt_str = tok.apply_chat_template(
                prefix_msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
            full_str = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
            )

        if not full_str.startswith(prompt_str):
            raise RuntimeError(
                f"Chat template prefix mismatch! prompt={prompt_str[-60:]!r} vs full={full_str[:120]!r}"
            )
        completion_str = full_str[len(prompt_str):]

        formatted.append({
            "prompt": prompt_str,
            "completion": completion_str,
        })

    rng = random.Random(seed)
    rng.shuffle(formatted)
    n_val = max(4, int(round(len(formatted) * val_ratio)))
    val_rows = formatted[:n_val]
    train_rows = formatted[n_val:]

    data_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_rows in (("train.jsonl", train_rows), ("valid.jsonl", val_rows), ("test.jsonl", val_rows)):
        with open(data_dir / split_name, "w", encoding="utf-8") as out_f:
            for item in split_rows:
                out_f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "total_formatted": len(formatted),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "data_dir": str(data_dir),
    }


def canonicalize_mlx_fused_to_hf(student_model: str, mlx_fused_dir: Path, canonical_out_dir: Path) -> None:
    """
    Reverses `mlx_lm`'s internal `qwen3_5` weight sanitization (`language_model.model.*` prefix,
    channels-last `conv1d` transpose, `+1.0` RMSNorm offset, and stripped `mtp.*`/`visual.*` tensors)
    so the exported Safetensors directory is 100% canonical Hugging Face + `llama.cpp` compatible.
    """
    base_dir = Path(snapshot_download(student_model))
    base_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    if base_cfg.get("model_type") != "qwen3_5":
        if mlx_fused_dir != canonical_out_dir:
            if canonical_out_dir.exists():
                shutil.rmtree(canonical_out_dir)
            shutil.copytree(mlx_fused_dir, canonical_out_dir)
        return

    print(f"[MLX-Canonicalize] Restoring canonical HF Qwen3_5 layout -> {canonical_out_dir}", flush=True)
    # Load fused MLX tensors
    mlx_tensors = {}
    for sf in sorted(mlx_fused_dir.glob("*.safetensors")):
        mlx_tensors.update(load_file(str(sf)))

    norm_suffixes = (
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
    )
    remapped = {}
    for k, v in mlx_tensors.items():
        hk = k
        if hk.startswith("language_model.model."):
            hk = "model.language_model." + hk[len("language_model.model."):]
        elif hk.startswith("language_model."):
            hk = hk[len("language_model."):]

        if "conv1d.weight" in hk and v.ndim == 3 and v.shape[-1] == 1:
            v = v.transpose(1, 2).contiguous()
        if v.ndim == 1 and any(hk.endswith(sfx) for sfx in norm_suffixes) and "mtp." not in hk:
            v = (v.float() - 1.0).to(v.dtype)
        remapped[hk] = v

    canonical_out_dir.mkdir(parents=True, exist_ok=True)
    # Copy non-safetensors metadata/config/tokenizer files directly from canonical base_dir
    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
            shutil.copy2(item, canonical_out_dir / item.name)

    # Merge updated language_model tensors onto original base safetensors (preserving mtp.* & visual.*)
    merged_tensors = {}
    for sf in sorted(base_dir.glob("*.safetensors")):
        merged_tensors.update(load_file(str(sf)))

    replaced_cnt = 0
    for hk, hv in remapped.items():
        if hk in merged_tensors:
            merged_tensors[hk] = hv.to(merged_tensors[hk].dtype)
            replaced_cnt += 1

    print(f"[MLX-Canonicalize] Merged {replaced_cnt} fine-tuned language_model tensors cleanly.", flush=True)
    save_file(merged_tensors, str(canonical_out_dir / "model.safetensors"))


def run_mlx_distillation(
    verified_jsonl: Path,
    work_dir: Path,
    student_model: str = "Qwen/Qwen3.5-0.8B",
    iters: int = 240,
    batch_size: int = 2,
    grad_accum: int = 4,
    learning_rate: float = 1e-4,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    num_layers: int = 16,
    max_seq_length: int = 1536,
    fuse_out_dir: Path | None = None,
    report_to: str = "swanlab",
    project_name: str = "inkling-forge",
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    mlx_data_dir = work_dir / "mlx_data"
    adapter_dir = work_dir / "adapters"
    fused_dir = fuse_out_dir or (work_dir / "fused_hf")

    split_stats = prepare_mlx_masked_splits(
        verified_jsonl=verified_jsonl,
        student_model=student_model,
        data_dir=mlx_data_dir,
    )

    lora_cfg = {
        "model": student_model,
        "train": True,
        "fine_tune_type": "lora",
        "data": str(mlx_data_dir),
        "seed": 42,
        "num_layers": num_layers,
        "batch_size": batch_size,
        "iters": iters,
        "val_batches": 2,
        "learning_rate": learning_rate,
        "steps_per_report": 1,
        "steps_per_eval": 15,
        "grad_accumulation_steps": grad_accum,
        "adapter_path": str(adapter_dir),
        "save_every": max(15, iters // 2),
        "max_seq_length": 768,
        "grad_checkpoint": False,
        "mask_prompt": True,
        "lora_parameters": {
            "rank": lora_rank,
            "scale": float(lora_alpha) / float(lora_rank),
            "dropout": 0.02,
        },
    }
    if report_to and report_to != "none":
        lora_cfg["report_to"] = report_to
        lora_cfg["project_name"] = project_name
    cfg_path = work_dir / "mlx_lora_config.yaml"
    with open(cfg_path, "w", encoding="utf-8") as cf:
        yaml.safe_dump(lora_cfg, cf, sort_keys=False)

    # Invoke modern `mlx_lm lora` CLI and tee stdout to `mlx_train.log` for live HTML dashboard telemetry
    train_log_path = work_dir / "mlx_train.log"
    train_cmd = [
        sys.executable,
        "-u",
        "-m",
        "mlx_lm",
        "lora",
        "--config",
        str(cfg_path),
    ]
    print(f"[MLX-Train] Running: {' '.join(train_cmd)}", flush=True)
    with open(train_log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(train_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        ret = proc.wait()
    if ret != 0:
        fallback_cmd = [sys.executable, "-u", "-m", "mlx_lm.lora", "--config", str(cfg_path)]
        subprocess.run(fallback_cmd, check=True)

    raw_fused_dir = work_dir / "mlx_fused_raw"
    fuse_cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        student_model,
        "--adapter-path",
        str(adapter_dir),
        "--save-path",
        str(raw_fused_dir),
        "--de-quantize",
    ]
    print(f"[MLX-Fuse] Fusing LoRA adapters -> {raw_fused_dir}", flush=True)
    f_res = subprocess.run(fuse_cmd, check=False)
    if f_res.returncode != 0:
        fallback_fuse = [
            sys.executable,
            "-m",
            "mlx_lm.fuse",
            "--model",
            student_model,
            "--adapter-path",
            str(adapter_dir),
            "--save-path",
            str(raw_fused_dir),
        ]
        subprocess.run(fallback_fuse, check=True)

    canonicalize_mlx_fused_to_hf(student_model, raw_fused_dir, fused_dir)

    return {
        **split_stats,
        "student_model": student_model,
        "iters": iters,
        "adapter_dir": str(adapter_dir),
        "fused_dir": str(fused_dir),
    }
