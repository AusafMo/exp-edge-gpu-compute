#!/usr/bin/env python3
"""
fuse_peft_cpu.py — Zero-GPU Pure-CPU Safetensors PEFT LoRA Merger for Qwen3.5-{0.8B, 2B}.
                   Streams shard-by-shard in FP32 on CPU (0% Metal GPU usage, zero macOS UI impact)
                   and writes canonical HF Safetensors ready for `llama.cpp/convert_hf_to_gguf.py`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


def fuse_peft_on_cpu(base_repo: str, adapter_dir: Path, out_dir: Path, wise_alpha: float = 1.0) -> dict:
    t0 = time.time()
    cfg_path = adapter_dir / "adapter_config.json"
    st_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.exists() or not st_path.exists():
        raise FileNotFoundError(f"Missing adapter_config.json or adapter_model.safetensors in {adapter_dir}")

    acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = float(acfg["r"])
    alpha = float(acfg["lora_alpha"])
    scale = (alpha / r) * float(wise_alpha)

    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            clean = k
            if clean.startswith("base_model.model."):
                clean = clean[len("base_model.model."):]
            if clean.endswith(".lora_A.weight"):
                stem = clean[: -len(".lora_A.weight")] + ".weight"
                lora_a[stem] = f.get_tensor(k).to(torch.float32)
            elif clean.endswith(".lora_B.weight"):
                stem = clean[: -len(".lora_B.weight")] + ".weight"
                lora_b[stem] = f.get_tensor(k).to(torch.float32)

    snap_dir = Path(snapshot_download(base_repo, local_files_only=True))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy all non-safetensors metadata files verbatim from base snapshot
    for item in snap_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, out_dir / item.name)

    fused_count = 0
    for shard in sorted(snap_dir.glob("*.safetensors")):
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            meta = f.metadata() or {"format": "pt"}
            for k in f.keys():
                w = f.get_tensor(k)
                if k in lora_a and k in lora_b:
                    delta = (lora_b[k] @ lora_a[k]) * scale
                    w_fused = (w.to(torch.float32) + delta).to(w.dtype).contiguous()
                    out_tensors[k] = w_fused
                    fused_count += 1
                else:
                    out_tensors[k] = w
        save_file(out_tensors, str(out_dir / shard.name), metadata=meta)

    elapsed = round(time.time() - t0, 2)
    summary = {
        "base_repo": base_repo,
        "adapter_dir": str(adapter_dir),
        "out_dir": str(out_dir),
        "r": int(r),
        "lora_alpha": int(alpha),
        "wise_alpha": round(float(wise_alpha), 4),
        "fused_matrices": fused_count,
        "expected_pairs": len(lora_a),
        "elapsed_s": elapsed,
    }
    print(f"[CPU-Fuse] Fused {fused_count}/{len(lora_a)} LoRA matrices into {out_dir} in {elapsed}s", flush=True)
    if fused_count != len(lora_a):
        raise RuntimeError(f"Key mismatch: fused {fused_count} matrices, expected {len(lora_a)}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--wise-alpha", type=float, default=1.0, help="WiSE-FT linear weight interpolation factor (0.5 = 50/50 base+ft)")
    args = ap.parse_args()
    fuse_peft_on_cpu(args.base, args.adapter, args.out, wise_alpha=args.wise_alpha)


if __name__ == "__main__":
    main()
