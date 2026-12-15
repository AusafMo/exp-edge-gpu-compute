"""
export_gguf.py — Converts Fused Hugging Face Safetensors Models into Edge-Ready GGUF Artifacts
                 (`Q4_K_M`, `Q8_0`, or Importance-Matrix `IQ2_XXS` / `Q2_K_S` for Sub-4GB Mobile MoE).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def export_to_gguf(
    hf_dir: Path,
    out_dir: Path,
    model_stem: str,
    llama_cpp_dir: Path,
    quantize_bin: Path,
    quants: tuple[str, ...] = ("Q4_K_M", "Q8_0"),
    imatrix_path: Path | None = None,
) -> dict:
    convert_py = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_py.exists():
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found at {convert_py}")
    if not quantize_bin.exists():
        raise FileNotFoundError(f"llama-quantize binary not found at {quantize_bin}")

    out_dir.mkdir(parents=True, exist_ok=True)
    f16_gguf = out_dir / f"{model_stem}-F16.gguf"

    conv_cmd = [
        sys.executable,
        str(convert_py),
        str(hf_dir),
        "--outfile",
        str(f16_gguf),
        "--outtype",
        "f16",
    ]
    print(f"[GGUF-Export] Converting HF -> F16 GGUF: {' '.join(conv_cmd)}", flush=True)
    subprocess.run(conv_cmd, check=True)

    produced = {}
    for q in quants:
        q_out = out_dir / f"{model_stem}-{q}.gguf"
        q_cmd = [str(quantize_bin)]
        if imatrix_path and imatrix_path.exists():
            q_cmd.extend(["--imatrix", str(imatrix_path)])
        q_cmd.extend([str(f16_gguf), str(q_out), q])
        print(f"[GGUF-Export] Quantizing {q} -> {q_out}", flush=True)
        subprocess.run(q_cmd, check=True)
        produced[q] = {
            "path": str(q_out),
            "size_mb": round(q_out.stat().st_size / (1024 * 1024), 2),
        }

    # Remove bulky intermediate F16 file after quantizing to keep disk clean
    if produced and f16_gguf.exists():
        f16_gguf.unlink()

    return {
        "model_stem": model_stem,
        "artifacts": produced,
    }
