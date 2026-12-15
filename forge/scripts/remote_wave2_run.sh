#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
export CUDACXX="/usr/local/cuda/bin/nvcc"
export HF_HOME=/workspace/hf-cache
export HF_HUB_DISABLE_XET=1
mkdir -p /workspace/teacher /workspace/outputs /workspace/src

echo "[Wave2-Stage 1/4] Preparing Python deps, Inkling-2-Mini 2.6bpw + DSpark, and CUDA llama-server..."

(
  pip install --break-system-packages -q -U "transformers>=4.57.0" "peft>=0.14.0" "accelerate>=1.2.0" safetensors huggingface_hub datasets
  python3 -u - <<'PY'
import time
from pathlib import Path
from huggingface_hub import hf_hub_download
t0 = time.time()
for fn in ("dspark-Inkling-2-Mini-Q8_0.gguf", "Inkling-2-Mini-LA-Quant-2.6bpw.gguf"):
    if (Path("/workspace/teacher") / fn).exists():
        print(f"[Teacher-DL] Cached {fn}", flush=True)
        continue
    p = hf_hub_download("saimcodes/Inkling-2-Mini-LA-Quant-GGUF", fn, local_dir="/workspace/teacher")
    print(f"[Teacher-DL] Downloaded {fn} -> {p} ({time.time()-t0:.1f}s)", flush=True)
PY
) &
DL_PID=$!

if [ ! -x /workspace/llama-bin/bin/llama-server ]; then
  if [ ! -x /usr/local/cuda/bin/nvcc ]; then
    apt-get update -qq && apt-get install -y -qq cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8 >/dev/null
  fi
  apt-get update -qq && apt-get install -y -qq cmake ninja-build build-essential >/dev/null
  if [ ! -d /workspace/llama.cpp/.git ]; then
    rm -rf /workspace/llama.cpp
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /workspace/llama.cpp
  fi
  rm -rf /workspace/llama-bin
  CUDA_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')
  echo "[Build] Compiling CUDA llama-server for SM_${CUDA_ARCH}..."
  cmake -B /workspace/llama-bin -G Ninja \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DLLAMA_CURL=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    /workspace/llama.cpp >/workspace/cmake.log 2>&1
  cmake --build /workspace/llama-bin --target llama-server -j "$(nproc)" >>/workspace/cmake.log 2>&1
  echo "[Build] CUDA llama-server ready!"
fi

wait "$DL_PID"

echo "[Wave2-Stage 2/4] Booting 6-slot CUDA Inkling-2-Mini + DSpark Sandbox Server on 127.0.0.1:8090..."
/workspace/llama-bin/bin/llama-server \
  -m /workspace/teacher/Inkling-2-Mini-LA-Quant-2.6bpw.gguf \
  --model-draft /workspace/teacher/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark \
  -ngl 99 -ngld 99 \
  -np 6 -cb -c 16384 \
  --host 127.0.0.1 --port 8090 \
  --alias inkling-2-mini >/workspace/teacher_srv.log 2>&1 &
SRV_PID=$!

for i in $(seq 1 60); do
  if curl -sf http://127.0.0.1:8090/health | grep -q '"ok"'; then
    echo "[Teacher] Healthy on 127.0.0.1:8090!"
    break
  fi
  sleep 1
done

PYTHONPATH=/workspace/src python3 -u - <<'PY'
import json
from pathlib import Path
from inkling_forge.multiturn import sample_and_verify_multiturn_dataset

res = sample_and_verify_multiturn_dataset(
    scenarios_path=Path("/workspace/wave2_scenarios.jsonl"),
    out_path=Path("/workspace/wave2_multiturn_verified.jsonl"),
    teacher_url="http://127.0.0.1:8090",
    teacher_model="inkling-2-mini",
    workers=6,
    max_retries=2,
)
print("MULTITURN_SAMPLING_SUMMARY: " + json.dumps(res), flush=True)
PY

echo "[Wave2-Stage 2/4] Stopping CUDA Teacher Server to release all VRAM..."
kill -TERM "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
sleep 2

echo "[Wave2-Stage 3/4] Post-Training Qwen/Qwen3.5-2B (All-Linear r=64 Multi-Turn SFT + On-Policy Multi-Turn GRPO)..."
python3 -u /workspace/remote_wave2_train.py \
  --student Qwen/Qwen3.5-2B \
  --tag Qwen3.5-2B-v2 \
  --sft-data /workspace/wave2_multiturn_verified.jsonl \
  --scenarios /workspace/wave2_scenarios.jsonl \
  --out-adapter /workspace/outputs/adapter_2b_v2 \
  --epochs 2.0 \
  --lr 3.0e-4 \
  --lora-r 64 \
  --batch-size 2 \
  --grad-accum 2 \
  --grpo-steps 36 \
  --grpo-group 4 \
  --grpo-lr 2.0e-5 \
  --step-offset 0

echo "[Wave2-Stage 4/4] Post-Training Qwen/Qwen3.5-0.8B (All-Linear r=64 Multi-Turn SFT + On-Policy Multi-Turn GRPO)..."
python3 -u /workspace/remote_wave2_train.py \
  --student Qwen/Qwen3.5-0.8B \
  --tag Qwen3.5-0.8B-v2 \
  --sft-data /workspace/wave2_multiturn_verified.jsonl \
  --scenarios /workspace/wave2_scenarios.jsonl \
  --out-adapter /workspace/outputs/adapter_0_8b_v2 \
  --epochs 2.0 \
  --lr 3.5e-4 \
  --lora-r 64 \
  --batch-size 2 \
  --grad-accum 2 \
  --grpo-steps 24 \
  --grpo-group 4 \
  --grpo-lr 2.5e-5 \
  --step-offset 500

echo "WAVE2_ALL_COMPLETE"
