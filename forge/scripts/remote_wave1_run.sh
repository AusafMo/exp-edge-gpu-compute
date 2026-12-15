#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
export CUDACXX="/usr/local/cuda/bin/nvcc"
export HF_HOME=/workspace/hf-cache
export HF_HUB_DISABLE_XET=1
mkdir -p /workspace/teacher /workspace/outputs /workspace/src

echo "[Wave1-Stage 1/4] Ensuring Python deps, Inkling-2-Mini 2.6bpw + DSpark, and CUDA llama-server..."

# 1A. Background download of teacher GGUFs (skips instantly if already in /workspace/teacher)
(
  pip install --break-system-packages -q -U "transformers>=4.57.0" "peft>=0.14.0" "accelerate>=1.2.0" safetensors huggingface_hub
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

# 1B. Compile native CUDA llama-server (with Inkling2Loop + DSpark support)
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
  echo "[Build] Compiling CUDA llama-server for SM_${CUDA_ARCH} with $(/usr/local/cuda/bin/nvcc --version | tail -n1)..."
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

echo "[Wave1-Stage 2/4] Booting 6-slot CUDA Inkling-2-Mini + DSpark Teacher Server on 127.0.0.1:8090..."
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

# Sample & verify 600 balanced 7-pillar Wave-1 prompts across 6 concurrent CUDA slots (+ seed with 32 Wave-0 gold traces)
cp -f /workspace/wave0_verified.jsonl /workspace/wave1_verified.jsonl
head -n 600 /workspace/wave1_prompts.jsonl > /workspace/wave1_prompts_600.jsonl

PYTHONPATH=/workspace/src python3 -u - <<'PY'
from pathlib import Path
import json
from inkling_forge.teacher import sample_and_verify_dataset

res = sample_and_verify_dataset(
    prompts_path=Path("/workspace/wave1_prompts_600.jsonl"),
    out_path=Path("/workspace/wave1_verified.jsonl"),
    teacher_url="http://127.0.0.1:8090",
    teacher_model="inkling-2-mini",
    k_rollouts=1,
    workers=6,
)
print("TEACHER_SAMPLING_SUMMARY: " + json.dumps(res), flush=True)
PY

echo "[Wave1-Stage 2/4] Stopping CUDA Teacher Server to release all 32 GB VRAM..."
kill -TERM "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
sleep 2

echo "[Wave1-Stage 3/4] Distilling Qwen/Qwen3.5-2B (Common-Sense Primary Edge Orchestrator, 2.0 epochs)..."
python3 -u /workspace/remote_wave1_train.py \
  --student Qwen/Qwen3.5-2B \
  --tag Qwen3.5-2B-v1 \
  --data /workspace/wave1_verified.jsonl \
  --out-adapter /workspace/outputs/adapter_2b \
  --epochs 2.0 \
  --lr 1.2e-4 \
  --batch-size 2 \
  --grad-accum 2 \
  --step-offset 0

echo "[Wave1-Stage 4/4] Distilling Qwen/Qwen3.5-0.8B (Ultra-Compact Edge Orchestrator, 2.0 epochs)..."
python3 -u /workspace/remote_wave1_train.py \
  --student Qwen/Qwen3.5-0.8B \
  --tag Qwen3.5-0.8B-v1 \
  --data /workspace/wave1_verified.jsonl \
  --out-adapter /workspace/outputs/adapter_0_8b \
  --epochs 2.0 \
  --lr 1.5e-4 \
  --batch-size 2 \
  --grad-accum 2 \
  --step-offset 500

echo "WAVE1_ALL_COMPLETE"
