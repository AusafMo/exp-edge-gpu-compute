#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
export CUDACXX="/usr/local/cuda/bin/nvcc"
export HF_HOME=/workspace/hf-cache
export HF_HUB_DISABLE_XET=1

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p /workspace/bench_out/submissions /workspace/models /workspace/build /workspace/webui
echo "<html><body>mgpu-nothink-bench</body></html>" >/workspace/webui/index.html

echo "[NoThinkBench 1/4] Installing Python deps, pulling Qwen3.5-{2B,0.8B}, compiling BearSSL C11 daemon & CUDA llama.cpp..."

(
  pip install --break-system-packages -q -U \
    "transformers>=4.57.0" safetensors huggingface_hub datasets langdetect absl-py immutabledict nltk sentencepiece protobuf gguf numpy
  python3 -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"
  python3 -u - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B"):
    p = snapshot_download(repo)
    print(f"[HF-Base] Ready {repo} -> {p}", flush=True)
PY
) &
DL_PID=$!

if [ ! -x /workspace/build/mgpu-daemon-linux ]; then
  rm -rf /tmp/bearssl-0.6 /tmp/bearssl-0.6.tar.gz
  curl -sSL https://bearssl.org/bearssl-0.6.tar.gz -o /tmp/bearssl-0.6.tar.gz
  tar -xzf /tmp/bearssl-0.6.tar.gz -C /tmp
  make -C /tmp/bearssl-0.6 -j "$(nproc)" build/libbearssl.a >/workspace/bearssl_build.log 2>&1
  gcc -O3 -std=c11 \
    -I"${REPO_DIR}/include" \
    -I/tmp/bearssl-0.6/inc \
    "${REPO_DIR}/src/mgpu_phone_daemon.c" \
    /tmp/bearssl-0.6/build/libbearssl.a \
    -lpthread -lm \
    -o /workspace/build/mgpu-daemon-linux
  echo "[Build] Compiled C11 BearSSL mgpu-daemon-linux"
fi

if [ ! -x /workspace/llama-bin/bin/llama-server ] || [ ! -x /workspace/llama-bin/bin/llama-quantize ]; then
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
  echo "[Build] Compiling CUDA llama-server + llama-quantize for SM_${CUDA_ARCH}..."
  cmake -B /workspace/llama-bin -G Ninja \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DLLAMA_CURL=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    /workspace/llama.cpp >/workspace/cmake.log 2>&1
  cmake --build /workspace/llama-bin --target llama-server llama-quantize -j "$(nproc)" >>/workspace/cmake.log 2>&1
  echo "[Build] CUDA llama-server & llama-quantize ready!"
fi

wait "$DL_PID"

echo "[NoThinkBench 2/4] Converting & Quantizing Base Qwen3.5-{2B,0.8B} Q4_K_M GGUFs..."
build_gguf() {
  local hf_src="$1"
  local stem="$2"
  local out_gguf="/workspace/models/${stem}-q4_k_m.gguf"
  if [ -s "$out_gguf" ]; then
    return 0
  fi
  local f16_tmp="/workspace/models/${stem}-f16.gguf"
  python3 /workspace/llama.cpp/convert_hf_to_gguf.py "$hf_src" --outfile "$f16_tmp" --outtype f16 >/workspace/gguf_conv.log 2>&1
  /workspace/llama-bin/bin/llama-quantize "$f16_tmp" "$out_gguf" Q4_K_M >>/workspace/gguf_conv.log 2>&1
  rm -f "$f16_tmp"
  echo "[GGUF] Built $out_gguf ($(du -h "$out_gguf" | cut -f1))"
}

BASE_2B_DIR=$(python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3.5-2B", local_files_only=True))')
BASE_08B_DIR=$(python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3.5-0.8B", local_files_only=True))')
build_gguf "$BASE_2B_DIR" "qwen3.5-2b-base"
build_gguf "$BASE_08B_DIR" "qwen3.5-0.8b-base"

echo "[NoThinkBench 3/4] Booting C11 BearSSL mgpu-daemon-linux on 127.0.0.1:18080..."
MGPU_DATA_DIR="/workspace/empty_models" \
MGPU_WEBUI_DIR="/workspace/webui" \
MGPU_SERVER_BIN="/bin/false" \
/workspace/build/mgpu-daemon-linux 18080 >/workspace/daemon.log 2>&1 &
DAEMON_PID=$!
sleep 2

run_nothink_eval() {
  local gguf_path="$1"
  local label="$2"
  local slug="$3"

  echo "=================================================================="
  echo "[Eval-NoThink] ${label} (${slug}) on 16-slot CUDA llama-server (:18081)..."
  echo "=================================================================="
  /workspace/llama-bin/bin/llama-server \
    -m "$gguf_path" \
    -ngl 99 -fa on \
    -np 16 -cb -c 65536 \
    --host 127.0.0.1 --port 18081 \
    --alias "$slug" >/workspace/llama_${slug}.log 2>&1 &
  L_PID=$!

  for i in $(seq 1 60); do
    if curl -sf http://127.0.0.1:18081/health | grep -q '"ok"'; then
      echo "[CUDA-Server] Healthy on 127.0.0.1:18081 (${slug})!"
      break
    fi
    sleep 1
  done

  PYTHONPATH="${REPO_DIR}/forge/src" python3 -u - <<PY
from pathlib import Path
from inkling_forge.bench_industry import run_industry_benchmark_suite

run_industry_benchmark_suite(
    model_label="${label}",
    model_id_slug="${slug}",
    engine_url="http://127.0.0.1:18081",
    daemon_url="http://127.0.0.1:18080",
    out_path=Path("/workspace/bench_out/industry_${slug}.json"),
    submissions_dir=Path("/workspace/bench_out/submissions"),
    cache_path=Path("/workspace/bench_out/wiki_search_cache.json"),
    workers=16,
    bamboogle_n=125,
    frames_n=150,
    bfcl_irrelevance_n=240,
    bfcl_simple_n=258,
    ifeval_n=541,
    gsm8k_n=200,
    enable_thinking=False,
)
PY

  kill -TERM "$L_PID" 2>/dev/null || true
  wait "$L_PID" 2>/dev/null || true
  sleep 2
}

echo "[NoThinkBench 4/4] Running Full 1,514-Item Iso-Budget No-Think Controls (2B + 0.8B)..."
run_nothink_eval "/workspace/models/qwen3.5-2b-base-q4_k_m.gguf" "Qwen3.5-2B-Base (No-Think Iso-Budget, Q4_K_M, 1.26 GB)" "qwen35_2b_base_nothink"
run_nothink_eval "/workspace/models/qwen3.5-0.8b-base-q4_k_m.gguf" "Qwen3.5-0.8B-Base (No-Think Iso-Budget, Q4_K_M, 522 MB)" "qwen35_0_8b_base_nothink"

kill -TERM "$DAEMON_PID" 2>/dev/null || true
echo "NOTHINK_BENCH_ALL_COMPLETE"
