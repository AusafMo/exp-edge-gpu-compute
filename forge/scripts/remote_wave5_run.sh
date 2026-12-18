#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
export CUDACXX="/usr/local/cuda/bin/nvcc"
export HF_HOME=/workspace/hf-cache
export HF_HUB_DISABLE_XET=1

mkdir -p /workspace/outputs /workspace/models /workspace/fused /workspace/build /workspace/webui /workspace/bench_out/submissions /workspace/empty_models /workspace/data
echo "<html><body>mgpu-wave5</body></html>" >/workspace/webui/index.html

echo "[Wave5 1/6] Installing Python deps, caching Qwen3.5-{2B,0.8B}, and compiling C11 BearSSL daemon & CUDA llama.cpp..."

(
  pip install --break-system-packages -q -U \
    "transformers>=4.57.0" "peft>=0.14.0" "accelerate>=1.2.0" \
    safetensors huggingface_hub datasets langdetect absl-py immutabledict nltk sentencepiece protobuf gguf numpy
  python3 -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"
  python3 -u - <<'PY'
import time
from huggingface_hub import snapshot_download

t0 = time.time()
for repo in ("Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B"):
    snapshot_download(repo)
    print(f"[Student-DL] Cached {repo} ({time.time()-t0:.1f}s)", flush=True)
PY
) &
DL_PID=$!

if [ ! -s /workspace/bearssl-0.6.tar.gz ]; then
  curl -sSL https://bearssl.org/bearssl-0.6.tar.gz -o /workspace/bearssl-0.6.tar.gz
fi
rm -rf /tmp/bearssl-0.6
tar -xzf /workspace/bearssl-0.6.tar.gz -C /tmp
make -C /tmp/bearssl-0.6 -j "$(nproc)" build/libbearssl.a >/workspace/bearssl_build.log 2>&1
gcc -O3 -std=c11 -Wall -Wextra \
  -I/workspace/include \
  -I/tmp/bearssl-0.6/inc \
  /workspace/src/mgpu_phone_daemon.c \
  /tmp/bearssl-0.6/build/libbearssl.a \
  -lpthread -lm \
  -o /workspace/build/mgpu-daemon-linux
echo "[Build] Compiled C11 BearSSL mgpu-daemon-linux ($(du -h /workspace/build/mgpu-daemon-linux | cut -f1))"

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

BASE_2B_DIR=$(python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3.5-2B", local_files_only=True))')
BASE_08B_DIR=$(python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3.5-0.8B", local_files_only=True))')

echo "[Wave5 2/6] Synthesizing 100%-On-Policy Verified No-Think ReST-EM Datasets (2B + 0.8B Self-Anchored)..."
python3 /workspace/llama.cpp/convert_hf_to_gguf.py "$BASE_2B_DIR" --outfile /workspace/models/qwen3.5-2b-base-f16.gguf --outtype f16 >/workspace/gguf_conv.log 2>&1
/workspace/llama-bin/bin/llama-quantize /workspace/models/qwen3.5-2b-base-f16.gguf /workspace/models/qwen3.5-2b-base-q4_k_m.gguf Q4_K_M >>/workspace/gguf_conv.log 2>&1
python3 /workspace/llama.cpp/convert_hf_to_gguf.py "$BASE_08B_DIR" --outfile /workspace/models/qwen3.5-0.8b-base-f16.gguf --outtype f16 >>/workspace/gguf_conv.log 2>&1
/workspace/llama-bin/bin/llama-quantize /workspace/models/qwen3.5-0.8b-base-f16.gguf /workspace/models/qwen3.5-0.8b-base-q4_k_m.gguf Q4_K_M >>/workspace/gguf_conv.log 2>&1

start_cuda_server() {
  local gguf_p="$1"
  local alias_n="$2"
  /workspace/llama-bin/bin/llama-server \
    -m "$gguf_p" \
    -ngl 99 -fa on \
    -np 16 -cb -c 65536 \
    --host 127.0.0.1 --port 18081 \
    --alias "$alias_n" >/workspace/llama_${alias_n}.log 2>&1 &
  L_PID=$!
  for i in $(seq 1 60); do
    if curl -sf http://127.0.0.1:18081/health | grep -q '"ok"'; then
      echo "[CUDA-Server] Healthy on 127.0.0.1:18081 (${alias_n})!"
      break
    fi
    sleep 1
  done
  curl -sf http://127.0.0.1:18081/health | grep -q '"ok"'
}

start_cuda_server "/workspace/models/qwen3.5-2b-base-f16.gguf" "synth_2b_f16"
python3 -u /workspace/remote_wave5_synth.py \
  --seeds /workspace/data/wave5_v5_seeds.jsonl \
  --engine-url http://127.0.0.1:18081 \
  --out-2b /workspace/data/wave5_2b_sft.jsonl \
  --workers 16
kill -TERM "$L_PID" 2>/dev/null || true
wait "$L_PID" 2>/dev/null || true
sleep 2

start_cuda_server "/workspace/models/qwen3.5-0.8b-base-f16.gguf" "synth_08b_f16"
python3 -u /workspace/remote_wave5_synth.py \
  --seeds /workspace/data/wave5_v5_seeds.jsonl \
  --engine-url http://127.0.0.1:18081 \
  --self-anchor-08b \
  --in-2b-for-08b /workspace/data/wave5_2b_sft.jsonl \
  --out-2b /workspace/data/wave5_2b_sft.jsonl \
  --out-08b /workspace/data/wave5_0_8b_sft.jsonl \
  --workers 16
kill -TERM "$L_PID" 2>/dev/null || true
wait "$L_PID" 2>/dev/null || true
rm -f /workspace/models/qwen3.5-2b-base-f16.gguf /workspace/models/qwen3.5-0.8b-base-f16.gguf

echo "[Wave5 3/6] Post-Training Qwen/Qwen3.5-2B -> Inkling-2-Distill-Qwen3.5-2B-v5 (No-Think On-Policy ReST-EM SFT + 42 GRPO Updates)..."
python3 -u /workspace/remote_wave5_train.py \
  --student Qwen/Qwen3.5-2B \
  --tag Qwen3.5-2B-v5 \
  --sft-data /workspace/data/wave5_2b_sft.jsonl \
  --grpo-scenarios /workspace/data/wave5_v5_grpo_scenarios.jsonl \
  --out-adapter /workspace/outputs/adapter_2b_v5 \
  --epochs 1.25 \
  --lr 4.0e-5 \
  --lora-r 24 \
  --grpo-r 16 \
  --batch-size 2 \
  --grad-accum 4 \
  --grpo-steps 42 \
  --grpo-group 4 \
  --grpo-lr 8.0e-6 \
  --step-offset 0

echo "[Wave5 4/6] Post-Training Qwen/Qwen3.5-0.8B -> Inkling-2-Distill-Qwen3.5-0.8B-v5 (No-Think Self-Anchored SFT + 32 GRPO Updates)..."
python3 -u /workspace/remote_wave5_train.py \
  --student Qwen/Qwen3.5-0.8B \
  --tag Qwen3.5-0.8B-v5 \
  --sft-data /workspace/data/wave5_0_8b_sft.jsonl \
  --grpo-scenarios /workspace/data/wave5_v5_grpo_scenarios.jsonl \
  --out-adapter /workspace/outputs/adapter_0_8b_v5 \
  --epochs 1.2 \
  --lr 3.5e-5 \
  --lora-r 16 \
  --grpo-r 8 \
  --exclude-deltanet-gates \
  --batch-size 2 \
  --grad-accum 4 \
  --grpo-steps 32 \
  --grpo-group 4 \
  --grpo-lr 6.0e-6 \
  --step-offset 400

echo "[Wave5 5/6] Fusing BF16 (1.0 & WiSE-0.7), Quantizing Q4_K_M GGUFs, and Running 100% Symmetric No-Think 6-Split Evaluations..."
python3 /workspace/fuse_peft_cpu.py --base Qwen/Qwen3.5-2B --adapter /workspace/outputs/adapter_2b_v5 --out /workspace/fused/inkling_2b_v5 --wise-alpha 1.0
python3 /workspace/fuse_peft_cpu.py --base Qwen/Qwen3.5-2B --adapter /workspace/outputs/adapter_2b_v5 --out /workspace/fused/inkling_2b_v5_wise07 --wise-alpha 0.7
python3 /workspace/fuse_peft_cpu.py --base Qwen/Qwen3.5-0.8B --adapter /workspace/outputs/adapter_0_8b_v5 --out /workspace/fused/inkling_0_8b_v5 --wise-alpha 1.0
python3 /workspace/fuse_peft_cpu.py --base Qwen/Qwen3.5-0.8B --adapter /workspace/outputs/adapter_0_8b_v5 --out /workspace/fused/inkling_0_8b_v5_wise07 --wise-alpha 0.7

build_gguf() {
  local hf_src="$1"
  local stem="$2"
  local out_gguf="/workspace/models/${stem}-q4_k_m.gguf"
  local f16_tmp="/workspace/models/${stem}-f16.gguf"
  python3 /workspace/llama.cpp/convert_hf_to_gguf.py "$hf_src" --outfile "$f16_tmp" --outtype f16 >>/workspace/gguf_conv.log 2>&1
  /workspace/llama-bin/bin/llama-quantize "$f16_tmp" "$out_gguf" Q4_K_M >>/workspace/gguf_conv.log 2>&1
  rm -f "$f16_tmp"
  echo "[GGUF] Built $out_gguf ($(du -h "$out_gguf" | cut -f1))"
}

build_gguf "/workspace/fused/inkling_2b_v5" "inkling-2-distill-qwen3.5-2b-v5"
build_gguf "/workspace/fused/inkling_2b_v5_wise07" "inkling-2-distill-qwen3.5-2b-v5-wise07"
build_gguf "/workspace/fused/inkling_0_8b_v5" "inkling-2-distill-qwen3.5-0.8b-v5"
build_gguf "/workspace/fused/inkling_0_8b_v5_wise07" "inkling-2-distill-qwen3.5-0.8b-v5-wise07"

MGPU_DATA_DIR="/workspace/empty_models" \
MGPU_WEBUI_DIR="/workspace/webui" \
MGPU_SERVER_BIN="/bin/false" \
/workspace/build/mgpu-daemon-linux 18080 >/workspace/daemon.log 2>&1 &
DAEMON_PID=$!
sleep 2

run_eval_nothink() {
  local gguf_path="$1"
  local label="$2"
  local slug="$3"

  echo "=================================================================="
  echo "[Eval] ${label} (${slug}) | enable_thinking=0 (Symmetric No-Think)"
  echo "=================================================================="
  start_cuda_server "$gguf_path" "$slug"

  PYTHONPATH=/workspace/forge_src python3 -u - <<PY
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

run_eval_nothink "/workspace/models/qwen3.5-2b-base-q4_k_m.gguf" "Qwen3.5-2B-Base (No-Think Iso-Harness Control, Q4_K_M, 1.26 GB)" "qwen35_2b_base_nothink_v5"
run_eval_nothink "/workspace/models/inkling-2-distill-qwen3.5-2b-v5-q4_k_m.gguf" "Inkling-2-Distill-Qwen3.5-2B-v5 (No-Think, Q4_K_M, 1.26 GB)" "inkling_2b_v5"
run_eval_nothink "/workspace/models/inkling-2-distill-qwen3.5-2b-v5-wise07-q4_k_m.gguf" "Inkling-2-Distill-Qwen3.5-2B-v5 (WiSE-0.7, No-Think, Q4_K_M, 1.26 GB)" "inkling_2b_v5_wise07"

run_eval_nothink "/workspace/models/qwen3.5-0.8b-base-q4_k_m.gguf" "Qwen3.5-0.8B-Base (No-Think Iso-Harness Control, Q4_K_M, 522 MB)" "qwen35_0_8b_base_nothink_v5"
run_eval_nothink "/workspace/models/inkling-2-distill-qwen3.5-0.8b-v5-q4_k_m.gguf" "Inkling-2-Distill-Qwen3.5-0.8B-v5 (No-Think, Q4_K_M, 522 MB)" "inkling_0_8b_v5"
run_eval_nothink "/workspace/models/inkling-2-distill-qwen3.5-0.8b-v5-wise07-q4_k_m.gguf" "Inkling-2-Distill-Qwen3.5-0.8B-v5 (WiSE-0.7, No-Think, Q4_K_M, 522 MB)" "inkling_0_8b_v5_wise07"

kill -TERM "$DAEMON_PID" 2>/dev/null || true

echo "[Wave5 6/6] Quality Gate Summary..."
echo "[Wave5-GATE] Wave-5 is experimental/unreleased. Do NOT upload or promote v5 checkpoints without a dedicated v5 evaluation committed alongside them."
if [ "${MGPU_PROMOTE_V5:-0}" = "1" ]; then
  echo "[Wave5-GATE] Refusing v5 promotion: MGPU_PROMOTE_V5 is not implemented; run dedicated eval + review first." >&2
  exit 1
fi
python3 -u - <<'PY'
import json
from pathlib import Path

b = Path("/workspace/bench_out")
for slug in (
    "qwen35_2b_base_nothink_v5",
    "inkling_2b_v5",
    "inkling_2b_v5_wise07",
    "qwen35_0_8b_base_nothink_v5",
    "inkling_0_8b_v5",
    "inkling_0_8b_v5_wise07",
):
    d = json.loads((b / f"industry_{slug}.json").read_text())
    sp = d["splits"]
    print(
        f"[QualityGate] {slug:28s} | MACRO={d['industry_macro_avg_pct']:5.2f}% | "
        f"bamb={sp['bamboogle']['sub_em_pct']:5.2f} | fr={sp['frames']['acc_pct']:5.2f} | "
        f"irrel={sp['bfcl_irrelevance']['acc_pct']:5.2f} | simp={sp['bfcl_live_simple']['ast_acc_pct']:5.2f} | "
        f"ifev={sp['ifeval']['prompt_level_strict_acc_pct']:5.2f} | gsm={sp['gsm8k']['acc_pct']:5.2f}",
        flush=True,
    )
PY

echo "WAVE5_ALL_COMPLETE"
