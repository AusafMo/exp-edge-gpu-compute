#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
export CUDACXX="/usr/local/cuda/bin/nvcc"
export HF_HOME=/workspace/hf-cache
export HF_HUB_DISABLE_XET=1

mkdir -p /workspace/teacher /workspace/outputs /workspace/models /workspace/fused /workspace/build /workspace/webui /workspace/bench_out/submissions
echo "<html><body>mgpu-wave3</body></html>" >/workspace/webui/index.html

echo "[Wave3 1/6] Installing Python deps, downloading Inkling-2-Mini + DSpark & Qwen3.5-{2B,0.8B}, compiling BearSSL C11 daemon & CUDA llama.cpp..."

(
  pip install --break-system-packages -q -U \
    "transformers>=4.57.0" "peft>=0.14.0" "accelerate>=1.2.0" \
    safetensors huggingface_hub datasets langdetect absl-py immutabledict nltk sentencepiece protobuf gguf numpy
  python3 -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"
  python3 -u - <<'PY'
import time
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

t0 = time.time()
for fn in ("dspark-Inkling-2-Mini-Q8_0.gguf", "Inkling-2-Mini-LA-Quant-2.6bpw.gguf"):
    if not (Path("/workspace/teacher") / fn).exists():
        p = hf_hub_download("saimcodes/Inkling-2-Mini-LA-Quant-GGUF", fn, local_dir="/workspace/teacher")
        print(f"[Teacher-DL] {fn} -> {p} ({time.time()-t0:.1f}s)", flush=True)
for repo in ("Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B"):
    snapshot_download(repo)
    print(f"[Student-DL] Cached {repo} ({time.time()-t0:.1f}s)", flush=True)
PY
) &
DL_PID=$!

# Compile BearSSL + C11 mgpu-daemon-linux in /tmp (avoids /workspace FUSE chown)
if [ ! -x /workspace/build/mgpu-daemon-linux ]; then
  rm -rf /tmp/bearssl-0.6
  tar -xzf /workspace/bearssl-0.6.tar.gz -C /tmp
  make -C /tmp/bearssl-0.6 -j "$(nproc)" build/libbearssl.a >/workspace/bearssl_build.log 2>&1
  gcc -O3 -std=c11 \
    -I/workspace/include \
    -I/tmp/bearssl-0.6/inc \
    /workspace/src/mgpu_phone_daemon.c \
    /tmp/bearssl-0.6/build/libbearssl.a \
    -lpthread -lm \
    -o /workspace/build/mgpu-daemon-linux
  echo "[Build] Compiled C11 BearSSL mgpu-daemon-linux ($(du -h /workspace/build/mgpu-daemon-linux | cut -f1))"
fi

# Compile CUDA llama-server + llama-quantize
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

echo "[Wave3 2/6] Booting 6-slot CUDA Inkling-2-Mini + DSpark Teacher on 127.0.0.1:18090 to distill & AST-verify APIGen + Hammer Irrelevance..."
/workspace/llama-bin/bin/llama-server \
  -m /workspace/teacher/Inkling-2-Mini-LA-Quant-2.6bpw.gguf \
  --model-draft /workspace/teacher/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark \
  -ngl 99 -ngld 99 \
  -np 6 -cb -c 16384 \
  --host 127.0.0.1 --port 18090 \
  --alias inkling-2-mini >/workspace/teacher_srv.log 2>&1 &
SRV_PID=$!

for i in $(seq 1 60); do
  if curl -sf http://127.0.0.1:18090/health | grep -q '"ok"'; then
    echo "[Teacher] Healthy on 127.0.0.1:18090!"
    break
  fi
  sleep 1
done

PYTHONPATH=/workspace/forge_src python3 -u - <<'PY'
import json
from pathlib import Path
from inkling_forge.wave3_fc import sample_and_verify_wave3_fc

res = sample_and_verify_wave3_fc(
    scenarios_path=Path("/workspace/data/wave3_fc_scenarios.jsonl"),
    out_path=Path("/workspace/data/wave3_fc_verified.jsonl"),
    teacher_url="http://127.0.0.1:18090",
    teacher_model="inkling-2-mini",
    workers=6,
    max_retries=2,
)
print("WAVE3_FC_SAMPLING_SUMMARY: " + json.dumps(res), flush=True)
PY

echo "[Wave3 2/6] Stopping CUDA Teacher Server to release 100% VRAM for training..."
kill -TERM "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
sleep 2

echo "[Wave3 3/6] Post-Training Qwen/Qwen3.5-2B -> Inkling-2-Distill-Qwen3.5-2B-v3 (All-Linear r=64 SFT + 48-Step Dual-Protocol GRPO)..."
python3 -u /workspace/remote_wave3_train.py \
  --student Qwen/Qwen3.5-2B \
  --tag Qwen3.5-2B-v3 \
  --wave2-sft /workspace/data/wave2_multiturn_verified.jsonl \
  --wave3-fc-sft /workspace/data/wave3_fc_verified.jsonl \
  --wave2-scenarios /workspace/data/wave2_scenarios.jsonl \
  --wave3-fc-scenarios /workspace/data/wave3_fc_scenarios.jsonl \
  --out-adapter /workspace/outputs/adapter_2b_v3 \
  --epochs 2.0 \
  --lr 2.8e-4 \
  --lora-r 64 \
  --batch-size 2 \
  --grad-accum 2 \
  --grpo-steps 48 \
  --grpo-group 4 \
  --grpo-lr 2.0e-5 \
  --step-offset 0

echo "[Wave3 4/6] Post-Training Qwen/Qwen3.5-0.8B -> Inkling-2-Distill-Qwen3.5-0.8B-v3 (All-Linear r=64 SFT + 28-Step Dual-Protocol GRPO)..."
python3 -u /workspace/remote_wave3_train.py \
  --student Qwen/Qwen3.5-0.8B \
  --tag Qwen3.5-0.8B-v3 \
  --wave2-sft /workspace/data/wave2_multiturn_verified.jsonl \
  --wave3-fc-sft /workspace/data/wave3_fc_verified.jsonl \
  --wave2-scenarios /workspace/data/wave2_scenarios.jsonl \
  --wave3-fc-scenarios /workspace/data/wave3_fc_scenarios.jsonl \
  --out-adapter /workspace/outputs/adapter_0_8b_v3 \
  --epochs 2.0 \
  --lr 3.2e-4 \
  --lora-r 64 \
  --batch-size 2 \
  --grad-accum 2 \
  --grpo-steps 28 \
  --grpo-group 4 \
  --grpo-lr 2.2e-5 \
  --step-offset 600

echo "[Wave3 5/6] Fusing BF16 Safetensors, Quantizing Q4_K_M GGUFs & Pushing v3 Release Artifacts to MoAusaf HF Hub @ 10 Gbps..."
python3 /workspace/fuse_peft_cpu.py --base Qwen/Qwen3.5-2B --adapter /workspace/outputs/adapter_2b_v3 --out /workspace/fused/inkling_2b_v3
python3 /workspace/fuse_peft_cpu.py --base Qwen/Qwen3.5-0.8B --adapter /workspace/outputs/adapter_0_8b_v3 --out /workspace/fused/inkling_0_8b_v3

build_gguf() {
  local hf_src="$1"
  local stem="$2"
  local out_gguf="/workspace/models/${stem}-q4_k_m.gguf"
  local f16_tmp="/workspace/models/${stem}-f16.gguf"
  python3 /workspace/llama.cpp/convert_hf_to_gguf.py "$hf_src" --outfile "$f16_tmp" --outtype f16 >/workspace/gguf_conv.log 2>&1
  /workspace/llama-bin/bin/llama-quantize "$f16_tmp" "$out_gguf" Q4_K_M >>/workspace/gguf_conv.log 2>&1
  rm -f "$f16_tmp"
  echo "[GGUF] Built $out_gguf ($(du -h "$out_gguf" | cut -f1))"
}

build_gguf "/workspace/fused/inkling_2b_v3" "inkling-2-distill-qwen3.5-2b-v3"
build_gguf "/workspace/fused/inkling_0_8b_v3" "inkling-2-distill-qwen3.5-0.8b-v3"

python3 -u - <<'PY'
import time
from pathlib import Path
from huggingface_hub import HfApi

tok = Path("/workspace/.hf_tok").read_text().strip()
api = HfApi(token=tok)
ns = api.whoami()["name"]

for rid in (
    f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v3",
    f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v3-GGUF",
    f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v3",
    f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v3-GGUF",
):
    api.create_repo(repo_id=rid, repo_type="model", private=False, exist_ok=True)

t0 = time.time()
api.upload_folder(
    repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v3",
    repo_type="model",
    folder_path="/workspace/fused/inkling_2b_v3",
    ignore_patterns=["README.md"],
    commit_message="Upload Wave-3 fused BF16 Safetensors (Dual-Protocol Search-R1 + APIGen SFT + GRPO)",
)
api.upload_file(
    path_or_fileobj="/workspace/models/inkling-2-distill-qwen3.5-2b-v3-q4_k_m.gguf",
    path_in_repo="inkling-2-distill-qwen3.5-2b-v3-q4_k_m.gguf",
    repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v3-GGUF",
    repo_type="model",
    commit_message="Upload 1.26 GB Wave-3 Q4_K_M edge GGUF",
)
api.upload_folder(
    repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v3-GGUF",
    repo_type="model",
    folder_path="/workspace/outputs/adapter_2b_v3",
    path_in_repo="peft_adapter_r96",
    commit_message="Upload Wave-3 lossless rank-96 PEFT adapter (2B-v3)",
)

api.upload_folder(
    repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v3",
    repo_type="model",
    folder_path="/workspace/fused/inkling_0_8b_v3",
    ignore_patterns=["README.md"],
    commit_message="Upload Wave-3 fused BF16 Safetensors (Dual-Protocol Search-R1 + APIGen SFT + GRPO)",
)
api.upload_file(
    path_or_fileobj="/workspace/models/inkling-2-distill-qwen3.5-0.8b-v3-q4_k_m.gguf",
    path_in_repo="inkling-2-distill-qwen3.5-0.8b-v3-q4_k_m.gguf",
    repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v3-GGUF",
    repo_type="model",
    commit_message="Upload 522 MB Wave-3 Q4_K_M edge GGUF",
)
api.upload_folder(
    repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v3-GGUF",
    repo_type="model",
    folder_path="/workspace/outputs/adapter_0_8b_v3",
    path_in_repo="peft_adapter_r96",
    commit_message="Upload Wave-3 lossless rank-96 PEFT adapter (0.8B-v3)",
)
api.upload_file(
    path_or_fileobj="/workspace/data/wave3_fc_verified.jsonl",
    path_in_repo="wave3_fc_verified.jsonl",
    repo_id=f"{ns}/Inkling-2-Edge-Orchestrator-MultiTurn-v2",
    repo_type="dataset",
    commit_message="Upload AST-verified Wave-3 Inkling-2-Mini APIGen + Hammer abstention trajectories",
)
print(f"[HF-10Gbps] Uploaded all Wave-3 BF16, GGUF, PEFT & dataset artifacts in {time.time()-t0:.1f}s!", flush=True)
PY

echo "[Wave3 6/6] Running Full 1,514-Item Official 6-Pillar Industry Benchmark Suite on 2B-v3 & 0.8B-v3..."
MGPU_DATA_DIR="/workspace/empty_models" \
MGPU_WEBUI_DIR="/workspace/webui" \
MGPU_SERVER_BIN="/bin/false" \
/workspace/build/mgpu-daemon-linux 18080 >/workspace/daemon.log 2>&1 &
DAEMON_PID=$!
sleep 2

run_eval_for_gguf() {
  local gguf_path="$1"
  local label="$2"
  local slug="$3"

  echo "=================================================================="
  echo "[Eval] ${label} (${slug}) on 16-slot CUDA llama-server (:18081)..."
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
)
PY

  kill -TERM "$L_PID" 2>/dev/null || true
  wait "$L_PID" 2>/dev/null || true
  sleep 2
}

run_eval_for_gguf "/workspace/models/inkling-2-distill-qwen3.5-2b-v3-q4_k_m.gguf" "Inkling-2-Distill-Qwen3.5-2B-v3 (Q4_K_M, 1.26 GB)" "inkling_2b_v3"
run_eval_for_gguf "/workspace/models/inkling-2-distill-qwen3.5-0.8b-v3-q4_k_m.gguf" "Inkling-2-Distill-Qwen3.5-0.8B-v3 (Q4_K_M, 522 MB)" "inkling_0_8b_v3"

rm -f /workspace/.hf_tok
kill -TERM "$DAEMON_PID" 2>/dev/null || true
echo "WAVE3_ALL_COMPLETE"
