#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
export CUDACXX="/usr/local/cuda/bin/nvcc"
export HF_HOME=/workspace/hf-cache
export HF_HUB_DISABLE_XET=1

mkdir -p /workspace/outputs /workspace/models /workspace/fused /workspace/build /workspace/webui /workspace/bench_out/submissions /workspace/empty_models
echo "<html><body>mgpu-wave4</body></html>" >/workspace/webui/index.html

echo "[Wave4 1/5] Installing Python deps, caching Qwen3.5-{2B,0.8B}, and compiling hardened C11 BearSSL daemon & CUDA llama.cpp..."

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

# Compile hardened BearSSL + C11 mgpu-daemon-linux (with BearSSL download fallback if tarball not pre-staged)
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

echo "[Wave4 2/5] Post-Training Qwen/Qwen3.5-2B -> Inkling-2-Distill-Qwen3.5-2B-v4 (r=32+16=48, lr=6e-5 + 32 Active GRPO Updates)..."
python3 -u /workspace/remote_wave4_train.py \
  --student Qwen/Qwen3.5-2B \
  --tag Qwen3.5-2B-v4 \
  --sft-data /workspace/data/wave4_v4_verified.jsonl \
  --grpo-scenarios /workspace/data/wave4_v4_grpo_scenarios.jsonl \
  --out-adapter /workspace/outputs/adapter_2b_v4 \
  --epochs 1.5 \
  --lr 6.0e-5 \
  --lora-r 32 \
  --grpo-r 16 \
  --batch-size 2 \
  --grad-accum 4 \
  --grpo-steps 32 \
  --grpo-group 4 \
  --grpo-lr 1.0e-5 \
  --step-offset 0

echo "[Wave4 3/5] Post-Training Qwen/Qwen3.5-0.8B -> Inkling-2-Distill-Qwen3.5-0.8B-v4 (Gentle Capacity-Matched r=16+8=24, lr=4e-5 + 24 Active GRPO Updates)..."
python3 -u /workspace/remote_wave4_train.py \
  --student Qwen/Qwen3.5-0.8B \
  --tag Qwen3.5-0.8B-v4 \
  --sft-data /workspace/data/wave4_v4_verified.jsonl \
  --grpo-scenarios /workspace/data/wave4_v4_grpo_scenarios.jsonl \
  --out-adapter /workspace/outputs/adapter_0_8b_v4 \
  --epochs 1.2 \
  --lr 4.0e-5 \
  --lora-r 16 \
  --grpo-r 8 \
  --exclude-deltanet-gates \
  --batch-size 2 \
  --grad-accum 4 \
  --grpo-steps 24 \
  --grpo-group 4 \
  --grpo-lr 6.0e-6 \
  --step-offset 400

echo "[Wave4 4/5] Fusing BF16, Quantizing Q4_K_M GGUFs, and Running Full 6-Split Evaluations BEFORE Any HF Upload..."
python3 /workspace/fuse_peft_cpu.py --base Qwen/Qwen3.5-2B --adapter /workspace/outputs/adapter_2b_v4 --out /workspace/fused/inkling_2b_v4
python3 /workspace/fuse_peft_cpu.py --base Qwen/Qwen3.5-0.8B --adapter /workspace/outputs/adapter_0_8b_v4 --out /workspace/fused/inkling_0_8b_v4

build_gguf() {
  local hf_src="$1"
  local stem="$2"
  local out_gguf="/workspace/models/${stem}-q4_k_m.gguf"
  if [ -s "$out_gguf" ]; then
    echo "[GGUF] Cached $out_gguf"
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

build_gguf "/workspace/fused/inkling_2b_v4" "inkling-2-distill-qwen3.5-2b-v4"
build_gguf "/workspace/fused/inkling_0_8b_v4" "inkling-2-distill-qwen3.5-0.8b-v4"
build_gguf "$BASE_2B_DIR" "qwen3.5-2b-base"
build_gguf "$BASE_08B_DIR" "qwen3.5-0.8b-base"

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
  local enable_think="$4"

  echo "=================================================================="
  echo "[Eval] ${label} (${slug}) | enable_thinking=${enable_think}"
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
  curl -sf http://127.0.0.1:18081/health | grep -q '"ok"'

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
    enable_thinking=("${enable_think}" == "1"),
)
PY

  kill -TERM "$L_PID" 2>/dev/null || true
  wait "$L_PID" 2>/dev/null || true
  sleep 2
}

# Run full 1,514-item 6-split suite on 2B-v4, 0.8B-v4, AND both No-Think Base models under identical native-tools harness!
run_eval_for_gguf "/workspace/models/inkling-2-distill-qwen3.5-2b-v4-q4_k_m.gguf" "Inkling-2-Distill-Qwen3.5-2B-v4 (Q4_K_M, 1.26 GB)" "inkling_2b_v4" "1"
run_eval_for_gguf "/workspace/models/inkling-2-distill-qwen3.5-0.8b-v4-q4_k_m.gguf" "Inkling-2-Distill-Qwen3.5-0.8B-v4 (Q4_K_M, 522 MB)" "inkling_0_8b_v4" "1"
run_eval_for_gguf "/workspace/models/qwen3.5-2b-base-q4_k_m.gguf" "Qwen3.5-2B-Base (No-Think Iso-Harness Control, Q4_K_M, 1.26 GB)" "qwen35_2b_base_nothink_v4harness" "0"
run_eval_for_gguf "/workspace/models/qwen3.5-0.8b-base-q4_k_m.gguf" "Qwen3.5-0.8B-Base (No-Think Iso-Harness Control, Q4_K_M, 522 MB)" "qwen35_0_8b_base_nothink_v4harness" "0"

kill -TERM "$DAEMON_PID" 2>/dev/null || true

echo "[Wave4 5/5] Quality Gate Check & Post-Eval Hugging Face Upload..."
if [ -s /workspace/.hf_tok ]; then
  python3 -u - <<'PY'
import json
import time
from pathlib import Path
from huggingface_hub import HfApi

b_dir = Path("/workspace/bench_out")
m_2b_v4 = json.loads((b_dir / "industry_inkling_2b_v4.json").read_text())["industry_macro_avg_pct"]
m_08_v4 = json.loads((b_dir / "industry_inkling_0_8b_v4.json").read_text())["industry_macro_avg_pct"]
m_2b_nt = json.loads((b_dir / "industry_qwen35_2b_base_nothink_v4harness.json").read_text())["industry_macro_avg_pct"]
m_08_nt = json.loads((b_dir / "industry_qwen35_0_8b_base_nothink_v4harness.json").read_text())["industry_macro_avg_pct"]

print(f"[QualityGate] 2B-v4={m_2b_v4:.2f}% vs 2B-NoThink={m_2b_nt:.2f}% | 0.8B-v4={m_08_v4:.2f}% vs 0.8B-NoThink={m_08_nt:.2f}%", flush=True)
if m_2b_v4 <= m_2b_nt or m_08_v4 <= m_08_nt:
    print("[QualityGate] WARNING: v4 did not exceed No-Think macro on one or both tiers; skipping automatic HF Hub push so human/caller can inspect!", flush=True)
else:
    tok = Path("/workspace/.hf_tok").read_text().strip()
    api = HfApi(token=tok)
    ns = api.whoami()["name"]

    for rid in (
        f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v4",
        f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v4-GGUF",
        f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v4",
        f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v4-GGUF",
    ):
        api.create_repo(repo_id=rid, repo_type="model", private=False, exist_ok=True)
    api.create_repo(repo_id=f"{ns}/Inkling-2-Edge-Orchestrator-MultiTurn-v2", repo_type="dataset", private=False, exist_ok=True)

    t0 = time.time()
    api.upload_folder(
        repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v4",
        repo_type="model",
        folder_path="/workspace/fused/inkling_2b_v4",
        ignore_patterns=["README.md"],
        commit_message="Upload verified Wave-4 BF16 Safetensors (post-eval quality gate passed)",
    )
    api.upload_file(
        path_or_fileobj="/workspace/models/inkling-2-distill-qwen3.5-2b-v4-q4_k_m.gguf",
        path_in_repo="inkling-2-distill-qwen3.5-2b-v4-q4_k_m.gguf",
        repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v4-GGUF",
        repo_type="model",
        commit_message="Upload verified 1.26 GB Wave-4 Q4_K_M edge GGUF",
    )
    api.upload_folder(
        repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v4-GGUF",
        repo_type="model",
        folder_path="/workspace/outputs/adapter_2b_v4",
        path_in_repo="peft_adapter_r48",
        commit_message="Upload Wave-4 rank-48 PEFT adapter (2B-v4)",
    )

    api.upload_folder(
        repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v4",
        repo_type="model",
        folder_path="/workspace/fused/inkling_0_8b_v4",
        ignore_patterns=["README.md"],
        commit_message="Upload verified Wave-4 BF16 Safetensors (post-eval quality gate passed)",
    )
    api.upload_file(
        path_or_fileobj="/workspace/models/inkling-2-distill-qwen3.5-0.8b-v4-q4_k_m.gguf",
        path_in_repo="inkling-2-distill-qwen3.5-0.8b-v4-q4_k_m.gguf",
        repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v4-GGUF",
        repo_type="model",
        commit_message="Upload verified 522 MB Wave-4 Q4_K_M edge GGUF",
    )
    api.upload_folder(
        repo_id=f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v4-GGUF",
        repo_type="model",
        folder_path="/workspace/outputs/adapter_0_8b_v4",
        path_in_repo="peft_adapter_r24",
        commit_message="Upload Wave-4 rank-24 PEFT adapter (0.8B-v4)",
    )
    api.upload_file(
        path_or_fileobj="/workspace/data/wave4_v4_verified.jsonl",
        path_in_repo="wave4_v4_verified.jsonl",
        repo_id=f"{ns}/Inkling-2-Edge-Orchestrator-MultiTurn-v2",
        repo_type="dataset",
        commit_message="Upload Wave-4 decontaminated 850-trajectory verified dataset",
    )
    for fn in ("LICENSE", "NOTICE"):
        p_fn = Path(f"/workspace/{fn}")
        if p_fn.exists():
            for rid in (
                f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v4",
                f"{ns}/Inkling-2-Distill-Qwen3.5-2B-v4-GGUF",
                f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v4",
                f"{ns}/Inkling-2-Distill-Qwen3.5-0.8B-v4-GGUF",
            ):
                api.upload_file(path_or_fileobj=str(p_fn), path_in_repo=fn, repo_id=rid, repo_type="model", commit_message=f"Add {fn}")
    print(f"[HF-10Gbps] Quality gate passed & uploaded all Wave-4 artifacts in {time.time()-t0:.1f}s!", flush=True)
PY
fi

rm -f /workspace/.hf_tok
echo "WAVE4_ALL_COMPLETE"
