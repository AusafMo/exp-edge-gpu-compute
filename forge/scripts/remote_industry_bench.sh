#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
export CUDACXX="/usr/local/cuda/bin/nvcc"
export HF_HOME=/workspace/hf-cache
export HF_HUB_DISABLE_XET=1

mkdir -p /workspace/bench_out/submissions /workspace/models /workspace/fused /workspace/build /workspace/webui
echo "<html><body>mgpu-bench</body></html>" >/workspace/webui/index.html

echo "[IndustryBench 1/5] Waiting for active prebuild (if still finishing) & ensuring deps..."
while pgrep -f "cmake --build /workspace/llama-bin" >/dev/null 2>&1; do
  sleep 4
done

pip install --break-system-packages -q -U \
  "transformers>=4.57.0" safetensors huggingface_hub datasets langdetect absl-py immutabledict nltk sentencepiece protobuf gguf numpy
python3 -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"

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
fi

python3 -u - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B"):
    p = snapshot_download(repo)
    print(f"[HF-Base] Ready {repo} -> {p}", flush=True)
PY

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

build_gguf "$BASE_2B_DIR" "qwen3.5-2b-base"
build_gguf "$BASE_08B_DIR" "qwen3.5-0.8b-base"

echo "[IndustryBench 2/5] Booting C11 BearSSL mgpu-daemon-linux on 127.0.0.1:18080..."
pkill -f mgpu-daemon-linux 2>/dev/null || true
MGPU_DATA_DIR="/workspace/empty_models" \
MGPU_WEBUI_DIR="/workspace/webui" \
MGPU_SERVER_BIN="/bin/false" \
/workspace/build/mgpu-daemon-linux 18080 >/workspace/daemon.log 2>&1 &
DAEMON_PID=$!
sleep 2

curl -sf -X POST http://127.0.0.1:18080/api/search \
  -H "Content-Type: application/json" \
  -d '{"q":"Citibank founded year","search_mode":"direct"}' | head -c 180
echo ""
echo "[Daemon] C11 BearSSL /api/search verified live!"

run_eval_for_gguf() {
  local gguf_path="$1"
  local label="$2"
  local slug="$3"

  if [ -s "/workspace/bench_out/industry_${slug}.json" ]; then
    if grep -q '"industry_macro_avg_pct"' "/workspace/bench_out/industry_${slug}.json"; then
      echo "[Skip] Already completed /workspace/bench_out/industry_${slug}.json"
      return 0
    fi
  fi

  echo "=================================================================="
  echo "[Eval] ${label} (${slug}) on 16-slot CUDA llama-server..."
  echo "=================================================================="
  pkill -f "llama-server" 2>/dev/null || true
  sleep 1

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
}

# All lossless rank-96 PEFT adapters are ALREADY live on MoAusaf HF Hub! Pull, fuse, push 7.6 GB weights @ 10 Gbps, then evaluate!
echo "[IndustryBench 3/5] Pulling lossless rank-96 PEFT adapters from MoAusaf HF Hub at 10 Gbps..."
python3 -u - <<'PY'
import shutil, time
from pathlib import Path
from huggingface_hub import hf_hub_download

tok = Path("/workspace/.hf_tok").read_text().strip() if Path("/workspace/.hf_tok").exists() else None

for repo_id, dst_name in [
    ("MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v2-GGUF", "adapter_2b_v2"),
    ("MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v2-GGUF", "adapter_0_8b_v2"),
]:
    dst = Path("/workspace") / dst_name
    dst.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            for fn in ("adapter_config.json", "adapter_model.safetensors"):
                p = hf_hub_download(repo_id=repo_id, filename=f"peft_adapter_r96/{fn}", token=tok)
                shutil.copy2(p, dst / fn)
            print(f"[HF-Adapter] Pulled {repo_id} -> {dst}", flush=True)
            break
        except Exception as e:
            print(f"[HF-Adapter] Waiting for {repo_id} upload to finalize ({str(e)[:80]})...", flush=True)
            time.sleep(8)
PY

echo "[IndustryBench 4/5] Fusing BF16 Safetensors, Quantizing Q4_K_M GGUFs & Pushing 7.6 GB Weights to MoAusaf HF Hub @ 10 Gbps..."
python3 /workspace/fuse_peft_cpu.py --base Qwen/Qwen3.5-2B --adapter /workspace/adapter_2b_v2 --out /workspace/fused/inkling_2b_v2
python3 /workspace/fuse_peft_cpu.py --base Qwen/Qwen3.5-0.8B --adapter /workspace/adapter_0_8b_v2 --out /workspace/fused/inkling_0_8b_v2

build_gguf "/workspace/fused/inkling_2b_v2" "inkling-2-distill-qwen3.5-2b-v2"
build_gguf "/workspace/fused/inkling_0_8b_v2" "inkling-2-distill-qwen3.5-0.8b-v2"

# Push all 4 heavy binary weight artifacts (4.2 GB + 1.6 GB BF16 + 1.26 GB + 522 MB GGUF) over 10 Gbps datacenter uplink!
python3 -u - <<'PY'
import time
from pathlib import Path
from huggingface_hub import HfApi

tok = Path("/workspace/.hf_tok").read_text().strip()
api = HfApi(token=tok)

t0 = time.time()
api.upload_folder(
    repo_id="MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v2",
    repo_type="model",
    folder_path="/workspace/fused/inkling_2b_v2",
    ignore_patterns=["README.md"],
    commit_message="Upload fused BF16 Safetensors weights (186/186 all-linear SFT + GRPO)",
)
print(f"[HF-10Gbps] Uploaded MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v2 BF16 in {time.time()-t0:.1f}s!", flush=True)

t1 = time.time()
api.upload_file(
    path_or_fileobj="/workspace/models/inkling-2-distill-qwen3.5-2b-v2-q4_k_m.gguf",
    path_in_repo="inkling-2-distill-qwen3.5-2b-v2-q4_k_m.gguf",
    repo_id="MoAusaf/Inkling-2-Distill-Qwen3.5-2B-v2-GGUF",
    repo_type="model",
    commit_message="Upload 1.26 GB Q4_K_M edge GGUF artifact",
)
print(f"[HF-10Gbps] Uploaded 2B-v2 Q4_K_M GGUF in {time.time()-t1:.1f}s!", flush=True)

t2 = time.time()
api.upload_folder(
    repo_id="MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v2",
    repo_type="model",
    folder_path="/workspace/fused/inkling_0_8b_v2",
    ignore_patterns=["README.md"],
    commit_message="Upload fused BF16 Safetensors weights (186/186 all-linear SFT + GRPO)",
)
print(f"[HF-10Gbps] Uploaded MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v2 BF16 in {time.time()-t2:.1f}s!", flush=True)

t3 = time.time()
api.upload_file(
    path_or_fileobj="/workspace/models/inkling-2-distill-qwen3.5-0.8b-v2-q4_k_m.gguf",
    path_in_repo="inkling-2-distill-qwen3.5-0.8b-v2-q4_k_m.gguf",
    repo_id="MoAusaf/Inkling-2-Distill-Qwen3.5-0.8B-v2-GGUF",
    repo_type="model",
    commit_message="Upload 522 MB Q4_K_M edge GGUF artifact",
)
print(f"[HF-10Gbps] Uploaded 0.8B-v2 Q4_K_M GGUF in {time.time()-t3:.1f}s!", flush=True)
PY

echo "[IndustryBench 5/5] Evaluating Distilled v2 Release Models & Base Controls (4 models x 1,514 official items)..."
run_eval_for_gguf "/workspace/models/inkling-2-distill-qwen3.5-2b-v2-q4_k_m.gguf" "Inkling-2-Distill-Qwen3.5-2B-v2 (Q4_K_M, 1.26 GB)" "inkling_2b_v2"
run_eval_for_gguf "/workspace/models/qwen3.5-2b-base-q4_k_m.gguf" "Qwen3.5-2B-Base (Undistilled Control, Q4_K_M, 1.26 GB)" "qwen35_2b_base"
run_eval_for_gguf "/workspace/models/inkling-2-distill-qwen3.5-0.8b-v2-q4_k_m.gguf" "Inkling-2-Distill-Qwen3.5-0.8B-v2 (Q4_K_M, 522 MB)" "inkling_0_8b_v2"
run_eval_for_gguf "/workspace/models/qwen3.5-0.8b-base-q4_k_m.gguf" "Qwen3.5-0.8B-Base (Undistilled Control, Q4_K_M, 522 MB)" "qwen35_0_8b_base"

rm -f /workspace/.hf_tok
kill -TERM "$DAEMON_PID" 2>/dev/null || true
echo "INDUSTRY_BENCH_ALL_COMPLETE"
