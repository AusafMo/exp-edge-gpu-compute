#!/usr/bin/env bash
set -euo pipefail

# push_v3_to_phone.sh — Syncs Wave-3 (`v3`) Q4_K_M Edge GGUFs (`2B-v3` 1.26 GB + `0.8B-v3` 522 MB),
#                       pure-C11 BearSSL `mgpu-daemon` (Android ARM64), and Web UI to a connected Android phone,
#                       then restarts the SIGHUP-immune MGPU Console on http://127.0.0.1:8080.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ADB="${ROOT_DIR}/tools/platform-tools/adb"

if [[ ! -x "${ADB}" ]]; then
    ADB="$(command -v adb || true)"
fi
if [[ -z "${ADB}" ]]; then
    echo "Error: adb not found" >&2
    exit 1
fi

DEV_COUNT="$("${ADB}" devices | awk 'NR>1 && $2=="device" {c++} END {print c+0}')"
if [[ "${DEV_COUNT}" -eq 0 ]]; then
    echo "[mgpu-phone-sync] No Android device currently connected over USB/ADB."
    echo "Plug in your phone (USB debugging enabled) and re-run:"
    echo "  ./scripts/push_v3_to_phone.sh"
    exit 2
fi

MODEL_2B="${ROOT_DIR}/models/inkling-2-distill-qwen3.5-2b-v3-q4_k_m.gguf"
MODEL_08B="${ROOT_DIR}/models/inkling-2-distill-qwen3.5-0.8b-v3-q4_k_m.gguf"

for f in "${MODEL_2B}" "${MODEL_08B}" "${ROOT_DIR}/build/mgpu-daemon"; do
    if [[ ! -f "${f}" ]]; then
        echo "Error: missing required artifact: ${f}" >&2
        exit 1
    fi
done

echo "[1/3] Pushing Inkling-2-Distill-Qwen3.5-0.8B-v3 Q4_K_M (522 MB) -> /data/local/tmp/inkling-2-distill-qwen3.5-0.8b-q4_k_m.gguf ..."
"${ADB}" push "${MODEL_08B}" /data/local/tmp/inkling-2-distill-qwen3.5-0.8b-q4_k_m.gguf

if [[ "${SKIP_2B:-0}" != "1" ]]; then
    echo "[2/3] Pushing Inkling-2-Distill-Qwen3.5-2B-v3 Q4_K_M (1.26 GB) -> /data/local/tmp/inkling-2-distill-qwen3.5-2b-q4_k_m.gguf ..."
    "${ADB}" push "${MODEL_2B}" /data/local/tmp/inkling-2-distill-qwen3.5-2b-q4_k_m.gguf
else
    echo "[2/3] Skipping 2B-v3 push (SKIP_2B=1)."
fi

echo "[3/3] Syncing C11 BearSSL mgpu-daemon + Web UI & launching http://127.0.0.1:8080 on phone..."
"${ROOT_DIR}/scripts/start_phone_app.sh"
