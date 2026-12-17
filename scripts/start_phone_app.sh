#!/usr/bin/env bash
set -euo pipefail

# start_phone_app.sh — Deploys and launches the offline MGPU Bare-Metal Edge AI
# Console directly on a connected Android phone (survives USB disconnect).
#
#   Port 8080: mgpu-daemon (C11 BearSSL supervisor, loopback only, serving Web UI + /api/*)
#   Port 8081: Active single-slot llama-server-mgpu (-fit off -np 1, loopback only) managed by mgpu-daemon

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ADB="${ROOT_DIR}/tools/platform-tools/adb"

if [[ ! -x "${ADB}" ]]; then
    ADB="$(command -v adb || true)"
fi
if [[ -z "${ADB}" ]]; then
    echo "Error: adb not found" >&2
    exit 1
fi

echo "[1/3] Syncing MGPU Console UI, supervisor daemon, and inference engine..."
"${ADB}" shell "mkdir -p /data/local/tmp/webui"
"${ADB}" push "${ROOT_DIR}/app/webui/index.html" /data/local/tmp/webui/index.html >/dev/null
"${ADB}" push "${ROOT_DIR}/app/webui/manifest.json" /data/local/tmp/webui/manifest.json >/dev/null
"${ADB}" push "${ROOT_DIR}/build/mgpu-daemon" /data/local/tmp/mgpu-daemon >/dev/null
"${ADB}" push "${ROOT_DIR}/build/llama-mgpu/bin/llama-server" /data/local/tmp/llama-server-mgpu >/dev/null
# Hosted search keys are OPT-IN ONLY. By default nothing is read from ~/.env or
# other repos and any stale on-device key file is removed.
if [[ "${MGPU_PUSH_HOSTED_KEYS:-0}" == "1" ]]; then
    tmp_env="$(mktemp)"
    if [[ -n "${SERPER_API_KEY:-}" ]]; then
        printf 'SERPER_API_KEY=%s\n' "${SERPER_API_KEY}" >> "${tmp_env}"
    fi
    if [[ -n "${FIRECRAWL_API_KEY:-}" ]]; then
        printf 'FIRECRAWL_API_KEY=%s\n' "${FIRECRAWL_API_KEY}" >> "${tmp_env}"
    fi
    if [[ -s "${tmp_env}" ]]; then
        "${ADB}" push "${tmp_env}" /data/local/tmp/mgpu.env >/dev/null
        "${ADB}" shell "chmod 600 /data/local/tmp/mgpu.env"
        echo "Hosted-mode keys pushed (MGPU_ENABLE_HOSTED=1 is also required at daemon startup)."
    else
        "${ADB}" shell "rm -f /data/local/tmp/mgpu.env"
        echo "MGPU_PUSH_HOSTED_KEYS=1 but SERPER_API_KEY/FIRECRAWL_API_KEY are not exported; no keys pushed."
    fi
    rm -f "${tmp_env}"
else
    "${ADB}" shell "rm -f /data/local/tmp/mgpu.env"
fi
"${ADB}" shell "chmod +x /data/local/tmp/mgpu-daemon /data/local/tmp/llama-server-mgpu"

echo "[2/3] Starting SIGHUP-immune MGPU Supervisor on http://127.0.0.1:8080..."
"${ADB}" shell "killall -9 mgpu-daemon llama-server-mgpu 2>/dev/null || true"
sleep 1
HOSTED_ENV=""
if [[ "${MGPU_ENABLE_HOSTED:-0}" == "1" ]]; then
    HOSTED_ENV="MGPU_ENABLE_HOSTED=1 "
fi
"${ADB}" shell "MGPU_ENV_FILE=/data/local/tmp/mgpu.env ${HOSTED_ENV}nohup setsid /data/local/tmp/mgpu-daemon 8080 </dev/null >/data/local/tmp/mgpu-daemon.log 2>&1 & sleep 1"

sleep 3
echo "[3/3] Waking phone screen and opening MGPU Console in Chrome..."
"${ADB}" shell "input keyevent KEYCODE_WAKEUP >/dev/null 2>&1 || true; am start -a android.intent.action.VIEW -d 'http://127.0.0.1:8080' com.android.chrome >/dev/null 2>&1 || am start -a android.intent.action.VIEW -d 'http://127.0.0.1:8080' >/dev/null 2>&1 || true"

echo "Done! MGPU Console is live on the phone at http://127.0.0.1:8080 (safe to unplug USB)."
