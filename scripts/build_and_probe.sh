#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NDK_DIR="$PROJECT_DIR/tools/android-ndk-r27c"
ADB="$PROJECT_DIR/tools/platform-tools/adb"
BUILD_DIR="$PROJECT_DIR/build"
BENCH_DIR="$PROJECT_DIR/bench"

CLANG="$NDK_DIR/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android29-clang"
STRIP="$NDK_DIR/toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-strip"

mkdir -p "$BUILD_DIR" "$BENCH_DIR"

echo "=== [1/3] Cross-compiling mgpu-probe (aarch64-linux-android29, -O3 -flto) ==="
"$CLANG" \
    -std=c11 -O3 -flto -Wall -Wextra \
    -mcpu=cortex-a76 \
    -I"$PROJECT_DIR/include" \
    "$PROJECT_DIR/src/mgpu_probe.c" \
    -ldl \
    -o "$BUILD_DIR/mgpu-probe"

"$STRIP" "$BUILD_DIR/mgpu-probe"
ls -lh "$BUILD_DIR/mgpu-probe"

echo "=== [2/3] Deploying to Realme 8i (/data/local/tmp/mgpu-probe) ==="
"$ADB" push "$BUILD_DIR/mgpu-probe" /data/local/tmp/mgpu-probe
"$ADB" shell "chmod 755 /data/local/tmp/mgpu-probe"

echo "=== [3/3] Executing Bare-Metal Silicon & Driver Probe on Realme 8i ==="
"$ADB" shell "/data/local/tmp/mgpu-probe" | tee "$BENCH_DIR/realme8i_silicon_report.txt"
