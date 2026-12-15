#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NDK_DIR="$PROJECT_DIR/tools/android-ndk-r27c"
ADB="$PROJECT_DIR/tools/platform-tools/adb"
BUILD_DIR="$PROJECT_DIR/build"
BENCH_DIR="$PROJECT_DIR/bench"

CLANG="$NDK_DIR/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android29-clang"
STRIP="$NDK_DIR/toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-strip"
GLSLC="$NDK_DIR/shader-tools/darwin-x86_64/glslc"

mkdir -p "$BUILD_DIR" "$BENCH_DIR"

echo "=== [1/4] Compiling Vulkan 1.1 SPIR-V baseline shaders ==="
"$GLSLC" --target-env=vulkan1.1 -O "$PROJECT_DIR/kernels/vk_fadd.comp" -o "$BUILD_DIR/vk_fadd.spv"
"$GLSLC" --target-env=vulkan1.1 -O "$PROJECT_DIR/kernels/vk_q8_gemv.comp" -o "$BUILD_DIR/vk_q8_gemv.spv"

echo "=== [2/4] Cross-compiling mali-bench (aarch64-linux-android29, -O3 -flto) ==="
"$CLANG" \
    -std=c11 -O3 -flto -Wall -Wextra \
    -mcpu=cortex-a76 \
    -I"$PROJECT_DIR/include" \
    "$PROJECT_DIR/bench/mali_bench.c" \
    -ldl -lm -pthread \
    -o "$BUILD_DIR/mali-bench"

"$STRIP" "$BUILD_DIR/mali-bench"
ls -lh "$BUILD_DIR/mali-bench"

echo "=== [3/4] Deploying to Realme 8i (/data/local/tmp/mali-bench) ==="
"$ADB" push "$BUILD_DIR/mali-bench" /data/local/tmp/mali-bench
"$ADB" shell "chmod 755 /data/local/tmp/mali-bench"

echo "=== [4/4] Running 4-Way Benchmark Suite on Realme 8i ==="
"$ADB" shell "/data/local/tmp/mali-bench" | tee "$BENCH_DIR/realme8i_4way_benchmark.txt"
