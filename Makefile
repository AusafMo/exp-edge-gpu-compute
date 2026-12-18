# exp-edge-gpu-compute — host build + C unit tests
#
# Targets:
#   make bearssl         download (sha256-pinned) and build BearSSL 0.6 for the host
#   make daemon          build build/mgpu-daemon-mac (macOS) or build/mgpu-daemon-linux
#   make daemon-android  cross-compile build/mgpu-daemon (needs Android NDK r27c)
#   make test            run C unit tests (+ forge Python tests if forge/.venv exists)
#   make test-tls        live HTTPS certificate-verification test (needs network)
#   make clean           remove build artifacts

CC ?= cc
UNAME_S := $(shell uname -s)
JOBS := $(shell (command -v nproc >/dev/null 2>&1 && nproc) || sysctl -n hw.ncpu 2>/dev/null || echo 4)
SHA256 := $(shell (command -v shasum >/dev/null 2>&1 && echo "shasum -a 256") || echo "sha256sum")

BUILD_DIR := build
TP_DIR := third_party
BEARSSL_VER := 0.6
BEARSSL_TAR := $(TP_DIR)/bearssl-$(BEARSSL_VER).tar.gz
BEARSSL_DIR := $(TP_DIR)/bearssl-$(BEARSSL_VER)
BEARSSL_LIB := $(BEARSSL_DIR)/build/libbearssl.a
BEARSSL_STAMP := $(BEARSSL_DIR)/.extracted
BEARSSL_SHA256 := 6705bba1714961b41a728dfc5debbe348d2966c117649392f8c8139efc83ff14

ANDROID_NDK_HOME ?= tools/android-ndk-r27c
ANDROID_HOST_TAG ?= darwin-x86_64
ANDROID_CC := $(ANDROID_NDK_HOME)/toolchains/llvm/prebuilt/$(ANDROID_HOST_TAG)/bin/aarch64-linux-android29-clang
ANDROID_AR := $(ANDROID_NDK_HOME)/toolchains/llvm/prebuilt/$(ANDROID_HOST_TAG)/bin/llvm-ar
ANDROID_GLSLC := $(ANDROID_NDK_HOME)/shader-tools/$(ANDROID_HOST_TAG)/glslc
ANDROID_BEARSSL_LIB := $(BEARSSL_DIR)/build-android/libbearssl.a

ifeq ($(UNAME_S),Darwin)
HOST_DAEMON := $(BUILD_DIR)/mgpu-daemon-mac
else
HOST_DAEMON := $(BUILD_DIR)/mgpu-daemon-linux
endif

CFLAGS ?= -O3 -std=c11 -Wall -Wextra
CPPFLAGS += -Iinclude -I$(BEARSSL_DIR)/inc
DAEMON_LIBS := $(BEARSSL_LIB) -lpthread -lm

.PHONY: all bearssl daemon daemon-mac daemon-linux daemon-android bench-android gemm-bench-android test test-c test-tls clean

all: daemon

bearssl: $(BEARSSL_LIB)

$(BEARSSL_TAR):
	@mkdir -p $(TP_DIR)
	@echo "Downloading BearSSL $(BEARSSL_VER) (sha256-pinned)..."
	@curl -fsSL https://bearssl.org/bearssl-$(BEARSSL_VER).tar.gz -o $@.tmp
	@actual=$$($(SHA256) $@.tmp | awk '{print $$1}'); \
	  if [ "$$actual" != "$(BEARSSL_SHA256)" ]; then \
	    echo "ERROR: BearSSL tarball sha256 mismatch (got $$actual)" >&2; \
	    rm -f $@.tmp; exit 1; \
	  fi
	@mv $@.tmp $@

$(BEARSSL_STAMP): $(BEARSSL_TAR)
	@rm -rf $(BEARSSL_DIR)
	@tar -xzf $(BEARSSL_TAR) -C $(TP_DIR)
	@touch $(BEARSSL_STAMP)

$(BEARSSL_LIB): $(BEARSSL_STAMP)
	$(MAKE) -C $(BEARSSL_DIR) -j$(JOBS) lib

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/mgpu-daemon-mac: $(BEARSSL_LIB) src/mgpu_phone_daemon.c include/mgpu_raw_tools.h include/mgpu_rechen.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) src/mgpu_phone_daemon.c -o $@ $(DAEMON_LIBS)

$(BUILD_DIR)/mgpu-daemon-linux: $(BEARSSL_LIB) src/mgpu_phone_daemon.c include/mgpu_raw_tools.h include/mgpu_rechen.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) src/mgpu_phone_daemon.c -o $@ $(DAEMON_LIBS)

daemon-mac: $(BUILD_DIR)/mgpu-daemon-mac
daemon-linux: $(BUILD_DIR)/mgpu-daemon-linux
daemon: $(HOST_DAEMON)

$(ANDROID_BEARSSL_LIB): $(BEARSSL_STAMP)
	$(MAKE) -C $(BEARSSL_DIR) CONF=Unix CC="$(ANDROID_CC)" AR="$(ANDROID_AR)" BUILD=build-android -j$(JOBS) lib

daemon-android: $(BUILD_DIR)/mgpu-daemon

$(BUILD_DIR)/mgpu-daemon: $(ANDROID_BEARSSL_LIB) src/mgpu_phone_daemon.c include/mgpu_raw_tools.h include/mgpu_rechen.h | $(BUILD_DIR)
	$(ANDROID_CC) $(CPPFLAGS) $(CFLAGS) src/mgpu_phone_daemon.c -o $@ $(ANDROID_BEARSSL_LIB) -lm

bench-android: $(BUILD_DIR)/mali-bench $(BUILD_DIR)/q8-gemm-bench

$(BUILD_DIR)/mali-bench: bench/mali_bench.c include/mali_raw.h kernels/valhall_kernels.h kernels/vk_spv_kernels.h kernels/vk_fadd.comp kernels/vk_q8_gemv.comp | $(BUILD_DIR)
	$(ANDROID_GLSLC) --target-env=vulkan1.1 -O kernels/vk_fadd.comp -o $(BUILD_DIR)/vk_fadd.spv
	$(ANDROID_GLSLC) --target-env=vulkan1.1 -O kernels/vk_q8_gemv.comp -o $(BUILD_DIR)/vk_q8_gemv.spv
	$(ANDROID_CC) -O3 -std=c11 -Wall -Wextra -mcpu=cortex-a76 -Iinclude bench/mali_bench.c -ldl -lm -o $@

gemm-bench-android: $(BUILD_DIR)/q8-gemm-bench

$(BUILD_DIR)/q8-gemm-bench: bench/q8_gemm_bench.c include/mali_raw.h kernels/valhall_kernels.h | $(BUILD_DIR)
	$(ANDROID_CC) -O3 -std=c11 -Wall -Wextra -mcpu=cortex-a76 -Iinclude bench/q8_gemm_bench.c -ldl -lm -o $@

$(BUILD_DIR)/test_rechen: tests/c/test_rechen.c include/mgpu_rechen.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/c/test_rechen.c -o $@ -lpthread -lm

$(BUILD_DIR)/test_parsers: tests/c/test_parsers.c include/mgpu_raw_tools.h $(BEARSSL_LIB) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/c/test_parsers.c -o $@ $(BEARSSL_LIB) -lpthread -lm

$(BUILD_DIR)/test_tls_live: tests/c/test_tls_live.c include/mgpu_raw_tools.h $(BEARSSL_LIB) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/c/test_tls_live.c -o $@ $(BEARSSL_LIB) -lpthread -lm

test-c: $(BUILD_DIR)/test_rechen $(BUILD_DIR)/test_parsers
	$(BUILD_DIR)/test_rechen
	$(BUILD_DIR)/test_parsers

test: test-c
	@if [ -x forge/.venv/bin/python ]; then \
	  (cd forge && PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v); \
	else \
	  echo "forge/.venv not found; skipping Python tests (see README.md section 'Unit tests')"; \
	fi

test-tls: $(BUILD_DIR)/test_tls_live
	$(BUILD_DIR)/test_tls_live

clean:
	rm -rf $(BUILD_DIR)
