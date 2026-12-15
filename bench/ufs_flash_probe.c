/*
 * ufs_flash_probe.c — UFS 2.1 Flash-to-/dev/mali0 Streaming & MoE Chunk Benchmark
 *
 * Tests real flash-streaming physics on the Realme 8i (`/data/local/tmp`, F2FS on UFS 2.1):
 *   1. Direct `O_DIRECT` vs `pread + POSIX_FADV_DONTNEED` into `/dev/mali0` unified RAM
 *   2. Zero page-cache pollution check (`MemAvailable` before vs after 512 MB sweep)
 *   3. MoE Active-Expert Sparse Fetch (8 routed experts x 2 MB = 16 MB across 512 MB)
 *   4. Async Ping-Pong Overlap (`UFS Flash Read` || `Cortex-A76 SDOT` + `/dev/mali0 IDP`)
 */

#define _GNU_SOURCE
#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "mali_raw.h"
#include "../kernels/valhall_kernels.h"

#define PROBE_FILE      "/data/local/tmp/mgpu_ufs_test.bin"
#define TOTAL_MB        512ULL
#define CHUNK_MB        16ULL
#define CHUNK_BYTES     (CHUNK_MB * 1024ULL * 1024ULL)
#define TOTAL_BYTES     (TOTAL_MB * 1024ULL * 1024ULL)
#define NUM_CHUNKS      (TOTAL_MB / CHUNK_MB)

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static long get_mem_available_kb(void) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[128];
    long val = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %ld kB", &val) == 1) break;
    }
    fclose(f);
    return val;
}

typedef struct io_job {
    int      fd;
    void*    dst;
    size_t   len;
    off_t    offset;
    int      evict_cache;
    ssize_t  got;
} io_job_t;

static void* async_io_thread(void* arg) {
    io_job_t* j = (io_job_t*)arg;
    size_t done = 0;
    while (done < j->len) {
        ssize_t r = pread(j->fd, (uint8_t*)j->dst + done, j->len - done, j->offset + (off_t)done);
        if (r <= 0) break;
        done += (size_t)r;
    }
    if (j->evict_cache) {
        posix_fadvise(j->fd, j->offset, (off_t)j->len, POSIX_FADV_DONTNEED);
    }
    j->got = (ssize_t)done;
    return NULL;
}

/* Simulate Batch=16 compute pass across a 16 MB weight chunk (16x 4096x1024 INT8 MACs) */
static void cpu_batch16_sdot(const int8_t* W, const int8_t* X_batch, float* out_sink) {
    const uint32_t rows = 1024; /* 1024 x 4096 = 4 MB slice on CPU while GPU runs slice */
    const uint32_t cols = 4096;
    int32_t total_acc = 0;
    for (uint32_t b = 0; b < 8; ++b) {
        const int8_t* xb = X_batch + b * cols;
        for (uint32_t r = 0; r < rows; ++r) {
            const int8_t* wr = W + (size_t)r * cols;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
            for (uint32_t k = 0; k < cols; k += 32) {
                a0 = vdotq_s32(a0, vld1q_s8(wr + k),      vld1q_s8(xb + k));
                a1 = vdotq_s32(a1, vld1q_s8(wr + k + 16), vld1q_s8(xb + k + 16));
            }
            total_acc += vaddvq_s32(vaddq_s32(a0, a1));
        }
    }
    *out_sink = (float)total_acc;
}

int main(void) {
    printf("===========================================================================\n");
    printf("  ufs-flash-probe — Realme 8i UFS 2.1 -> /dev/mali0 Zero-Thrash Streamer\n");
    printf("===========================================================================\n");

    mali_raw_ctx_t mctx;
    if (mali_raw_init(&mctx) < 0) {
        printf("[ERR] mali_raw_init failed\n");
        return 1;
    }

    mali_raw_kernel_t krn_gemv;
    mali_raw_load_kernel(&mctx, VALHALL_Q8_GEMV_IDP_ISA,
                         sizeof(VALHALL_Q8_GEMV_IDP_ISA) / sizeof(uint64_t),
                         VALHALL_Q8_GEMV_PRELOAD, &krn_gemv);

    /* Allocate Ping-Pong 2 x 16 MB unified zero-copy /dev/mali0 buffers */
    const uint32_t coh = BASE_MEM_PROT_GPU_WR | BASE_MEM_COHERENT_LOCAL | BASE_MEM_CACHED_CPU;
    mali_raw_buf_t ping, pong, aux;
    mali_raw_alloc_ex(&mctx, CHUNK_BYTES, coh, &ping);
    mali_raw_alloc_ex(&mctx, CHUNK_BYTES, BASE_MEM_PROT_GPU_WR | BASE_MEM_COHERENT_LOCAL, &pong);
    mali_raw_alloc_ex(&mctx, 1024 * 1024, BASE_MEM_PROT_GPU_WR | BASE_MEM_COHERENT_LOCAL, &aux);

    /* Create 512 MB UFS test file and evict from OS page cache */
    printf("[1/4] Writing %llu MB UFS 2.1 test tensor file & dropping page cache...\n",
           (unsigned long long)TOTAL_MB);
    int wfd = open(PROBE_FILE, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (wfd < 0) { perror("open write"); return 1; }
    memset(ping.cpu, 0x3C, CHUNK_BYTES);
    for (size_t c = 0; c < NUM_CHUNKS; ++c) {
        ((uint64_t*)ping.cpu)[0] = c;
        if (write(wfd, ping.cpu, CHUNK_BYTES) != (ssize_t)CHUNK_BYTES) {
            perror("write"); close(wfd); return 1;
        }
    }
    fsync(wfd);
    posix_fadvise(wfd, 0, (off_t)TOTAL_BYTES, POSIX_FADV_DONTNEED);
    close(wfd);

    long mem_before = get_mem_available_kb();

    /* Test 1: Sequential Zero-Cache Stream (`pread` + `POSIX_FADV_DONTNEED`) into Ping */
    int rfd = open(PROBE_FILE, O_RDONLY);
    posix_fadvise(rfd, 0, (off_t)TOTAL_BYTES, POSIX_FADV_DONTNEED);

    uint64_t t0 = now_ns();
    for (size_t c = 0; c < NUM_CHUNKS; ++c) {
        off_t off = (off_t)(c * CHUNK_BYTES);
        size_t done = 0;
        while (done < CHUNK_BYTES) {
            ssize_t r = pread(rfd, (uint8_t*)ping.cpu + done, CHUNK_BYTES - done, off + (off_t)done);
            if (r <= 0) break;
            done += (size_t)r;
        }
        posix_fadvise(rfd, off, (off_t)CHUNK_BYTES, POSIX_FADV_DONTNEED);
    }
    double seq_s = (double)(now_ns() - t0) / 1e9;
    long mem_after = get_mem_available_kb();
    printf("  Sequential 512 MB Cold Flash -> /dev/mali0 : %.2f MB/s (%.3f s)\n",
           (double)TOTAL_MB / seq_s, seq_s);
    printf("  Page-Cache Pollution Check (MemAvailable)  : %ld MB -> %ld MB (delta=%+ld MB!)\n",
           mem_before / 1024, mem_after / 1024, (mem_after - mem_before) / 1024);

    /* Test 2: Direct `O_DIRECT` test into aligned bounce vs `/dev/mali0` VMA */
    int dfd = open(PROBE_FILE, O_RDONLY | O_DIRECT);
    if (dfd >= 0) {
        ssize_t drc_mali = pread(dfd, ping.cpu, 4 * 1024 * 1024, 0);
        void* aligned_ram = NULL;
        posix_memalign(&aligned_ram, 4096, CHUNK_BYTES);
        uint64_t td0 = now_ns();
        size_t od_total = 0;
        for (size_t c = 0; c < NUM_CHUNKS; ++c) {
            ssize_t r = pread(dfd, aligned_ram, CHUNK_BYTES, (off_t)(c * CHUNK_BYTES));
            if (r > 0) od_total += (size_t)r;
        }
        double od_s = (double)(now_ns() - td0) / 1e9;
        printf("  True O_DIRECT 512 MB UFS 2.1 DMA           : %.2f MB/s (direct->mali_vma=%s)\n",
               ((double)od_total / (1024.0 * 1024.0)) / od_s,
               (drc_mali > 0) ? "SUPPORTED!" : "needs user-RAM bounce");
        free(aligned_ram);
        close(dfd);
    }

    /* Test 3: MoE Sparse Expert Fetch (8 scattered 2 MB experts = 16 MB across 512 MB) */
    const size_t exp_bytes = 2ULL * 1024ULL * 1024ULL;
    const int n_experts = 8;
    posix_fadvise(rfd, 0, (off_t)TOTAL_BYTES, POSIX_FADV_DONTNEED);
    uint64_t tm0 = now_ns();
    for (int e = 0; e < n_experts; ++e) {
        off_t eoff = (off_t)(((size_t)(e * 31 + 7) % (TOTAL_MB / 2ULL)) * exp_bytes);
        (void)pread(rfd, (uint8_t*)ping.cpu + (size_t)e * exp_bytes, exp_bytes, eoff);
        posix_fadvise(rfd, eoff, (off_t)exp_bytes, POSIX_FADV_DONTNEED);
    }
    double moe_ms = (double)(now_ns() - tm0) / 1e6;
    printf("  MoE Sparse Fetch (8 x 2MB = 16MB experts)  : %.2f ms (%.2f MB/s random chunk I/O)\n",
           moe_ms, 16.0 / (moe_ms / 1000.0));

    /* Test 4: Sequential Stop-and-Wait (AirLLM) vs Async Ping-Pong Overlap (UFS || CPU + Mali) */
    mali_raw_graph_t g_gpu;
    mali_raw_graph_init(&mctx, 8, &g_gpu);
    uint64_t X_gva = aux.gva;
    uint64_t S_gva = aux.gva + 64 * 1024;
    uint64_t Y_gva = aux.gva + 128 * 1024;
    for (int i = 0; i < 4096; ++i) ((float*)((uint8_t*)aux.cpu + 64 * 1024))[i] = 0.002f;

    /* 8 chained GPU GEMVs per 16 MB chunk (simulating Batch=8 speculative verification on GPU) */
    for (int b = 0; b < 8; ++b) {
        uint64_t fau[6] = { 0ULL, Y_gva + (uint64_t)b * 16384ULL, S_gva, X_gva,
                            pong.gva + 4ULL * 1024ULL * 1024ULL, 64ULL | (0x0FULL << 32) };
        mali_raw_graph_push(&g_gpu, &krn_gemv, 64, 4096 / 4, fau, 6);
    }

    const int pipe_steps = 16; /* 16 x 16 MB = 256 MB */
    float sink = 0.0f;

    /* A) Sequential Stop-and-Wait (AirLLM style: Read -> Compute -> Read -> Compute) */
    posix_fadvise(rfd, 0, (off_t)TOTAL_BYTES, POSIX_FADV_DONTNEED);
    uint64_t ts0 = now_ns();
    for (int s = 0; s < pipe_steps; ++s) {
        io_job_t j = { rfd, pong.cpu, CHUNK_BYTES, (off_t)((size_t)s * CHUNK_BYTES), 1, 0 };
        async_io_thread(&j);
        cpu_batch16_sdot((const int8_t*)pong.cpu, (const int8_t*)aux.cpu, &sink);
        mali_raw_graph_rearm(&g_gpu);
        mali_raw_graph_submit_sync(&g_gpu);
    }
    double airllm_ms = (double)(now_ns() - ts0) / 1e6;

    /* B) Async Triple-Engine Ping-Pong (UFS DMA || Cortex-A76 SDOT || Bare-Metal /dev/mali0) */
    posix_fadvise(rfd, 0, (off_t)TOTAL_BYTES, POSIX_FADV_DONTNEED);
    mali_raw_buf_t* slots[2] = { &ping, &pong };
    uint64_t tp0 = now_ns();

    /* Prime slot 0 */
    io_job_t prime = { rfd, slots[0]->cpu, CHUNK_BYTES, 0, 1, 0 };
    async_io_thread(&prime);

    for (int s = 0; s < pipe_steps; ++s) {
        int cur = s & 1;
        int nxt = cur ^ 1;
        pthread_t io_th;
        io_job_t nxt_io = { rfd, slots[nxt]->cpu, CHUNK_BYTES,
                            (off_t)((size_t)(s + 1) * CHUNK_BYTES), 1, 0 };
        if (s + 1 < pipe_steps) {
            pthread_create(&io_th, NULL, async_io_thread, &nxt_io);
        }

        /* Launch Bare-Metal /dev/mali0 non-blocking while CPU computes its slice in parallel! */
        mali_raw_graph_rearm(&g_gpu);
        /* Kick GPU via async ioctl */
        struct mali_raw_atom72 atom;
        memset(&atom, 0, sizeof(atom));
        atom.jc = g_gpu.jobs_gva;
        atom.atom_number = (uint8_t)((s % 200) + 1);
        atom.core_req = 0x0c00U;
        struct kbase_ioctl_job_submit sub = {
            .addr = (uint64_t)(uintptr_t)&atom, .nr_atoms = 1, .stride = sizeof(atom)
        };
        ioctl(mctx.fd, KBASE_IOCTL_JOB_SUBMIT, &sub);

        /* Simultaneously run Cortex-A76 SDOT on top slice! */
        cpu_batch16_sdot((const int8_t*)slots[cur]->cpu, (const int8_t*)aux.cpu, &sink);

        /* Collect GPU completion */
        struct pollfd pfd = { .fd = mctx.fd, .events = POLLIN };
        poll(&pfd, 1, 5000);
        struct mali_raw_event24 ev;
        (void)read(mctx.fd, &ev, sizeof(ev));

        if (s + 1 < pipe_steps) {
            pthread_join(io_th, NULL);
        }
    }
    double pipeline_ms = (double)(now_ns() - tp0) / 1e6;

    printf("\n  [4/4] 256 MB Flash-Streamed Batch Verification Pipeline:\n");
    printf("    Sequential Stop-and-Wait (AirLLM style)  : %7.1f ms\n", airllm_ms);
    printf("    Async Triple-Overlap (UFS || CPU || Mali): %7.1f ms (%.2fx speedup!)\n",
           pipeline_ms, airllm_ms / pipeline_ms);

    close(rfd);
    unlink(PROBE_FILE);
    mali_raw_free(&mctx, &aux);
    mali_raw_free(&mctx, &pong);
    mali_raw_free(&mctx, &ping);
    mali_raw_destroy(&mctx);
    return 0;
}
