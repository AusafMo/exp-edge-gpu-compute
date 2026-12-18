/*
 * q8_gemm_bench.c — Matched CPU-vs-Mali Q8_0 GEMM benchmark (1536 x 256 x 896).
 *
 * Reproduces the shape measured by the original scratch Mali 4x16 GEMM test and
 * adds a pinned 1x Cortex-A76 NEON SDOT 4x4-tiled Q8_0 GEMM baseline on the same
 * data and shape, so the GPU-vs-CPU GEMM throughput comparison is like-for-like.
 *
 * Build (Android ARM64 NDK): make gemm-bench-android
 * Run on device: adb push build/q8-gemm-bench /data/local/tmp/ && adb shell /data/local/tmp/q8-gemm-bench
 */

#define _GNU_SOURCE
#include <arm_neon.h>
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "mali_raw.h"
#include "../kernels/valhall_kernels.h"

typedef struct {
    __fp16 d;
    int8_t qs[32];
} __attribute__((packed)) q8_block_t;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void pack_A_for_mali(const q8_block_t* A, int M, int K, int8_t* dst_qs, float* dst_d) {
    int tiles4 = M / 4;
    for (int tm = 0; tm < tiles4; ++tm) {
        int ii = tm * 4;
        for (int l = 0; l < K; ++l) {
            const q8_block_t* b0 = &A[(ii + 0) * K + l];
            const q8_block_t* b1 = &A[(ii + 1) * K + l];
            const q8_block_t* b2 = &A[(ii + 2) * K + l];
            const q8_block_t* b3 = &A[(ii + 3) * K + l];
            int8_t* q = dst_qs + (size_t)(tm * K + l) * 128U;
            memcpy(q +   0, b0->qs,      16);
            memcpy(q +  16, b1->qs,      16);
            memcpy(q +  32, b2->qs,      16);
            memcpy(q +  48, b3->qs,      16);
            memcpy(q +  64, b0->qs + 16, 16);
            memcpy(q +  80, b1->qs + 16, 16);
            memcpy(q +  96, b2->qs + 16, 16);
            memcpy(q + 112, b3->qs + 16, 16);
            float* d = dst_d + (size_t)(tm * K + l) * 4U;
            d[0] = (float)b0->d;
            d[1] = (float)b1->d;
            d[2] = (float)b2->d;
            d[3] = (float)b3->d;
        }
    }
}

static void pack_B_for_mali(const q8_block_t* B, int N, int K, int8_t* dst_qs, float* dst_d) {
    int n_groups16 = (N + 15) / 16;
    for (int cg = 0; cg < n_groups16; ++cg) {
        for (int l = 0; l < K; ++l) {
            int8_t* q_lo = dst_qs + (size_t)(cg * K + l) * 512U;
            int8_t* q_hi = q_lo + 256U;
            float*  d    = dst_d  + (size_t)(cg * K + l) * 16U;
            for (int lane = 0; lane < 16; ++lane) {
                int jj = cg * 16 + lane;
                if (jj < N) {
                    const q8_block_t* blk = &B[jj * K + l];
                    memcpy(q_lo + lane * 16, blk->qs,      16);
                    memcpy(q_hi + lane * 16, blk->qs + 16, 16);
                    d[lane] = (float)blk->d;
                } else {
                    memset(q_lo + lane * 16, 0, 16);
                    memset(q_hi + lane * 16, 0, 16);
                    d[lane] = 0.0f;
                }
            }
        }
    }
}

/* 1x Cortex-A76 NEON SDOT 4x4-tiled Q8_0 GEMM, same shape/layout as the Mali kernel:
 * C[j * M + i] = sum_l dot32(A[i, l].qs, B[j, l].qs) * A[i, l].d * B[j, l].d. */
static void cpu_q8_gemm_4x4(const q8_block_t* A, const q8_block_t* B, int M, int N, int K, float* C) {
    memset(C, 0, (size_t)N * (size_t)M * sizeof(float));
    const int32x4_t z = vdupq_n_s32(0);
    for (int i0 = 0; i0 < M; i0 += 4) {
        int i_end = (i0 + 4 <= M) ? i0 + 4 : M;
        for (int j0 = 0; j0 < N; j0 += 4) {
            int j_end = (j0 + 4 <= N) ? j0 + 4 : N;
            float acc[4][4] = {{0}};
            for (int l = 0; l < K; ++l) {
                const q8_block_t* a[4];
                const q8_block_t* b[4];
                for (int ii = 0; ii < 4; ++ii) a[ii] = &A[(i0 + (ii < i_end - i0 ? ii : 0)) * K + l];
                for (int jj = 0; jj < 4; ++jj) b[jj] = &B[(j0 + (jj < j_end - j0 ? jj : 0)) * K + l];
                for (int ii = 0; ii < 4; ++ii) {
                    int8x16_t alo = vld1q_s8(a[ii]->qs);
                    int8x16_t ahi = vld1q_s8(a[ii]->qs + 16);
                    float da = (float)a[ii]->d;
                    for (int jj = 0; jj < 4; ++jj) {
                        int8x16_t blo = vld1q_s8(b[jj]->qs);
                        int8x16_t bhi = vld1q_s8(b[jj]->qs + 16);
                        int32x4_t d = vdotq_s32(vdotq_s32(z, alo, blo), ahi, bhi);
                        int32_t isum = vaddvq_s32(d);
                        acc[ii][jj] += (float)isum * da * (float)b[jj]->d;
                    }
                }
            }
            for (int jj = 0; jj < j_end - j0; ++jj)
                for (int ii = 0; ii < i_end - i0; ++ii)
                    C[(j0 + jj) * M + (i0 + ii)] = acc[ii][jj];
        }
    }
}

int main(void) {
    const int M = 1536, N = 256, K = 28; /* 1536 x 256 x 896 (K blocks x 32) */
    const int n_groups16 = (N + 15) / 16;
    const int n_pad16 = n_groups16 * 16;

    q8_block_t* A = (q8_block_t*)malloc((size_t)M * K * sizeof(q8_block_t));
    q8_block_t* B = (q8_block_t*)malloc((size_t)N * K * sizeof(q8_block_t));
    float* C_cpu = (float*)calloc((size_t)N * M, sizeof(float));
    if (!A || !B || !C_cpu) {
        printf("alloc failed\n");
        return 1;
    }

    srand(42);
    for (int i = 0; i < M * K; ++i) {
        A[i].d = (__fp16)(((rand() % 200) - 100) * 0.005f);
        for (int q = 0; q < 32; ++q) A[i].qs[q] = (int8_t)((rand() % 255) - 127);
    }
    for (int i = 0; i < N * K; ++i) {
        B[i].d = (__fp16)(((rand() % 200) - 100) * 0.005f);
        for (int q = 0; q < 32; ++q) B[i].qs[q] = (int8_t)((rand() % 255) - 127);
    }

    /* Pin to big Cortex-A76 core #7. */
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(7, &cs);
    sched_setaffinity(0, sizeof(cs), &cs);

    for (int w = 0; w < 3; ++w) cpu_q8_gemm_4x4(A, B, M, N, K, C_cpu);
    const int CPU_ITERS = 10;
    double t0 = now_ms();
    for (int it = 0; it < CPU_ITERS; ++it) cpu_q8_gemm_4x4(A, B, M, N, K, C_cpu);
    double cpu_ms = (now_ms() - t0) / CPU_ITERS;

    /* Verify sampled CPU outputs against the exact block_q8_0 reference. */
    double max_abs_err_cpu = 0.0;
    for (int jj = 0; jj < N; jj = (jj < 3 ? jj + 1 : jj + 37)) {
        for (int ii = 0; ii < M; ii = (ii < 8 ? ii + 1 : ii + 97)) {
            float ref = 0.0f;
            for (int l = 0; l < K; ++l) {
                int32_t isum = 0;
                for (int q = 0; q < 32; ++q)
                    isum += (int32_t)A[ii * K + l].qs[q] * (int32_t)B[jj * K + l].qs[q];
                ref += (float)isum * ((float)A[ii * K + l].d * (float)B[jj * K + l].d);
            }
            double err = fabs((double)ref - (double)C_cpu[jj * M + ii]);
            if (err > max_abs_err_cpu) max_abs_err_cpu = err;
        }
    }

    double ops = 2.0 * (double)M * (double)N * (double)(K * 32);
    double cpu_gops = (ops / (cpu_ms * 1e-3)) / 1e9;
    printf("[CPU 1x Cortex-A76 NEON SDOT 4x4 Q8_0 GEMM] %dx%dx%d\n", M, N, K * 32);
    printf("  CPU kernel time = %.3f ms | Throughput = %.2f GOPS | max_abs_err = %.3e\n",
           cpu_ms, cpu_gops, max_abs_err_cpu);

    /* ---- Mali bare-metal /dev/mali0 4x16 Q8_0 GEMM on the same data/shape ---- */
    mali_raw_ctx_t ctx;
    if (mali_raw_init(&ctx) < 0) {
        printf("[GPU /dev/mali0] unavailable (mali_raw_init failed); CPU result above is still valid.\n");
        free(A); free(B); free(C_cpu);
        return 0;
    }
    mali_raw_kernel_t krn;
    if (mali_raw_load_kernel(&ctx, VALHALL_Q8_0_GEMM_4X16_ISA,
                             sizeof(VALHALL_Q8_0_GEMM_4X16_ISA) / sizeof(uint64_t),
                             VALHALL_Q8_0_GEMM_PRELOAD, &krn) < 0) {
        printf("[GPU /dev/mali0] kernel load failed\n");
        mali_raw_destroy(&ctx);
        free(A); free(B); free(C_cpu);
        return 1;
    }
    mali_raw_graph_t g;
    mali_raw_graph_init(&ctx, 8, &g);

    mali_raw_buf_t b_aqs, b_ad, b_bqs, b_bd, b_c;
    uint32_t coh = BASE_MEM_PROT_GPU_WR | BASE_MEM_COHERENT_LOCAL;
    if (mali_raw_alloc_ex(&ctx, (size_t)M * K * 32U, coh, &b_aqs) < 0 ||
        mali_raw_alloc_ex(&ctx, (size_t)M * K * sizeof(float), coh, &b_ad) < 0 ||
        mali_raw_alloc_ex(&ctx, (size_t)n_pad16 * K * 32U, coh, &b_bqs) < 0 ||
        mali_raw_alloc_ex(&ctx, (size_t)n_pad16 * K * sizeof(float), coh, &b_bd) < 0 ||
        mali_raw_alloc_ex(&ctx, (size_t)n_pad16 * M * sizeof(float), coh, &b_c) < 0) {
        printf("[GPU /dev/mali0] alloc failed\n");
        mali_raw_destroy(&ctx);
        free(A); free(B); free(C_cpu);
        return 1;
    }
    pack_A_for_mali(A, M, K, (int8_t*)b_aqs.cpu, (float*)b_ad.cpu);
    double t_pack0 = now_ms();
    pack_B_for_mali(B, N, K, (int8_t*)b_bqs.cpu, (float*)b_bd.cpu);
    double pack_b_ms = now_ms() - t_pack0;

    uint64_t fau[9] = {
        0ULL, 0ULL, b_c.gva, b_bd.gva, b_bqs.gva, b_ad.gva, b_aqs.gva,
        (uint64_t)(uint32_t)(M / 4) | ((uint64_t)(uint32_t)K << 32),
        0x000002000000000FULL
    };
    mali_raw_graph_reset(&g);
    mali_raw_graph_push_2d(&g, &krn, 64, (uint32_t)(M / 16), (uint32_t)n_groups16,
                           fau, VALHALL_Q8_0_GEMM_FAU_COUNT);
    if (mali_raw_graph_submit_sync(&g) != 0) {
        printf("[GPU /dev/mali0] submit failed\n");
        mali_raw_destroy(&ctx);
        free(A); free(B); free(C_cpu);
        return 1;
    }

    const float* C_gpu = (const float*)b_c.cpu;
    double max_abs_err_gpu = 0.0, max_rel_err_gpu = 0.0;
    for (int jj = 0; jj < N; jj = (jj < 3 ? jj + 1 : jj + 37)) {
        for (int ii = 0; ii < M; ii = (ii < 8 ? ii + 1 : ii + 97)) {
            float ref = 0.0f;
            for (int l = 0; l < K; ++l) {
                int32_t isum = 0;
                for (int q = 0; q < 32; ++q)
                    isum += (int32_t)A[ii * K + l].qs[q] * (int32_t)B[jj * K + l].qs[q];
                ref += (float)isum * ((float)A[ii * K + l].d * (float)B[jj * K + l].d);
            }
            double aerr = fabs((double)ref - (double)C_gpu[jj * M + ii]);
            double rerr = aerr / (fabs((double)ref) + 1e-5);
            if (aerr > max_abs_err_gpu) max_abs_err_gpu = aerr;
            if (rerr > max_rel_err_gpu) max_rel_err_gpu = rerr;
        }
    }

    for (int w = 0; w < 5; ++w) {
        mali_raw_graph_rearm(&g);
        mali_raw_graph_submit_sync(&g);
    }
    const int GPU_ITERS = 30;
    double g0 = now_ms();
    for (int it = 0; it < GPU_ITERS; ++it) {
        mali_raw_graph_rearm(&g);
        mali_raw_graph_submit_sync(&g);
    }
    double gpu_ms = (now_ms() - g0) / GPU_ITERS;
    double gpu_gops = (ops / (gpu_ms * 1e-3)) / 1e9;
    printf("[Mali-G57 /dev/mali0 4x16 Q8_0 GEMM] %dx%dx%d\n", M, N, K * 32);
    printf("  pack_B = %.3f ms | GPU kernel time = %.3f ms | Throughput = %.2f GOPS | max_abs_err = %.3e max_rel_err = %.3e\n",
           pack_b_ms, gpu_ms, gpu_gops, max_abs_err_gpu, max_rel_err_gpu);
    printf("[SUMMARY] CPU 1xA76 %.2f GOPS vs Mali-G57 %.2f GOPS (ratio CPU/GPU = %.2fx)\n",
           cpu_gops, gpu_gops, cpu_gops / gpu_gops);

    mali_raw_destroy(&ctx);
    free(A); free(B); free(C_cpu);
    return 0;
}
