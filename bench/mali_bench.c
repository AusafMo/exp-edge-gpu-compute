/*
 * mali_bench.c — 4-Way Head-to-Head Mobile Compute & AI Kernel Benchmark
 *
 * Compares 4 execution paths on the exact same retail unrooted Realme 8i
 * (MediaTek Helio G96 MT6781 + ARM Mali-G57 MC2 Valhall v9):
 *   1. ARM Cortex-A76 CPU (ARMv8.2-A NEON `SDOT` vectorized intrinsics)
 *   2. Stock OEM Vulkan 1.1 Compute (`libvulkan.so` + SPIR-V)
 *   3. Stock ARM OpenCL 3.0 (`libOpenCL.so` + `cl_arm_integer_dot_product_int8`)
 *   4. Bare-Metal `/dev/mali0` (`mali_raw.h` — 0 userspace drivers, raw Valhall ISA
 *      + Hardware Job-Chain "CUDA Graphs")
 */

#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#include <arm_neon.h>
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "mali_raw.h"
#include "../kernels/valhall_kernels.h"
#include "../kernels/vk_spv_kernels.h"

#define GEMV_M     4096U
#define GEMV_K     1024U
#define GEMV_K16   (GEMV_K / 16U)
#define CHAIN_N    100U
#define CHAIN_LEN  1024U
#define GEMV_ITERS 100

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct bench_metrics {
    const char* name;
    int         ok;
    double      cold_init_ms;
    double      chain100_unbatched_ms;
    double      chain100_graph_ms;
    double      gemv_ms;
    double      gemv_gbs;
    double      gemv_gops;
    float       max_err;
} bench_metrics_t;

static float check_accuracy(const float* ref, const float* got, uint32_t n) {
    float max_e = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        float e = fabsf(ref[i] - got[i]);
        if (isnan(got[i]) || e > max_e) max_e = isnan(got[i]) ? 9999.0f : e;
    }
    return max_e;
}

/* ==========================================================================
 * [0] Golden FP64 Reference + 1-Core & 2-Big-Core Cortex-A76 NEON SDOT
 * ========================================================================== */
static void compute_golden_ref(const int8_t* W, const int8_t* X,
                               const float* scales, float* Y_ref) {
    for (uint32_t r = 0; r < GEMV_M; ++r) {
        const int8_t* wr = W + (size_t)r * GEMV_K;
        int32_t acc = 0;
        for (uint32_t k = 0; k < GEMV_K; ++k) {
            acc += (int32_t)wr[k] * (int32_t)X[k];
        }
        Y_ref[r] = (float)acc * scales[r];
    }
}

static void cpu_sdot_range(const int8_t* W, const int8_t* X,
                           const float* scales, float* Y,
                           uint32_t r_begin, uint32_t r_end) {
    for (uint32_t r = r_begin; r < r_end; ++r) {
        const int8_t* wr = W + (size_t)r * GEMV_K;
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        int32x4_t acc2 = vdupq_n_s32(0);
        int32x4_t acc3 = vdupq_n_s32(0);
        for (uint32_t k = 0; k < GEMV_K; k += 64U) {
            acc0 = vdotq_s32(acc0, vld1q_s8(wr + k +  0), vld1q_s8(X + k +  0));
            acc1 = vdotq_s32(acc1, vld1q_s8(wr + k + 16), vld1q_s8(X + k + 16));
            acc2 = vdotq_s32(acc2, vld1q_s8(wr + k + 32), vld1q_s8(X + k + 32));
            acc3 = vdotq_s32(acc3, vld1q_s8(wr + k + 48), vld1q_s8(X + k + 48));
        }
        int32x4_t sum4 = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
        int32_t total = vaddvq_s32(sum4);
        Y[r] = (float)total * scales[r];
    }
}

typedef struct cpu_worker_arg {
    int cpu_id;
    const int8_t* W;
    const int8_t* X;
    const float* scales;
    float* Y;
    uint32_t r0, r1;
} cpu_worker_arg_t;

static void* cpu_worker_fn(void* p) {
    cpu_worker_arg_t* a = (cpu_worker_arg_t*)p;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(a->cpu_id, &cs);
    sched_setaffinity(0, sizeof(cs), &cs);
    cpu_sdot_range(a->W, a->X, a->scales, a->Y, a->r0, a->r1);
    return NULL;
}

static void bench_cpu_sdot(const int8_t* W, const int8_t* X, const float* scales,
                           const float* Y_ref, bench_metrics_t* m1, bench_metrics_t* m2) {
    float* Y = (float*)calloc(GEMV_M, sizeof(float));
    const double bytes_moved = (double)(GEMV_M * GEMV_K + GEMV_K + GEMV_M * 8U);
    const double ops_per_call = 2.0 * (double)GEMV_M * (double)GEMV_K;

    /* Pin to Big Cortex-A76 Core #7 */
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(7, &cs);
    sched_setaffinity(0, sizeof(cs), &cs);

    for (int w = 0; w < 10; ++w) cpu_sdot_range(W, X, scales, Y, 0, GEMV_M);
    uint64_t t0 = now_ns();
    for (int it = 0; it < GEMV_ITERS; ++it) cpu_sdot_range(W, X, scales, Y, 0, GEMV_M);
    double dt_ns = (double)(now_ns() - t0) / (double)GEMV_ITERS;

    memset(m1, 0, sizeof(*m1));
    m1->name      = "CPU 1x Cortex-A76 (NEON SDOT)";
    m1->ok        = 1;
    m1->gemv_ms   = dt_ns / 1e6;
    m1->gemv_gbs  = bytes_moved / dt_ns;
    m1->gemv_gops = ops_per_call / dt_ns;
    m1->max_err   = check_accuracy(Y_ref, Y, GEMV_M);

    /* 2x Big Cortex-A76 Cores (cpu6 + cpu7) */
    memset(Y, 0, GEMV_M * sizeof(float));
    for (int w = 0; w < 5; ++w) {
        pthread_t th;
        cpu_worker_arg_t a0 = { 6, W, X, scales, Y, 0, GEMV_M / 2 };
        pthread_create(&th, NULL, cpu_worker_fn, &a0);
        cpu_sdot_range(W, X, scales, Y, GEMV_M / 2, GEMV_M);
        pthread_join(th, NULL);
    }
    t0 = now_ns();
    for (int it = 0; it < GEMV_ITERS; ++it) {
        pthread_t th;
        cpu_worker_arg_t a0 = { 6, W, X, scales, Y, 0, GEMV_M / 2 };
        pthread_create(&th, NULL, cpu_worker_fn, &a0);
        cpu_sdot_range(W, X, scales, Y, GEMV_M / 2, GEMV_M);
        pthread_join(th, NULL);
    }
    dt_ns = (double)(now_ns() - t0) / (double)GEMV_ITERS;

    memset(m2, 0, sizeof(*m2));
    m2->name      = "CPU 2x Cortex-A76 (NEON SDOT)";
    m2->ok        = 1;
    m2->gemv_ms   = dt_ns / 1e6;
    m2->gemv_gbs  = bytes_moved / dt_ns;
    m2->gemv_gops = ops_per_call / dt_ns;
    m2->max_err   = check_accuracy(Y_ref, Y, GEMV_M);

    free(Y);
}

/* ==========================================================================
 * [1] Bare-Metal /dev/mali0 (`mali_raw.h` — Raw Valhall ISA + HW Job Chains)
 * ========================================================================== */
static void bench_mali_raw(const int8_t* W, const int8_t* X, const float* scales,
                           const float* Y_ref, bench_metrics_t* m) {
    memset(m, 0, sizeof(*m));
    m->name = "Bare-Metal /dev/mali0 (mali_raw)";

    uint64_t t_init0 = now_ns();
    mali_raw_ctx_t ctx;
    if (mali_raw_init(&ctx) < 0) {
        printf("  [mali_raw] init failed\n");
        return;
    }

    mali_raw_kernel_t krn_fadd, krn_gemv;
    if (mali_raw_load_kernel(&ctx, VALHALL_FADD_F32_ISA,
                             sizeof(VALHALL_FADD_F32_ISA) / sizeof(uint64_t),
                             VALHALL_FADD_PRELOAD, &krn_fadd) < 0 ||
        mali_raw_load_kernel(&ctx, VALHALL_Q8_GEMV_IDP_ISA,
                             sizeof(VALHALL_Q8_GEMV_IDP_ISA) / sizeof(uint64_t),
                             VALHALL_Q8_GEMV_PRELOAD, &krn_gemv) < 0) {
        printf("  [mali_raw] load_kernel failed\n");
        mali_raw_destroy(&ctx);
        return;
    }
    m->cold_init_ms = (double)(now_ns() - t_init0) / 1e6;

    /* Allocate coherent zero-copy buffers */
    mali_raw_buf_t bA, bB, bW, bX, bS, bY;
    const uint32_t coh = BASE_MEM_PROT_GPU_WR | BASE_MEM_COHERENT_LOCAL;
    mali_raw_alloc_ex(&ctx, CHAIN_LEN * sizeof(float), coh, &bA);
    mali_raw_alloc_ex(&ctx, CHAIN_LEN * sizeof(float), coh, &bB);
    mali_raw_alloc_ex(&ctx, (size_t)GEMV_M * GEMV_K,   coh, &bW);
    mali_raw_alloc_ex(&ctx, GEMV_K,                    coh, &bX);
    mali_raw_alloc_ex(&ctx, GEMV_M * sizeof(float),    coh, &bS);
    mali_raw_alloc_ex(&ctx, GEMV_M * sizeof(float),    coh, &bY);

    float* fA = (float*)bA.cpu;
    float* fB = (float*)bB.cpu;
    for (uint32_t i = 0; i < CHAIN_LEN; ++i) { fA[i] = 1.0f; fB[i] = 2.0f; }

    memcpy(bW.cpu, W, (size_t)GEMV_M * GEMV_K);
    memcpy(bX.cpu, X, GEMV_K);
    memcpy(bS.cpu, scales, GEMV_M * sizeof(float));
    memset(bY.cpu, 0, GEMV_M * sizeof(float));

    /* Test A1: 100 individual 1-kernel submissions over /dev/mali0 */
    mali_raw_graph_t g1, g100, g_gemv;
    mali_raw_graph_init(&ctx, 1, &g1);
    uint64_t fau_fadd[3] = { bA.gva, bA.gva, bB.gva }; /* A[i] = A[i] + B[i] */
    mali_raw_graph_push(&g1, &krn_fadd, 64, CHAIN_LEN / 64U, fau_fadd, 3);
    mali_raw_graph_submit_sync(&g1); /* warmup */

    uint64_t t0 = now_ns();
    for (uint32_t i = 0; i < CHAIN_N; ++i) {
        mali_raw_graph_rearm(&g1);
        mali_raw_graph_submit_sync(&g1);
    }
    m->chain100_unbatched_ms = (double)(now_ns() - t0) / 1e6;

    /* Test A2: 100-Kernel Hardware Job-Chain Graph in ONE single ioctl! */
    mali_raw_graph_init(&ctx, CHAIN_N, &g100);
    for (uint32_t i = 0; i < CHAIN_N; ++i) {
        mali_raw_graph_push(&g100, &krn_fadd, 64, CHAIN_LEN / 64U, fau_fadd, 3);
    }
    fA[0] = 0.0f;
    mali_raw_graph_submit_sync(&g100); /* warmup + verify 100x accumulation: 0 + 100*2 = 200 */
    if (fabsf(fA[0] - 200.0f) > 0.01f) {
        printf("  [mali_raw] WARN: 100-chain verify expected 200.0, got %.1f\n", fA[0]);
    }

    const int graph_iters = 50;
    t0 = now_ns();
    for (int it = 0; it < graph_iters; ++it) {
        mali_raw_graph_rearm(&g100);
        mali_raw_graph_submit_sync(&g100);
    }
    m->chain100_graph_ms = ((double)(now_ns() - t0) / (double)graph_iters) / 1e6;

    /* Test B: Quantized Q8_0 INT8 GEMV (4096 x 1024) using raw Valhall IDP.v4s8 */
    mali_raw_graph_init(&ctx, 1, &g_gemv);
    uint64_t fau_gemv[6] = {
        0ULL,
        bY.gva,
        bS.gva,
        bX.gva,
        bW.gva,
        (uint64_t)GEMV_K16 | (0x0FULL << 32)
    };
    mali_raw_graph_push(&g_gemv, &krn_gemv, 64, GEMV_M / 4U, fau_gemv, 6);

    for (int w = 0; w < 40; ++w) {
        mali_raw_graph_rearm(&g_gemv);
        if (mali_raw_graph_submit_sync(&g_gemv) != 0) {
            printf("  [mali_raw] GEMV submit error!\n");
            break;
        }
    }
    m->max_err = check_accuracy(Y_ref, (const float*)bY.cpu, GEMV_M);

    t0 = now_ns();
    for (int it = 0; it < GEMV_ITERS; ++it) {
        mali_raw_graph_rearm(&g_gemv);
        mali_raw_graph_submit_sync(&g_gemv);
    }
    double dt_ns = (double)(now_ns() - t0) / (double)GEMV_ITERS;
    const double bytes_moved  = (double)(GEMV_M * GEMV_K + GEMV_K + GEMV_M * 8U);
    const double ops_per_call = 2.0 * (double)GEMV_M * (double)GEMV_K;

    m->gemv_ms   = dt_ns / 1e6;
    m->gemv_gbs  = bytes_moved / dt_ns;
    m->gemv_gops = ops_per_call / dt_ns;
    m->ok        = 1;

    mali_raw_free(&ctx, &bY);
    mali_raw_free(&ctx, &bS);
    mali_raw_free(&ctx, &bX);
    mali_raw_free(&ctx, &bW);
    mali_raw_free(&ctx, &bB);
    mali_raw_free(&ctx, &bA);
    mali_raw_destroy(&ctx);
}

/* ==========================================================================
 * [2] Stock ARM OpenCL 3.0 (`libOpenCL.so` + `cl_arm_integer_dot_product_int8`)
 * ========================================================================== */
static void bench_opencl(const int8_t* W, const int8_t* X, const float* scales,
                         const float* Y_ref, bench_metrics_t* m) {
    memset(m, 0, sizeof(*m));
    m->name = "Stock OpenCL 3.0 (ARM IDP)";

    uint64_t t_init0 = now_ns();
    void* h = dlopen("libOpenCL.so", RTLD_NOW);
    if (!h) return;

    int32_t (*clGetPlatformIDs)(uint32_t, void**, uint32_t*) = dlsym(h, "clGetPlatformIDs");
    int32_t (*clGetDeviceIDs)(void*, uint64_t, uint32_t, void**, uint32_t*) = dlsym(h, "clGetDeviceIDs");
    void* (*clCreateContext)(void*, uint32_t, void**, void*, void*, int32_t*) = dlsym(h, "clCreateContext");
    void* (*clCreateCommandQueue)(void*, void*, uint64_t, int32_t*) = dlsym(h, "clCreateCommandQueue");
    void* (*clCreateBuffer)(void*, uint64_t, size_t, void*, int32_t*) = dlsym(h, "clCreateBuffer");
    void* (*clCreateProgramWithSource)(void*, uint32_t, const char**, const size_t*, int32_t*) = dlsym(h, "clCreateProgramWithSource");
    int32_t (*clBuildProgram)(void*, uint32_t, void**, const char*, void*, void*) = dlsym(h, "clBuildProgram");
    void* (*clCreateKernel)(void*, const char*, int32_t*) = dlsym(h, "clCreateKernel");
    int32_t (*clSetKernelArg)(void*, uint32_t, size_t, const void*) = dlsym(h, "clSetKernelArg");
    int32_t (*clEnqueueNDRangeKernel)(void*, void*, uint32_t, const size_t*, const size_t*, const size_t*, uint32_t, void*, void*) = dlsym(h, "clEnqueueNDRangeKernel");
    int32_t (*clEnqueueReadBuffer)(void*, void*, uint32_t, size_t, size_t, void*, uint32_t, void*, void*) = dlsym(h, "clEnqueueReadBuffer");
    int32_t (*clFinish)(void*) = dlsym(h, "clFinish");

    void* plat = NULL; uint32_t np = 0; clGetPlatformIDs(1, &plat, &np);
    void* dev  = NULL; uint32_t nd = 0; clGetDeviceIDs(plat, ~0ULL, 1, &dev, &nd);
    int32_t err = 0;
    void* ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    void* q   = clCreateCommandQueue(ctx, dev, 0, &err);

    const char* src =
        "#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable\n"
        "#pragma OPENCL EXTENSION cl_arm_integer_dot_product_accumulate_int8 : enable\n"
        "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
        "__kernel void vadd(__global float* a, __global const float* b) {\n"
        "    uint i = get_global_id(0);\n"
        "    a[i] += b[i];\n"
        "}\n"
        "__kernel void q8_gemv(__global const char16* W,\n"
        "                      __global const char16* X,\n"
        "                      __global const float* scales,\n"
        "                      __global float* Y,\n"
        "                      uint K16) {\n"
        "    uint lid  = get_local_id(0);\n"
        "    uint warp = lid >> 4;\n"
        "    uint lane = lid & 15u;\n"
        "    uint row  = (get_group_id(0) << 2) + warp;\n"
        "    __global const char16* w_row = W + row * K16;\n"
        "    int acc = 0;\n"
        "    for (uint k = lane; k < K16; k += 16u) {\n"
        "        char16 w = w_row[k];\n"
        "        char16 x = X[k];\n"
        "        acc = arm_dot_acc(w.s0123, x.s0123, acc);\n"
        "        acc = arm_dot_acc(w.s4567, x.s4567, acc);\n"
        "        acc = arm_dot_acc(w.s89ab, x.s89ab, acc);\n"
        "        acc = arm_dot_acc(w.scdef, x.scdef, acc);\n"
        "    }\n"
        "    int sum = sub_group_reduce_add(acc);\n"
        "    if (lane == 0u) Y[row] = (float)sum * scales[row];\n"
        "}\n";

    void* prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    if (clBuildProgram(prog, 1, &dev, "-cl-std=CL2.0", NULL, NULL) != 0) return;
    void* krn_fadd = clCreateKernel(prog, "vadd", &err);
    void* krn_gemv = clCreateKernel(prog, "q8_gemv", &err);
    m->cold_init_ms = (double)(now_ns() - t_init0) / 1e6;

    /* CL_MEM_READ_WRITE(1) | CL_MEM_ALLOC_HOST_PTR(1<<4=16) | CL_MEM_COPY_HOST_PTR(1<<5=32) */
    float init_f[CHAIN_LEN] = {0};
    for (uint32_t i = 0; i < CHAIN_LEN; ++i) init_f[i] = 1.0f;
    void* bA = clCreateBuffer(ctx, 1 | 16 | 32, sizeof(init_f), init_f, &err);
    void* bB = clCreateBuffer(ctx, 1 | 16 | 32, sizeof(init_f), init_f, &err);
    clSetKernelArg(krn_fadd, 0, sizeof(void*), &bA);
    clSetKernelArg(krn_fadd, 1, sizeof(void*), &bB);

    size_t gws_f = CHAIN_LEN, lws_f = 64;
    clEnqueueNDRangeKernel(q, krn_fadd, 1, NULL, &gws_f, &lws_f, 0, NULL, NULL);
    clFinish(q);

    /* Unbatched 100 individual submissions */
    uint64_t t0 = now_ns();
    for (uint32_t i = 0; i < CHAIN_N; ++i) {
        clEnqueueNDRangeKernel(q, krn_fadd, 1, NULL, &gws_f, &lws_f, 0, NULL, NULL);
        clFinish(q);
    }
    m->chain100_unbatched_ms = (double)(now_ns() - t0) / 1e6;

    /* Queued 100 enqueues + single clFinish */
    const int q_iters = 50;
    t0 = now_ns();
    for (int it = 0; it < q_iters; ++it) {
        for (uint32_t i = 0; i < CHAIN_N; ++i) {
            clEnqueueNDRangeKernel(q, krn_fadd, 1, NULL, &gws_f, &lws_f, 0, NULL, NULL);
        }
        clFinish(q);
    }
    m->chain100_graph_ms = ((double)(now_ns() - t0) / (double)q_iters) / 1e6;

    /* GEMV */
    void* bW = clCreateBuffer(ctx, 1 | 16 | 32, (size_t)GEMV_M * GEMV_K, (void*)W, &err);
    void* bX = clCreateBuffer(ctx, 1 | 16 | 32, GEMV_K, (void*)X, &err);
    void* bS = clCreateBuffer(ctx, 1 | 16 | 32, GEMV_M * sizeof(float), (void*)scales, &err);
    void* bY = clCreateBuffer(ctx, 1 | 16,      GEMV_M * sizeof(float), NULL, &err);
    uint32_t k16 = GEMV_K16;
    clSetKernelArg(krn_gemv, 0, sizeof(void*), &bW);
    clSetKernelArg(krn_gemv, 1, sizeof(void*), &bX);
    clSetKernelArg(krn_gemv, 2, sizeof(void*), &bS);
    clSetKernelArg(krn_gemv, 3, sizeof(void*), &bY);
    clSetKernelArg(krn_gemv, 4, sizeof(uint32_t), &k16);

    size_t gws_g = (GEMV_M / 4U) * 64U, lws_g = 64U;
    for (int w = 0; w < 40; ++w) {
        clEnqueueNDRangeKernel(q, krn_gemv, 1, NULL, &gws_g, &lws_g, 0, NULL, NULL);
        clFinish(q);
    }
    float* hY = (float*)calloc(GEMV_M, sizeof(float));
    clEnqueueReadBuffer(q, bY, 1, 0, GEMV_M * sizeof(float), hY, 0, NULL, NULL);
    m->max_err = check_accuracy(Y_ref, hY, GEMV_M);
    free(hY);

    t0 = now_ns();
    for (int it = 0; it < GEMV_ITERS; ++it) {
        clEnqueueNDRangeKernel(q, krn_gemv, 1, NULL, &gws_g, &lws_g, 0, NULL, NULL);
        clFinish(q);
    }
    double dt_ns = (double)(now_ns() - t0) / (double)GEMV_ITERS;
    const double bytes_moved  = (double)(GEMV_M * GEMV_K + GEMV_K + GEMV_M * 8U);
    const double ops_per_call = 2.0 * (double)GEMV_M * (double)GEMV_K;

    m->gemv_ms   = dt_ns / 1e6;
    m->gemv_gbs  = bytes_moved / dt_ns;
    m->gemv_gops = ops_per_call / dt_ns;
    m->ok        = 1;
}

/* ==========================================================================
 * [3] Stock OEM Vulkan 1.1 Compute (`libvulkan.so` + SPIR-V)
 * ========================================================================== */
static uint32_t find_vk_mem_type(const VkPhysicalDeviceMemoryProperties* mp,
                                 uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((type_bits & (1U << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req))
            return i;
    }
    return 0;
}

static void bench_vulkan(const int8_t* W, const int8_t* X, const float* scales,
                         const float* Y_ref, bench_metrics_t* m) {
    memset(m, 0, sizeof(*m));
    m->name = "Stock Vulkan 1.1 (No HW IDP)";

    uint64_t t_init0 = now_ns();
    void* libvk = dlopen("libvulkan.so", RTLD_NOW);
    if (!libvk) return;

    PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(libvk, "vkGetInstanceProcAddr");
    if (!gipa) return;

    PFN_vkCreateInstance vkCreateInstance_p = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance_p(&ici, NULL, &inst) != VK_SUCCESS) return;

    #define VK_LOAD_I(fn) PFN_##fn fn##_p = (PFN_##fn)gipa(inst, #fn)
    VK_LOAD_I(vkEnumeratePhysicalDevices);
    VK_LOAD_I(vkGetPhysicalDeviceMemoryProperties);
    VK_LOAD_I(vkCreateDevice);
    VK_LOAD_I(vkGetDeviceProcAddr);

    uint32_t nd = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    vkEnumeratePhysicalDevices_p(inst, &nd, &pd);
    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties_p(pd, &mem_props);

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &qprio
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci
    };
    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice_p(pd, &dci, NULL, &dev) != VK_SUCCESS) return;

    #define VK_LOAD_D(fn) PFN_##fn fn##_p = (PFN_##fn)vkGetDeviceProcAddr_p(dev, #fn)
    VK_LOAD_D(vkGetDeviceQueue);
    VK_LOAD_D(vkCreateBuffer);
    VK_LOAD_D(vkGetBufferMemoryRequirements);
    VK_LOAD_D(vkAllocateMemory);
    VK_LOAD_D(vkBindBufferMemory);
    VK_LOAD_D(vkMapMemory);
    VK_LOAD_D(vkCreateShaderModule);
    VK_LOAD_D(vkCreateDescriptorSetLayout);
    VK_LOAD_D(vkCreatePipelineLayout);
    VK_LOAD_D(vkCreateComputePipelines);
    VK_LOAD_D(vkCreateDescriptorPool);
    VK_LOAD_D(vkAllocateDescriptorSets);
    VK_LOAD_D(vkUpdateDescriptorSets);
    VK_LOAD_D(vkCreateCommandPool);
    VK_LOAD_D(vkAllocateCommandBuffers);
    VK_LOAD_D(vkBeginCommandBuffer);
    VK_LOAD_D(vkEndCommandBuffer);
    VK_LOAD_D(vkCmdBindPipeline);
    VK_LOAD_D(vkCmdBindDescriptorSets);
    VK_LOAD_D(vkCmdPushConstants);
    VK_LOAD_D(vkCmdDispatch);
    VK_LOAD_D(vkCmdPipelineBarrier);
    VK_LOAD_D(vkCreateFence);
    VK_LOAD_D(vkResetFences);
    VK_LOAD_D(vkWaitForFences);
    VK_LOAD_D(vkQueueSubmit);

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue_p(dev, 0, 0, &queue);

    /* Create shader modules & pipelines for FADD (3 bindings) & GEMV (4 bindings + push const) */
    VkShaderModule sm_fadd, sm_gemv;
    VkShaderModuleCreateInfo smci1 = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                       .codeSize = sizeof(VK_FADD_SPV), .pCode = VK_FADD_SPV };
    VkShaderModuleCreateInfo smci2 = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                       .codeSize = sizeof(VK_Q8_GEMV_SPV), .pCode = VK_Q8_GEMV_SPV };
    vkCreateShaderModule_p(dev, &smci1, NULL, &sm_fadd);
    vkCreateShaderModule_p(dev, &smci2, NULL, &sm_gemv);

    VkDescriptorSetLayoutBinding binds[4];
    for (uint32_t i = 0; i < 4; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        binds[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayout dsl_fadd, dsl_gemv;
    VkDescriptorSetLayoutCreateInfo dslci1 = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                               .bindingCount = 3, .pBindings = binds };
    VkDescriptorSetLayoutCreateInfo dslci2 = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                               .bindingCount = 4, .pBindings = binds };
    vkCreateDescriptorSetLayout_p(dev, &dslci1, NULL, &dsl_fadd);
    vkCreateDescriptorSetLayout_p(dev, &dslci2, NULL, &dsl_gemv);

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 4 };
    VkPipelineLayout pl_fadd, pl_gemv;
    VkPipelineLayoutCreateInfo plci1 = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                         .setLayoutCount = 1, .pSetLayouts = &dsl_fadd };
    VkPipelineLayoutCreateInfo plci2 = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                         .setLayoutCount = 1, .pSetLayouts = &dsl_gemv,
                                         .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    vkCreatePipelineLayout_p(dev, &plci1, NULL, &pl_fadd);
    vkCreatePipelineLayout_p(dev, &plci2, NULL, &pl_gemv);

    VkComputePipelineCreateInfo cpci[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                       .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_fadd, .pName = "main" },
            .layout = pl_fadd
        },
        {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                       .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_gemv, .pName = "main" },
            .layout = pl_gemv
        }
    };
    VkPipeline pipes[2];
    vkCreateComputePipelines_p(dev, VK_NULL_HANDLE, 2, cpci, NULL, pipes);
    m->cold_init_ms = (double)(now_ns() - t_init0) / 1e6;

    /* Allocate 7 storage buffers (3 for FADD, 4 for GEMV) in HOST_VISIBLE | HOST_COHERENT */
    VkDeviceSize sizes[7] = {
        CHAIN_LEN * 4, CHAIN_LEN * 4, CHAIN_LEN * 4,
        (VkDeviceSize)GEMV_M * GEMV_K, GEMV_K, GEMV_M * 4, GEMV_M * 4
    };
    VkBuffer bufs[7];
    VkDeviceMemory mems[7];
    void* ptrs[7];
    for (int i = 0; i < 7; ++i) {
        VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                   .size = sizes[i], .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
        vkCreateBuffer_p(dev, &bci, NULL, &bufs[i]);
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements_p(dev, bufs[i], &mr);
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mr.size,
            .memoryTypeIndex = find_vk_mem_type(&mem_props, mr.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        };
        vkAllocateMemory_p(dev, &mai, NULL, &mems[i]);
        vkBindBufferMemory_p(dev, bufs[i], mems[i], 0);
        vkMapMemory_p(dev, mems[i], 0, sizes[i], 0, &ptrs[i]);
    }

    memcpy(ptrs[3], W, (size_t)GEMV_M * GEMV_K);
    memcpy(ptrs[4], X, GEMV_K);
    memcpy(ptrs[5], scales, GEMV_M * sizeof(float));
    memset(ptrs[6], 0, GEMV_M * sizeof(float));

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8 };
    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                        .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &dps };
    VkDescriptorPool dpool;
    vkCreateDescriptorPool_p(dev, &dpci, NULL, &dpool);

    VkDescriptorSetLayout layouts[2] = { dsl_fadd, dsl_gemv };
    VkDescriptorSet dsets[2];
    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                         .descriptorPool = dpool, .descriptorSetCount = 2, .pSetLayouts = layouts };
    vkAllocateDescriptorSets_p(dev, &dsai, dsets);

    VkDescriptorBufferInfo dbis[7];
    VkWriteDescriptorSet writes[7];
    for (int i = 0; i < 7; ++i) {
        dbis[i].buffer = bufs[i]; dbis[i].offset = 0; dbis[i].range = sizes[i];
        memset(&writes[i], 0, sizeof(VkWriteDescriptorSet));
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = (i < 3) ? dsets[0] : dsets[1];
        writes[i].dstBinding = (uint32_t)((i < 3) ? i : (i - 3));
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets_p(dev, 7, writes, 0, NULL);

    VkCommandPool cpool;
    VkCommandPoolCreateInfo cpci_pool = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = 0 };
    vkCreateCommandPool_p(dev, &cpci_pool, NULL, &cpool);

    VkCommandBuffer cbs[3]; /* 0: 1x FADD, 1: 100x FADD batched, 2: GEMV */
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                         .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                         .commandBufferCount = 3 };
    vkAllocateCommandBuffers_p(dev, &cbai, cbs);

    VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    /* Record cb[0]: 1x FADD */
    vkBeginCommandBuffer_p(cbs[0], &cbbi);
    vkCmdBindPipeline_p(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipes[0]);
    vkCmdBindDescriptorSets_p(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pl_fadd, 0, 1, &dsets[0], 0, NULL);
    vkCmdDispatch_p(cbs[0], CHAIN_LEN / 64U, 1, 1);
    vkEndCommandBuffer_p(cbs[0]);

    /* Record cb[1]: 100x chained FADDs with memory barriers */
    VkMemoryBarrier mbar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    };
    vkBeginCommandBuffer_p(cbs[1], &cbbi);
    vkCmdBindPipeline_p(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pipes[0]);
    vkCmdBindDescriptorSets_p(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pl_fadd, 0, 1, &dsets[0], 0, NULL);
    for (uint32_t i = 0; i < CHAIN_N; ++i) {
        vkCmdDispatch_p(cbs[1], CHAIN_LEN / 64U, 1, 1);
        if (i + 1 < CHAIN_N) {
            vkCmdPipelineBarrier_p(cbs[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mbar, 0, NULL, 0, NULL);
        }
    }
    vkEndCommandBuffer_p(cbs[1]);

    /* Record cb[2]: Q8 GEMV */
    uint32_t k16 = GEMV_K16;
    vkBeginCommandBuffer_p(cbs[2], &cbbi);
    vkCmdBindPipeline_p(cbs[2], VK_PIPELINE_BIND_POINT_COMPUTE, pipes[1]);
    vkCmdBindDescriptorSets_p(cbs[2], VK_PIPELINE_BIND_POINT_COMPUTE, pl_gemv, 0, 1, &dsets[1], 0, NULL);
    vkCmdPushConstants_p(cbs[2], pl_gemv, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &k16);
    vkCmdDispatch_p(cbs[2], GEMV_M / 4U, 1, 1);
    vkEndCommandBuffer_p(cbs[2]);

    VkFence fence;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    vkCreateFence_p(dev, &fci, NULL, &fence);

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1 };

    /* Benchmark 100 unbatched submissions */
    si.pCommandBuffers = &cbs[0];
    vkQueueSubmit_p(queue, 1, &si, fence);
    vkWaitForFences_p(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    vkResetFences_p(dev, 1, &fence);

    uint64_t t0 = now_ns();
    for (uint32_t i = 0; i < CHAIN_N; ++i) {
        vkQueueSubmit_p(queue, 1, &si, fence);
        vkWaitForFences_p(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences_p(dev, 1, &fence);
    }
    m->chain100_unbatched_ms = (double)(now_ns() - t0) / 1e6;

    /* Benchmark 100-dispatch pre-recorded command buffer */
    si.pCommandBuffers = &cbs[1];
    vkQueueSubmit_p(queue, 1, &si, fence);
    vkWaitForFences_p(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    vkResetFences_p(dev, 1, &fence);

    const int b_iters = 50;
    t0 = now_ns();
    for (int it = 0; it < b_iters; ++it) {
        vkQueueSubmit_p(queue, 1, &si, fence);
        vkWaitForFences_p(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences_p(dev, 1, &fence);
    }
    m->chain100_graph_ms = ((double)(now_ns() - t0) / (double)b_iters) / 1e6;

    /* Benchmark Q8 GEMV */
    si.pCommandBuffers = &cbs[2];
    for (int w = 0; w < 40; ++w) {
        vkQueueSubmit_p(queue, 1, &si, fence);
        vkWaitForFences_p(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences_p(dev, 1, &fence);
    }
    m->max_err = check_accuracy(Y_ref, (const float*)ptrs[6], GEMV_M);

    t0 = now_ns();
    for (int it = 0; it < GEMV_ITERS; ++it) {
        vkQueueSubmit_p(queue, 1, &si, fence);
        vkWaitForFences_p(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences_p(dev, 1, &fence);
    }
    double dt_ns = (double)(now_ns() - t0) / (double)GEMV_ITERS;
    const double bytes_moved  = (double)(GEMV_M * GEMV_K + GEMV_K + GEMV_M * 8U);
    const double ops_per_call = 2.0 * (double)GEMV_M * (double)GEMV_K;

    m->gemv_ms   = dt_ns / 1e6;
    m->gemv_gbs  = bytes_moved / dt_ns;
    m->gemv_gops = ops_per_call / dt_ns;
    m->ok        = 1;
}

int main(void) {
    printf("=================================================================================\n");
    printf("  mali-bench — 4-Way Head-to-Head Retail Realme 8i (MT6781 / Mali-G57) Benchmark\n");
    printf("  Workload A : %u-Kernel Sequential Compute Chain (Batch-1 AI Layer Simulation)\n", CHAIN_N);
    printf("  Workload B : Quantized INT8 AI Matrix-Vector (`Q8_0` GEMV %ux%u = 4.19M weights)\n", GEMV_M, GEMV_K);
    printf("=================================================================================\n\n");

    int8_t* W      = (int8_t*)malloc((size_t)GEMV_M * GEMV_K);
    int8_t* X      = (int8_t*)malloc(GEMV_K);
    float*  scales = (float*)malloc(GEMV_M * sizeof(float));
    float*  Y_ref  = (float*)malloc(GEMV_M * sizeof(float));

    uint32_t seed = 0x12345678U;
    for (size_t i = 0; i < (size_t)GEMV_M * GEMV_K; ++i) {
        seed = seed * 1664525U + 1013904223U;
        W[i] = (int8_t)(((int32_t)(seed >> 24) & 0x7F) - 64);
    }
    for (uint32_t k = 0; k < GEMV_K; ++k) {
        seed = seed * 1664525U + 1013904223U;
        X[k] = (int8_t)(((int32_t)(seed >> 24) & 0x7F) - 64);
    }
    for (uint32_t r = 0; r < GEMV_M; ++r) {
        scales[r] = 0.001f + (float)(r & 15U) * 0.0005f;
    }

    compute_golden_ref(W, X, scales, Y_ref);

    bench_metrics_t res[5];
    printf("[1/4] Benchmarking Bare-Metal /dev/mali0 (`mali_raw.h` — Raw Valhall ISA)...\n");
    bench_mali_raw(W, X, scales, Y_ref, &res[0]);

    printf("[2/4] Benchmarking Stock OEM Vulkan 1.1 (`libvulkan.so` — SPIR-V)...\n");
    bench_vulkan(W, X, scales, Y_ref, &res[1]);

    printf("[3/4] Benchmarking Stock ARM OpenCL 3.0 (`libOpenCL.so` — ARM IDP)...\n");
    bench_opencl(W, X, scales, Y_ref, &res[2]);

    printf("[4/4] Benchmarking ARM Cortex-A76 CPU (`NEON SDOT` 1-Core & 2-Big-Cores)...\n");
    bench_cpu_sdot(W, X, scales, Y_ref, &res[3], &res[4]);

    printf("\n=================================================================================\n");
    printf("  RESULTS TABLE 1: ENGINE STARTUP & 100-KERNEL GRAPH DISPATCH OVERHEAD\n");
    printf("=================================================================================\n");
    printf("  %-32s | %10s | %15s | %13s\n",
           "Engine", "Cold Init", "100x Unbatched", "100x Graph");
    printf("  ---------------------------------+------------+-----------------+--------------\n");
    for (int i = 0; i < 3; ++i) {
        if (!res[i].ok) continue;
        printf("  %-32s | %7.2f ms | %12.2f ms | %10.2f ms\n",
               res[i].name, res[i].cold_init_ms,
               res[i].chain100_unbatched_ms, res[i].chain100_graph_ms);
    }

    printf("\n=================================================================================\n");
    printf("  RESULTS TABLE 2: QUANTIZED INT8 AI GEMV (4096 x 1024 = 4.19M INT8 WEIGHTS)\n");
    printf("=================================================================================\n");
    printf("  %-32s | %9s | %9s | %9s | %8s\n",
           "Engine", "Latency", "Bandwidth", "Compute", "Max Err");
    printf("  ---------------------------------+-----------+-----------+-----------+---------\n");
    for (int i = 0; i < 5; ++i) {
        if (!res[i].ok) continue;
        printf("  %-32s | %6.3f ms | %5.2f GB/s | %5.2f GOPS| %.2e\n",
               res[i].name, res[i].gemv_ms, res[i].gemv_gbs, res[i].gemv_gops, res[i].max_err);
    }
    printf("=================================================================================\n");

    free(Y_ref);
    free(scales);
    free(X);
    free(W);
    return 0;
}
