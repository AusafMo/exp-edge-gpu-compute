#ifndef MGPU_LLAMA_HETERO_H
#define MGPU_LLAMA_HETERO_H

/*
 * mgpu_llama_hetero.h — Heterogeneous Bare-Metal `/dev/mali0` Valhall v9 +
 *                       Dynamic `big.LITTLE` ARMv8.2 `SDOT` Co-Execution for `llama.cpp`
 *
 * Designed to drop directly into `ggml/src/ggml-cpu/llamafile/sgemm.cpp` (`GGML_TYPE_Q8_0`).
 *
 * Solves two major bottlenecks in upstream `llama.cpp` on retail ARM Android phones:
 *   1. Upstream `tinyBLAS_Q0_ARM` uses static `duty = tiles / nth` partitioning,
 *      forcing fast out-of-order Cortex-A76 cores to spin idle ~70% of prompt prefill
 *      waiting on 3.5x slower in-order Cortex-A55 cores, and uses 3x3 tiles with
 *      table-lookup FP16 conversion.
 *   2. Upstream leaves the ARM Mali Valhall GPU completely idle (or falls back to a
 *      crippled stock Vulkan 1.1 driver lacking `VK_KHR_shader_integer_dot_product`
 *      and capped at 256 MB `maxStorageBufferRange`).
 *
 * Here, thread 0 asynchronously dispatches the top `m_gpu` rows to `/dev/mali0`
 * executing raw 64-bit Valhall v9 `IDP.v4s8` machine code (`VALHALL_Q8_0_GEMM_4X16_ISA`)
 * while all `nth` CPU cores dynamically work-steal `4x4` register-blocked ARMv8.2
 * `SDOT` + hardware `FCVT` (`__fp16`) tiles across the remaining `m - m_gpu` rows.
 *
 * Runtime controls (environment variables):
 *   - `MGPU_MALI_SPLIT`:
 *       unset / "auto" -> 0% GPU offload (default; CPU-only big.LITTLE path to avoid TDP throttling)
 *       "0"            -> explicit 0% GPU (isolates 4x4 ARMv8.2 SDOT + dynamic big.LITTLE CPU engine)
 *       "1".."100"     -> explicit percentage of rows dispatched to `/dev/mali0`
 *   - `MGPU_STATS=1`   -> prints cumulative `/dev/mali0` dispatch count & cached MB at exit
 */

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)

#include <arm_neon.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(__linux__)
#include "mali_raw.h"
#include "../kernels/valhall_kernels.h"
#endif

namespace mgpu_hetero {

struct __attribute__((packed)) Q8Block {
    __fp16 d;
    int8_t qs[32];
};
static_assert(sizeof(Q8Block) == 34, "Q8Block must match 34-byte ggml block_q8_0");

struct __attribute__((packed)) Q8Block4x4 {
    __fp16 d[4];
    int8_t qs[128];
};
static_assert(sizeof(Q8Block4x4) == 136, "Q8Block4x4 must match 136-byte ggml block_q8_0x4");

#if defined(__linux__)

static constexpr size_t MAX_WEIGHT_SLABS   = 32;            /* Up to 512 MB on-demand GPU cache */
static constexpr size_t WEIGHT_SLAB_BYTES  = 16ULL << 20;   /* 16 MB per /dev/mali0 slab        */
static constexpr size_t MAX_CACHED_TENSORS = 512;

struct CachedWeightEntry {
    const void* src_ptr;
    int64_t     k;
    int64_t     lda;
    int64_t     cached_m;
    int8_t*     a_qs_cpu;
    uint64_t    a_qs_gva;
    float*      a_d_cpu;
    uint64_t    a_d_gva;
};

struct HeteroRuntime {
    bool              initialized = false;
    bool              mali_ok     = false;
    int               split_pct   = -1; /* -1 = auto, 0..100 = explicit */
    bool              print_stats = false;

    mali_raw_ctx_t    ctx{};
    mali_raw_kernel_t krn_q8_gemm{};
    mali_raw_graph_t  graph{};

    /* Persistent coherent scratch buffers for activation B and GPU output C */
    mali_raw_buf_t    buf_b_qs{};
    mali_raw_buf_t    buf_b_d{};
    mali_raw_buf_t    buf_c{};

    /* On-demand 16 MB unified /dev/mali0 slabs for cached packed weight prefixes */
    mali_raw_buf_t    slabs[MAX_WEIGHT_SLABS]{};
    size_t            num_slabs      = 0;
    size_t            cur_slab_off   = 0;
    size_t            total_cache_b  = 0;

    CachedWeightEntry entries[MAX_CACHED_TENSORS]{};
    size_t            num_entries    = 0;

    /* Per-op coordination shared across ggml worker threads */
    std::atomic<int64_t> next_tile{0};
    int64_t              active_m_gpu = 0;
    bool                 gpu_in_flight = false;
    uint64_t             gpu_dispatches = 0;
    uint64_t             gpu_rows_total = 0;

    void init_once() {
        if (initialized) return;
        initialized = true;

        const char* env_split = std::getenv("MGPU_MALI_SPLIT");
        if (env_split && env_split[0] != '\0' && std::strcmp(env_split, "auto") != 0) {
            int v = std::atoi(env_split);
            if (v < 0) v = 0;
            if (v > 100) v = 100;
            split_pct = v;
        } else {
            /* Default 0 avoids MT6781 shared SoC TDP throttling when all 8 CPU cores are active;
             * set MGPU_MALI_SPLIT=1..100 to offload Q8_0 rows directly to /dev/mali0 Valhall ISA. */
            split_pct = 0;
        }
        const char* env_stats = std::getenv("MGPU_STATS");
        print_stats = (env_stats && std::atoi(env_stats) != 0);

        if (split_pct == 0) {
            mali_ok = false;
            return;
        }

        if (mali_raw_init(&ctx) < 0) {
            mali_ok = false;
            return;
        }
        if (mali_raw_load_kernel(&ctx,
                                 VALHALL_Q8_0_GEMM_4X16_ISA,
                                 sizeof(VALHALL_Q8_0_GEMM_4X16_ISA) / sizeof(uint64_t),
                                 VALHALL_Q8_0_GEMM_PRELOAD,
                                 &krn_q8_gemm) < 0 ||
            mali_raw_graph_init(&ctx, 8, &graph) < 0) {
            mali_raw_destroy(&ctx);
            mali_ok = false;
            return;
        }

        /* Allocate scratch for up to N=1024 tokens x K=256 (8192 inner dim) & M_gpu=8192 */
        const uint32_t coh = BASE_MEM_PROT_GPU_WR | BASE_MEM_COHERENT_LOCAL;
        if (mali_raw_alloc_ex(&ctx, 4ULL << 20, coh, &buf_b_qs) < 0 ||
            mali_raw_alloc_ex(&ctx, 512ULL << 10, coh, &buf_b_d) < 0 ||
            mali_raw_alloc_ex(&ctx, 16ULL << 20, coh, &buf_c) < 0) {
            mali_raw_destroy(&ctx);
            mali_ok = false;
            return;
        }
        mali_ok = true;
    }

    ~HeteroRuntime() {
        if (print_stats) {
            std::fprintf(stderr,
                         "\n[mgpu-hetero] /dev/mali0 dispatches=%llu | GPU rows=%llu | cached=%.2f MiB (%zu slabs)\n",
                         (unsigned long long)gpu_dispatches,
                         (unsigned long long)gpu_rows_total,
                         (double)total_cache_b / (1024.0 * 1024.0),
                         num_slabs);
        }
        if (mali_ok) {
            for (size_t i = 0; i < num_slabs; ++i) {
                mali_raw_free(&ctx, &slabs[i]);
            }
            mali_raw_free(&ctx, &buf_c);
            mali_raw_free(&ctx, &buf_b_d);
            mali_raw_free(&ctx, &buf_b_qs);
            mali_raw_destroy(&ctx);
        }
    }

    bool slab_suballoc(size_t bytes, void** out_cpu, uint64_t* out_gva) {
        bytes = (bytes + 63U) & ~63ULL;
        if (bytes > WEIGHT_SLAB_BYTES) {
            /* Dedicated oversized buffer (e.g. when MGPU_MALI_SPLIT=100 on large FFN) */
            if (num_slabs >= MAX_WEIGHT_SLABS) return false;
            const uint32_t coh = BASE_MEM_PROT_GPU_WR | BASE_MEM_COHERENT_LOCAL;
            if (mali_raw_alloc_ex(&ctx, bytes, coh, &slabs[num_slabs]) < 0) return false;
            *out_cpu = slabs[num_slabs].cpu;
            *out_gva = slabs[num_slabs].gva;
            total_cache_b += slabs[num_slabs].bytes;
            num_slabs++;
            return true;
        }

        if (num_slabs == 0 || cur_slab_off + bytes > slabs[num_slabs - 1].bytes) {
            if (num_slabs >= MAX_WEIGHT_SLABS) return false;
            const uint32_t coh = BASE_MEM_PROT_GPU_WR | BASE_MEM_COHERENT_LOCAL;
            if (mali_raw_alloc_ex(&ctx, WEIGHT_SLAB_BYTES, coh, &slabs[num_slabs]) < 0) return false;
            total_cache_b += slabs[num_slabs].bytes;
            num_slabs++;
            cur_slab_off = 0;
        }

        mali_raw_buf_t& s = slabs[num_slabs - 1];
        *out_cpu = (uint8_t*)s.cpu + cur_slab_off;
        *out_gva = s.gva + cur_slab_off;
        cur_slab_off += bytes;
        return true;
    }

    const CachedWeightEntry* get_or_pack_weights(const Q8Block* A, int64_t need_m,
                                                 int64_t max_cache_m, int64_t k, int64_t lda) {
        for (size_t i = 0; i < num_entries; ++i) {
            if (entries[i].src_ptr == (const void*)A &&
                entries[i].k == k && entries[i].lda == lda &&
                entries[i].cached_m >= need_m) {
                return &entries[i];
            }
        }
        if (num_entries >= MAX_CACHED_TENSORS) return nullptr;

        int64_t pack_m = (max_cache_m >= need_m) ? max_cache_m : need_m;
        size_t qs_bytes = (size_t)pack_m * (size_t)k * 32U;
        size_t d_bytes  = (size_t)pack_m * (size_t)k * sizeof(float);

        void* qs_cpu = nullptr; uint64_t qs_gva = 0;
        void* d_cpu  = nullptr; uint64_t d_gva  = 0;
        if (!slab_suballoc(qs_bytes, &qs_cpu, &qs_gva) ||
            !slab_suballoc(d_bytes,  &d_cpu,  &d_gva)) {
            return nullptr;
        }

        int8_t* dst_qs = (int8_t*)qs_cpu;
        float*  dst_d  = (float*)d_cpu;
        const int64_t tiles4 = pack_m / 4;

        for (int64_t tm = 0; tm < tiles4; ++tm) {
            const int64_t ii = tm * 4;
            const Q8Block* r0 = A + (ii + 0) * lda;
            const Q8Block* r1 = A + (ii + 1) * lda;
            const Q8Block* r2 = A + (ii + 2) * lda;
            const Q8Block* r3 = A + (ii + 3) * lda;
            for (int64_t l = 0; l < k; ++l) {
                int8_t* q = dst_qs + (size_t)(tm * k + l) * 128U;
                vst1q_s8(q +   0, vld1q_s8(r0[l].qs));
                vst1q_s8(q +  16, vld1q_s8(r1[l].qs));
                vst1q_s8(q +  32, vld1q_s8(r2[l].qs));
                vst1q_s8(q +  48, vld1q_s8(r3[l].qs));
                vst1q_s8(q +  64, vld1q_s8(r0[l].qs + 16));
                vst1q_s8(q +  80, vld1q_s8(r1[l].qs + 16));
                vst1q_s8(q +  96, vld1q_s8(r2[l].qs + 16));
                vst1q_s8(q + 112, vld1q_s8(r3[l].qs + 16));

                float* d = dst_d + (size_t)(tm * k + l) * 4U;
                d[0] = (float)r0[l].d;
                d[1] = (float)r1[l].d;
                d[2] = (float)r2[l].d;
                d[3] = (float)r3[l].d;
            }
        }

        CachedWeightEntry& e = entries[num_entries++];
        e.src_ptr  = (const void*)A;
        e.k        = k;
        e.lda      = lda;
        e.cached_m = pack_m;
        e.a_qs_cpu = dst_qs;
        e.a_qs_gva = qs_gva;
        e.a_d_cpu  = dst_d;
        e.a_d_gva  = d_gva;
        return &e;
    }
};

static inline HeteroRuntime& runtime() {
    static HeteroRuntime rt;
    return rt;
}

static inline void pack_B_groups(const Q8Block* B, int64_t n, int64_t k, int64_t ldb,
                                 int8_t* dst_qs, float* dst_d,
                                 int64_t cg_start, int64_t cg_end) {
    for (int64_t cg = cg_start; cg < cg_end; ++cg) {
        for (int64_t l = 0; l < k; ++l) {
            int8_t* q_lo = dst_qs + (size_t)(cg * k + l) * 512U;
            int8_t* q_hi = q_lo + 256U;
            float*  d    = dst_d  + (size_t)(cg * k + l) * 16U;
            const int64_t jj_base = cg * 16;
            if (jj_base + 16 <= n) {
                for (int lane = 0; lane < 16; ++lane) {
                    const Q8Block& blk = B[(jj_base + lane) * ldb + l];
                    vst1q_s8(q_lo + lane * 16, vld1q_s8(blk.qs));
                    vst1q_s8(q_hi + lane * 16, vld1q_s8(blk.qs + 16));
                    d[lane] = (float)blk.d;
                }
            } else {
                for (int lane = 0; lane < 16; ++lane) {
                    const int64_t jj = jj_base + lane;
                    if (jj < n) {
                        const Q8Block& blk = B[jj * ldb + l];
                        vst1q_s8(q_lo + lane * 16, vld1q_s8(blk.qs));
                        vst1q_s8(q_hi + lane * 16, vld1q_s8(blk.qs + 16));
                        d[lane] = (float)blk.d;
                    } else {
                        vst1q_s8(q_lo + lane * 16, vdupq_n_s8(0));
                        vst1q_s8(q_hi + lane * 16, vdupq_n_s8(0));
                        d[lane] = 0.0f;
                    }
                }
            }
        }
    }
}

#endif /* __linux__ */

/*
 * Fast 4x4 Register-Blocked ARMv8.2 SDOT + Hardware __fp16 FCVT Micro-Kernel.
 * Uses 28 of 32 NEON registers (zero stack spills), loading 4 A-blocks + 4 B-blocks
 * for 16 int8x32 dot products (2.00 dots/load vs upstream's 1.50 dots/load) and
 * hardware `FCVT` instead of table-lookup `GGML_FP16_TO_FP32`.
 */
static inline void kernel_q8_0_4x4(int64_t k,
                                   const Q8Block* __restrict A, int64_t lda,
                                   const Q8Block* __restrict B, int64_t ldb,
                                   float* __restrict C, int64_t ldc,
                                   int64_t ii, int64_t jj) {
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

    const Q8Block* a0 = A + (ii + 0) * lda;
    const Q8Block* a1 = A + (ii + 1) * lda;
    const Q8Block* a2 = A + (ii + 2) * lda;
    const Q8Block* a3 = A + (ii + 3) * lda;

    const Q8Block* b0 = B + (jj + 0) * ldb;
    const Q8Block* b1 = B + (jj + 1) * ldb;
    const Q8Block* b2 = B + (jj + 2) * ldb;
    const Q8Block* b3 = B + (jj + 3) * ldb;

    const int32x4_t z = vdupq_n_s32(0);

    for (int64_t l = 0; l < k; ++l) {
        const int8x16_t a0_lo = vld1q_s8(a0[l].qs);
        const int8x16_t a0_hi = vld1q_s8(a0[l].qs + 16);
        const int8x16_t a1_lo = vld1q_s8(a1[l].qs);
        const int8x16_t a1_hi = vld1q_s8(a1[l].qs + 16);
        const int8x16_t a2_lo = vld1q_s8(a2[l].qs);
        const int8x16_t a2_hi = vld1q_s8(a2[l].qs + 16);
        const int8x16_t a3_lo = vld1q_s8(a3[l].qs);
        const int8x16_t a3_hi = vld1q_s8(a3[l].qs + 16);

        const float da0 = (float)a0[l].d;
        const float da1 = (float)a1[l].d;
        const float da2 = (float)a2[l].d;
        const float da3 = (float)a3[l].d;

        {
            const int8x16_t blo = vld1q_s8(b0[l].qs);
            const int8x16_t bhi = vld1q_s8(b0[l].qs + 16);
            const float db = (float)b0[l].d;
            c00 = vfmaq_n_f32(c00, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a0_lo, blo), a0_hi, bhi)), da0 * db);
            c01 = vfmaq_n_f32(c01, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a1_lo, blo), a1_hi, bhi)), da1 * db);
            c02 = vfmaq_n_f32(c02, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a2_lo, blo), a2_hi, bhi)), da2 * db);
            c03 = vfmaq_n_f32(c03, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a3_lo, blo), a3_hi, bhi)), da3 * db);
        }
        {
            const int8x16_t blo = vld1q_s8(b1[l].qs);
            const int8x16_t bhi = vld1q_s8(b1[l].qs + 16);
            const float db = (float)b1[l].d;
            c10 = vfmaq_n_f32(c10, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a0_lo, blo), a0_hi, bhi)), da0 * db);
            c11 = vfmaq_n_f32(c11, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a1_lo, blo), a1_hi, bhi)), da1 * db);
            c12 = vfmaq_n_f32(c12, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a2_lo, blo), a2_hi, bhi)), da2 * db);
            c13 = vfmaq_n_f32(c13, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a3_lo, blo), a3_hi, bhi)), da3 * db);
        }
        {
            const int8x16_t blo = vld1q_s8(b2[l].qs);
            const int8x16_t bhi = vld1q_s8(b2[l].qs + 16);
            const float db = (float)b2[l].d;
            c20 = vfmaq_n_f32(c20, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a0_lo, blo), a0_hi, bhi)), da0 * db);
            c21 = vfmaq_n_f32(c21, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a1_lo, blo), a1_hi, bhi)), da1 * db);
            c22 = vfmaq_n_f32(c22, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a2_lo, blo), a2_hi, bhi)), da2 * db);
            c23 = vfmaq_n_f32(c23, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a3_lo, blo), a3_hi, bhi)), da3 * db);
        }
        {
            const int8x16_t blo = vld1q_s8(b3[l].qs);
            const int8x16_t bhi = vld1q_s8(b3[l].qs + 16);
            const float db = (float)b3[l].d;
            c30 = vfmaq_n_f32(c30, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a0_lo, blo), a0_hi, bhi)), da0 * db);
            c31 = vfmaq_n_f32(c31, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a1_lo, blo), a1_hi, bhi)), da1 * db);
            c32 = vfmaq_n_f32(c32, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a2_lo, blo), a2_hi, bhi)), da2 * db);
            c33 = vfmaq_n_f32(c33, vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, a3_lo, blo), a3_hi, bhi)), da3 * db);
        }
    }

    float* o0 = C + (jj + 0) * ldc + ii;
    float* o1 = C + (jj + 1) * ldc + ii;
    float* o2 = C + (jj + 2) * ldc + ii;
    float* o3 = C + (jj + 3) * ldc + ii;

    o0[0] = vaddvq_f32(c00); o0[1] = vaddvq_f32(c01); o0[2] = vaddvq_f32(c02); o0[3] = vaddvq_f32(c03);
    o1[0] = vaddvq_f32(c10); o1[1] = vaddvq_f32(c11); o1[2] = vaddvq_f32(c12); o1[3] = vaddvq_f32(c13);
    o2[0] = vaddvq_f32(c20); o2[1] = vaddvq_f32(c21); o2[2] = vaddvq_f32(c22); o2[3] = vaddvq_f32(c23);
    o3[0] = vaddvq_f32(c30); o3[1] = vaddvq_f32(c31); o3[2] = vaddvq_f32(c32); o3[3] = vaddvq_f32(c33);
}

static inline float dot_q8_0_1x1(int64_t k, const Q8Block* __restrict a, const Q8Block* __restrict b) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    const int32x4_t z = vdupq_n_s32(0);
    for (int64_t l = 0; l < k; ++l) {
        int32x4_t d = vdotq_s32(vdotq_s32(z, vld1q_s8(a[l].qs), vld1q_s8(b[l].qs)),
                                vld1q_s8(a[l].qs + 16), vld1q_s8(b[l].qs + 16));
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(d), (float)a[l].d * (float)b[l].d);
    }
    return vaddvq_f32(acc);
}

/*
 * Main entry point invoked simultaneously by all `params->nth` ggml threads.
 */
static inline bool mul_mat_q8_0_hetero(const struct ggml_compute_params* params,
                                       int64_t m, int64_t n, int64_t k,
                                       const void* A_void, int64_t lda,
                                       const void* B_void, int64_t ldb,
                                       void* C_void, int64_t ldc) {
    if (n < 2 || m <= 0 || k <= 0) return false;

    const auto* A = static_cast<const Q8Block*>(A_void);
    const auto* B = static_cast<const Q8Block*>(B_void);
    auto*       C = static_cast<float*>(C_void);

    const int ith = params->ith;
    const int nth = params->nth;

    int64_t m_gpu = 0;

#if defined(__linux__)
    HeteroRuntime& rt = runtime();
    if (ith == 0) {
        rt.init_once();
        rt.active_m_gpu  = 0;
        rt.gpu_in_flight = false;
        rt.next_tile.store(0, std::memory_order_relaxed);
    }

    /* Decide GPU slice when batch `n >= 16` (Prompt Prefill) and matrix fits scratch */
    int64_t candidate_m_gpu = 0;
    int64_t max_cache_m     = 0;
    const int64_t n_groups16 = (n + 15) / 16;
    const int64_t n_pad16    = n_groups16 * 16;

    if (n >= 16 && m >= 128 && m <= 16384) {
        /* Note: ensure ith==0 finishes init_once before workers read rt.mali_ok */
        ggml_barrier(params->threadpool);

        if (rt.mali_ok) {
            int pct = rt.split_pct;
            if (pct < 0) {
                /* Calibrated from measured 24.7 GOPS Mali-G57 MC2 vs big.LITTLE SDOT */
                if (nth <= 2)      pct = 16;
                else if (nth <= 4) pct = 13;
                else               pct = 11;
            }
            candidate_m_gpu = ((m * pct / 100) / 16) * 16;
            max_cache_m     = (rt.split_pct < 0) ? (((m * 18 / 100) / 16) * 16) : candidate_m_gpu;
            if (max_cache_m < candidate_m_gpu) max_cache_m = candidate_m_gpu;

            const size_t need_b_qs = (size_t)n_pad16 * (size_t)k * 32U;
            const size_t need_b_d  = (size_t)n_pad16 * (size_t)k * sizeof(float);
            const size_t need_c    = (size_t)n_pad16 * (size_t)candidate_m_gpu * sizeof(float);

            if (candidate_m_gpu >= 16 &&
                need_b_qs <= rt.buf_b_qs.bytes &&
                need_b_d  <= rt.buf_b_d.bytes &&
                need_c    <= rt.buf_c.bytes) {

                /* All CPU threads pack B into /dev/mali0 coherent memory in parallel! */
                const int64_t cg_start = (n_groups16 * ith) / nth;
                const int64_t cg_end   = (n_groups16 * (ith + 1)) / nth;
                pack_B_groups(B, n, k, ldb,
                              (int8_t*)rt.buf_b_qs.cpu, (float*)rt.buf_b_d.cpu,
                              cg_start, cg_end);

                CachedWeightEntry const* we = nullptr;
                if (ith == 0) {
                    we = rt.get_or_pack_weights(A, candidate_m_gpu, max_cache_m, k, lda);
                }
                ggml_barrier(params->threadpool);

                if (ith == 0 && we != nullptr) {
                    uint64_t fau[9] = {
                        0ULL,
                        0ULL,
                        rt.buf_c.gva,
                        rt.buf_b_d.gva,
                        rt.buf_b_qs.gva,
                        we->a_d_gva,
                        we->a_qs_gva,
                        (uint64_t)(uint32_t)(candidate_m_gpu / 4) | ((uint64_t)(uint32_t)k << 32),
                        0x000002000000000FULL
                    };
                    mali_raw_graph_reset(&rt.graph);
                    if (mali_raw_graph_push_2d(&rt.graph, &rt.krn_q8_gemm,
                                               64U,
                                               (uint32_t)(candidate_m_gpu / 16),
                                               (uint32_t)n_groups16,
                                               fau, VALHALL_Q8_0_GEMM_FAU_COUNT) == 0 &&
                        mali_raw_graph_submit_async(&rt.graph) == 0) {
                        rt.active_m_gpu  = candidate_m_gpu;
                        rt.gpu_in_flight = true;
                        rt.gpu_dispatches++;
                        rt.gpu_rows_total += (uint64_t)candidate_m_gpu;
                    }
                }
            }
        }
        ggml_barrier(params->threadpool);
        m_gpu = rt.active_m_gpu;
    } else {
        ggml_barrier(params->threadpool);
    }
#endif

    /*
     * Dynamic Lock-Free `big.LITTLE` Work-Stealing across rows [m_gpu .. m) x cols [0 .. n).
     * Fast Cortex-A76 cores naturally pull ~3.5x more 4x4 tiles than slow Cortex-A55 cores,
     * eliminating barrier stall while `/dev/mali0` executes rows [0 .. m_gpu) concurrently!
     */
    const int64_t m_cpu  = m - m_gpu;
    const int64_t m4     = (m_cpu / 4) * 4;
    const int64_t n4     = (n / 4) * 4;
    const int64_t ytiles = m4 / 4;
    const int64_t xtiles = n4 / 4;
    const int64_t tiles  = ytiles * xtiles;

    if (tiles > 0) {
#if defined(__linux__)
        std::atomic<int64_t>& ctr = runtime().next_tile;
#else
        static std::atomic<int64_t> fallback_ctr{0};
        if (ith == 0) fallback_ctr.store(0, std::memory_order_relaxed);
        ggml_barrier(params->threadpool);
        std::atomic<int64_t>& ctr = fallback_ctr;
#endif
        const int64_t grain = (tiles >= 1024) ? 8 : ((tiles >= 128) ? 4 : 1);
        for (;;) {
            const int64_t t0 = ctr.fetch_add(grain, std::memory_order_relaxed);
            if (t0 >= tiles) break;
            const int64_t t1 = (t0 + grain < tiles) ? (t0 + grain) : tiles;
            for (int64_t job = t0; job < t1; ++job) {
                const int64_t ii = m_gpu + (job % ytiles) * 4;
                const int64_t jj = (job / ytiles) * 4;
                kernel_q8_0_4x4(k, A, lda, B, ldb, C, ldc, ii, jj);
            }
        }
    }

    /* Cleanly handle any tail rows/columns when m_cpu % 4 != 0 or n % 4 != 0 */
    if (m4 < m_cpu) {
        for (int64_t jj = ith; jj < n4; jj += nth) {
            for (int64_t ii = m_gpu + m4; ii < m; ++ii) {
                C[jj * ldc + ii] = dot_q8_0_1x1(k, A + ii * lda, B + jj * ldb);
            }
        }
    }
    if (n4 < n) {
        for (int64_t ii = m_gpu + ith; ii < m; ii += nth) {
            for (int64_t jj = n4; jj < n; ++jj) {
                C[jj * ldc + ii] = dot_q8_0_1x1(k, A + ii * lda, B + jj * ldb);
            }
        }
    }

#if defined(__linux__)
    if (m_gpu > 0 && ith == 0) {
        if (mali_raw_graph_wait(&rt.graph) == 0) {
            /* Copy GPU slice [0 .. m_gpu) into destination columns */
            const float* c_gpu = (const float*)rt.buf_c.cpu;
            for (int64_t jj = 0; jj < n; ++jj) {
                std::memcpy(C + jj * ldc, c_gpu + jj * m_gpu, (size_t)m_gpu * sizeof(float));
            }
        } else {
            /* Fallback safety if GPU wait ever fails */
            for (int64_t jj = 0; jj < n; ++jj) {
                for (int64_t ii = 0; ii < m_gpu; ++ii) {
                    C[jj * ldc + ii] = dot_q8_0_1x1(k, A + ii * lda, B + jj * ldb);
                }
            }
        }
        rt.gpu_in_flight = false;
    }
#endif

    ggml_barrier(params->threadpool);
    return true;
}

/*
 * `CPU_REPACK` (`ggml/src/ggml-cpu/repack.cpp`) Co-Execution Integration:
 *   1. `repack_register_q8_0`: pre-packs the top `max_cache_m` rows of a `Q8_0`
 *      weight matrix into `/dev/mali0` unified slabs at model load time (0 ms runtime cost).
 *   2. `repack_begin_q8_0_4x4`: un-interleaves `block_q8_0x4` activations via NEON `vld4q_u32`
 *      across all CPU threads and submits `/dev/mali0` `VALHALL_Q8_0_GEMM_4X16_ISA` asynchronously
 *      for rows `[0 .. m_gpu)`, returning `m_gpu` so `CPU_REPACK` processes `[m_gpu .. m)`.
 *   3. `repack_finish_q8_0_4x4`: waits on `/dev/mali0` completion on thread 0 and writes `[0 .. m_gpu)`.
 */
static inline void copy_f32_neon(float* __restrict dst, const float* __restrict src, int64_t count) {
    int64_t i = 0;
    for (; i + 16 <= count; i += 16) {
        float32x4_t v0 = vld1q_f32(src + i +  0);
        float32x4_t v1 = vld1q_f32(src + i +  4);
        float32x4_t v2 = vld1q_f32(src + i +  8);
        float32x4_t v3 = vld1q_f32(src + i + 12);
        vst1q_f32(dst + i +  0, v0);
        vst1q_f32(dst + i +  4, v1);
        vst1q_f32(dst + i +  8, v2);
        vst1q_f32(dst + i + 12, v3);
    }
    for (; i + 4 <= count; i += 4) {
        vst1q_f32(dst + i, vld1q_f32(src + i));
    }
    for (; i < count; ++i) {
        dst[i] = src[i];
    }
}

static inline void repack_register_q8_0(const void* repacked_key_ptr,
                                        const void* raw_q8_0_src,
                                        int64_t m, int64_t k) {
#if defined(__linux__)
    /* Only cache large FFN projections (m >= 2048) unless explicit MGPU_MALI_SPLIT is set */
    HeteroRuntime& rt = runtime();
    rt.init_once();
    if (!rt.mali_ok) return;
    const int64_t min_m = (rt.split_pct > 0) ? 128 : 2048;
    if (m < min_m || m > 16384 || k <= 0) return;

    int pct = (rt.split_pct >= 0) ? rt.split_pct : 10;
    int64_t cache_m = ((m * pct / 100) / 16) * 16;
    if (cache_m < 16) return;

    const auto* A = static_cast<const Q8Block*>(raw_q8_0_src);
    const CachedWeightEntry* e = rt.get_or_pack_weights(A, cache_m, cache_m, k, k);
    if (e != nullptr) {
        const_cast<CachedWeightEntry*>(e)->src_ptr = repacked_key_ptr;
    }
#else
    (void)repacked_key_ptr; (void)raw_q8_0_src; (void)m; (void)k;
#endif
}

#if defined(__linux__)
static inline void pack_B_from_q8_0x4(const char* wdata_ptr, size_t nbw1,
                                      int64_t n, int64_t k,
                                      int8_t* dst_qs, float* dst_d,
                                      int64_t cg_start, int64_t cg_end) {
    const int64_t n4 = n - (n % 4);
    for (int64_t cg = cg_start; cg < cg_end; ++cg) {
        const int64_t jj_base = cg * 16;
        /* Fast path: 4 consecutive `block_q8_0x4` groups = 16 columns */
        if (jj_base + 16 <= n4) {
            const auto* g0 = reinterpret_cast<const Q8Block4x4*>(wdata_ptr + (jj_base +  0) * nbw1);
            const auto* g1 = reinterpret_cast<const Q8Block4x4*>(wdata_ptr + (jj_base +  4) * nbw1);
            const auto* g2 = reinterpret_cast<const Q8Block4x4*>(wdata_ptr + (jj_base +  8) * nbw1);
            const auto* g3 = reinterpret_cast<const Q8Block4x4*>(wdata_ptr + (jj_base + 12) * nbw1);

            for (int64_t l = 0; l < k; ++l) {
                auto* q_lo = reinterpret_cast<uint32_t*>(dst_qs + (size_t)(cg * k + l) * 512U);
                auto* q_hi = q_lo + 64U;
                float* d   = dst_d + (size_t)(cg * k + l) * 16U;

                const Q8Block4x4* gs[4] = { &g0[l], &g1[l], &g2[l], &g3[l] };
                for (int sub = 0; sub < 4; ++sub) {
                    uint32x4x4_t lo = vld4q_u32(reinterpret_cast<const uint32_t*>(gs[sub]->qs));
                    uint32x4x4_t hi = vld4q_u32(reinterpret_cast<const uint32_t*>(gs[sub]->qs + 64));
                    const int lane0 = sub * 4;
                    vst1q_u32(q_lo + (lane0 + 0) * 4, lo.val[0]);
                    vst1q_u32(q_lo + (lane0 + 1) * 4, lo.val[1]);
                    vst1q_u32(q_lo + (lane0 + 2) * 4, lo.val[2]);
                    vst1q_u32(q_lo + (lane0 + 3) * 4, lo.val[3]);
                    vst1q_u32(q_hi + (lane0 + 0) * 4, hi.val[0]);
                    vst1q_u32(q_hi + (lane0 + 1) * 4, hi.val[1]);
                    vst1q_u32(q_hi + (lane0 + 2) * 4, hi.val[2]);
                    vst1q_u32(q_hi + (lane0 + 3) * 4, hi.val[3]);
                    d[lane0 + 0] = (float)gs[sub]->d[0];
                    d[lane0 + 1] = (float)gs[sub]->d[1];
                    d[lane0 + 2] = (float)gs[sub]->d[2];
                    d[lane0 + 3] = (float)gs[sub]->d[3];
                }
            }
        } else {
            /* Edge group when n is not a multiple of 16 */
            for (int64_t l = 0; l < k; ++l) {
                uint8_t* q_lo = reinterpret_cast<uint8_t*>(dst_qs + (size_t)(cg * k + l) * 512U);
                uint8_t* q_hi = q_lo + 256U;
                float*   d    = dst_d + (size_t)(cg * k + l) * 16U;
                std::memset(q_lo, 0, 512U);
                std::memset(d, 0, 16U * sizeof(float));

                for (int lane = 0; lane < 16; ++lane) {
                    const int64_t jj = jj_base + lane;
                    if (jj >= n) break;
                    if (jj < n4) {
                        const int64_t base4 = (jj / 4) * 4;
                        const int     sub_c = (int)(jj % 4);
                        const auto*   g     = reinterpret_cast<const Q8Block4x4*>(wdata_ptr + base4 * nbw1);
                        d[lane] = (float)g[l].d[sub_c];
                        for (int blk4 = 0; blk4 < 4; ++blk4) {
                            std::memcpy(q_lo + lane * 16 + blk4 * 4,
                                        g[l].qs + (blk4 * 4 + sub_c) * 4, 4);
                            std::memcpy(q_hi + lane * 16 + blk4 * 4,
                                        g[l].qs + 64 + (blk4 * 4 + sub_c) * 4, 4);
                        }
                    } else {
                        const auto* b = reinterpret_cast<const Q8Block*>(wdata_ptr + jj * nbw1);
                        d[lane] = (float)b[l].d;
                        std::memcpy(q_lo + lane * 16, b[l].qs, 16);
                        std::memcpy(q_hi + lane * 16, b[l].qs + 16, 16);
                    }
                }
            }
        }
    }
}
#endif

static inline int64_t repack_begin_q8_0_4x4(const struct ggml_compute_params* params,
                                            const void* repacked_src0,
                                            const char* wdata_ptr, size_t nbw1,
                                            int64_t m, int64_t n, int64_t k) {
#if defined(__linux__)
    if (n < 16 || m < 128 || m > 16384 || k <= 0) return 0;
    HeteroRuntime& rt = runtime();
    const int ith = params->ith;
    const int nth = params->nth;

    if (ith == 0) {
        rt.init_once();
        rt.active_m_gpu  = 0;
        rt.gpu_in_flight = false;
    }
    ggml_barrier(params->threadpool);
    if (!rt.mali_ok) return 0;

    int pct = rt.split_pct;
    if (pct < 0) {
        if (m < 2048) return 0;
        if (nth <= 2)      pct = 7;
        else if (nth <= 4) pct = 6;
        else               pct = 5;
    }
    int64_t candidate_m_gpu = ((m * pct / 100) / 16) * 16;
    if (candidate_m_gpu < 16) return 0;

    const CachedWeightEntry* we = nullptr;
    for (size_t i = 0; i < rt.num_entries; ++i) {
        if (rt.entries[i].src_ptr == repacked_src0 && rt.entries[i].k == k) {
            we = &rt.entries[i];
            break;
        }
    }
    if (!we) return 0;
    if (candidate_m_gpu > we->cached_m) {
        candidate_m_gpu = (we->cached_m / 16) * 16;
    }
    if (candidate_m_gpu < 16) return 0;

    const int64_t n_groups16 = (n + 15) / 16;
    const int64_t n_pad16    = n_groups16 * 16;
    const size_t  need_b_qs  = (size_t)n_pad16 * (size_t)k * 32U;
    const size_t  need_b_d   = (size_t)n_pad16 * (size_t)k * sizeof(float);
    const size_t  need_c     = (size_t)n_pad16 * (size_t)candidate_m_gpu * sizeof(float);
    if (need_b_qs > rt.buf_b_qs.bytes || need_b_d > rt.buf_b_d.bytes || need_c > rt.buf_c.bytes) {
        return 0;
    }

    const int64_t cg_start = (n_groups16 * ith) / nth;
    const int64_t cg_end   = (n_groups16 * (ith + 1)) / nth;
    pack_B_from_q8_0x4(wdata_ptr, nbw1, n, k,
                       (int8_t*)rt.buf_b_qs.cpu, (float*)rt.buf_b_d.cpu,
                       cg_start, cg_end);
    ggml_barrier(params->threadpool);

    if (ith == 0) {
        uint64_t fau[9] = {
            0ULL,
            0ULL,
            rt.buf_c.gva,
            rt.buf_b_d.gva,
            rt.buf_b_qs.gva,
            we->a_d_gva,
            we->a_qs_gva,
            (uint64_t)(uint32_t)(candidate_m_gpu / 4) | ((uint64_t)(uint32_t)k << 32),
            0x000002000000000FULL
        };
        mali_raw_graph_reset(&rt.graph);
        if (mali_raw_graph_push_2d(&rt.graph, &rt.krn_q8_gemm,
                                   64U,
                                   (uint32_t)(candidate_m_gpu / 16),
                                   (uint32_t)n_groups16,
                                   fau, VALHALL_Q8_0_GEMM_FAU_COUNT) == 0 &&
            mali_raw_graph_submit_async(&rt.graph) == 0) {
            rt.active_m_gpu  = candidate_m_gpu;
            rt.gpu_in_flight = true;
            rt.gpu_dispatches++;
            rt.gpu_rows_total += (uint64_t)candidate_m_gpu;
        }
    }
    ggml_barrier(params->threadpool);
    return rt.active_m_gpu;
#else
    (void)params; (void)repacked_src0; (void)wdata_ptr; (void)nbw1; (void)m; (void)n; (void)k;
    return 0;
#endif
}

static inline void repack_finish_q8_0_4x4(const struct ggml_compute_params* params,
                                          int64_t m_gpu, int64_t n,
                                          float* C, int64_t ldc) {
#if defined(__linux__)
    if (m_gpu <= 0) return;
    if (params->ith == 0) {
        HeteroRuntime& rt = runtime();
        if (mali_raw_graph_wait(&rt.graph) == 0) {
            const float* c_gpu = (const float*)rt.buf_c.cpu;
            for (int64_t jj = 0; jj < n; ++jj) {
                copy_f32_neon(C + jj * ldc, c_gpu + jj * m_gpu, m_gpu);
            }
        }
        rt.gpu_in_flight = false;
    }
    ggml_barrier(params->threadpool);
#else
    (void)params; (void)m_gpu; (void)n; (void)C; (void)ldc;
#endif
}

} // namespace mgpu_hetero

#endif /* __aarch64__ && __ARM_FEATURE_DOTPROD */
#endif /* MGPU_LLAMA_HETERO_H */
