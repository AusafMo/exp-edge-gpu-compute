#ifndef MGPU_FLASH_MOE_H
#define MGPU_FLASH_MOE_H

/*
 * mgpu_flash_moe.h — Zero-Thrash UFS Flash Streamer & RAM-Budgeted LFU-Clock
 *                    Expert Page-Cache Manager for Oversized MoE LLMs (> RAM)
 *
 * Compatible with both C11 (`ggml-cpu.c`) and C++17 (`llama-mmap.cpp`).
 *
 * Fixes three critical OS/VM bottlenecks in upstream `llama.cpp` when running
 * Mixture-of-Experts GGUF models larger than available mobile RAM (e.g.
 * `OLMoE-1B-7B-Q4_K_M` = 4.02 GB on a 6 GB phone with 3.45 GB `MemAvailable`):
 *
 *   1. Re-enables Intra-Expert Kernel Readahead (`llama-mmap.cpp`):
 *      Upstream sets `POSIX_MADV_RANDOM` on `lazy_ranges`, forcing every ~1.15 MB
 *      contiguous expert slice to fault one 4 KB page at a time inside `vec_dot`.
 *      We use `POSIX_MADV_NORMAL` when `mgpu_flash_moe_enabled()` is true.
 *
 *   2. Multi-Expert Queued UFS Burst Prefetch (`ggml_compute_forward_mul_mat_id`):
 *      Issues parallel `POSIX_MADV_WILLNEED` across worker threads ONLY for
 *      non-resident active experts before `vec_dot`, saturating UFS 2.1 multi-queue
 *      read bandwidth (~450-490 MB/s) while skipping syscalls for cached hot experts.
 *
 *   3. RAM-Budgeted LFU-Clock Cold-Expert Eviction (`MADV_DONTNEED`):
 *      Maintains an explicit expert page-cache RAM budget derived from `/proc/meminfo`
 *      (`MemAvailable - 850 MiB`, or `MGPU_MOE_BUDGET_MB`), evicting low-frequency
 *      cold experts via `MADV_DONTNEED` before `kswapd0`, `zram`, or Android `lmkd`
 *      can thrash dense attention weights or OOM-kill the process.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__unix__) || defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MGPU_MOE_TABLE_BITS 13U
#define MGPU_MOE_TABLE_SIZE (1U << MGPU_MOE_TABLE_BITS) /* 8192 expert slice slots */
#define MGPU_MOE_TABLE_MASK (MGPU_MOE_TABLE_SIZE - 1U)
#define MGPU_MOE_MAX_ACTIVE 64U

typedef struct mgpu_moe_slot {
    uintptr_t tensor_base;
    int32_t   expert_id;
    uint16_t  hits;
    uint8_t   used;
    uint8_t   resident;
    uint8_t   clock_ref;
    uint8_t   pinned_step;
    uintptr_t prefetch_addr;
    size_t    prefetch_len;
    uintptr_t evict_addr;
    size_t    evict_len;
} mgpu_moe_slot_t;

typedef struct mgpu_moe_miss {
    uintptr_t addr;
    size_t    len;
} mgpu_moe_miss_t;

typedef struct mgpu_flash_moe_state {
    int             initialized;
    int             enabled;
    int             print_stats;
    size_t          page_size;
    size_t          budget_bytes;
    size_t          resident_bytes;
    uint32_t        clock_hand;
    uint32_t        num_misses;
    mgpu_moe_miss_t misses[MGPU_MOE_MAX_ACTIVE];

    uint64_t        stat_hits;
    uint64_t        stat_prefetches;
    uint64_t        stat_evictions;
    uint64_t        stat_bytes_prefetched;
    uint64_t        stat_bytes_evicted;

    mgpu_moe_slot_t slots[MGPU_MOE_TABLE_SIZE];
} mgpu_flash_moe_state_t;

static inline size_t mgpu_read_mem_available_bytes(void) {
#if defined(__linux__)
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[128];
    unsigned long long kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            sscanf(line + 13, "%llu", &kb);
            break;
        }
    }
    fclose(f);
    return (size_t)(kb * 1024ULL);
#else
    return 2048ULL << 20;
#endif
}

static inline mgpu_flash_moe_state_t* mgpu_flash_moe_ctx(void);

static inline void mgpu_flash_moe_atexit(void) {
    mgpu_flash_moe_state_t* st = mgpu_flash_moe_ctx();
    if (!st->print_stats) return;
    size_t avail_now = mgpu_read_mem_available_bytes();
    fprintf(stderr,
            "\n[mgpu-flash-moe] budget=%.1f MiB | resident=%.1f MiB | MemAvailable=%.1f MiB\n"
            "                 cache_hits=%llu | flash_prefetches=%llu (%.1f MiB) | evictions=%llu (%.1f MiB)\n",
            (double)st->budget_bytes / (1024.0 * 1024.0),
            (double)st->resident_bytes / (1024.0 * 1024.0),
            (double)avail_now / (1024.0 * 1024.0),
            (unsigned long long)st->stat_hits,
            (unsigned long long)st->stat_prefetches,
            (double)st->stat_bytes_prefetched / (1024.0 * 1024.0),
            (unsigned long long)st->stat_evictions,
            (double)st->stat_bytes_evicted / (1024.0 * 1024.0));
}

static inline mgpu_flash_moe_state_t* mgpu_flash_moe_ctx(void) {
    static mgpu_flash_moe_state_t st;
    if (!st.initialized) {
        memset(&st, 0, sizeof(st));
        st.initialized = 1;
        st.enabled     = 1;

        const char* env_en = getenv("MGPU_FLASH_MOE");
        if (env_en && env_en[0] != '\0') {
            st.enabled = (atoi(env_en) != 0) ? 1 : 0;
        }
        const char* env_stats = getenv("MGPU_STATS");
        st.print_stats = (env_stats && atoi(env_stats) != 0) ? 1 : 0;

#if defined(__unix__) || defined(__linux__) || defined(__APPLE__)
        long ps = sysconf(_SC_PAGESIZE);
        st.page_size = (ps > 0) ? (size_t)ps : 4096U;
#else
        st.page_size = 4096U;
#endif

        const char* env_b = getenv("MGPU_MOE_BUDGET_MB");
        if (env_b && atoi(env_b) > 0) {
            st.budget_bytes = (size_t)atoi(env_b) * 1024ULL * 1024ULL;
        } else {
            /* Reserve 950 MiB headroom above Android kswapd/zram/lmkd low-memory watermark */
            size_t avail = mgpu_read_mem_available_bytes();
            size_t reserve = 950ULL << 20;
            if (avail > reserve + (384ULL << 20)) {
                st.budget_bytes = avail - reserve;
            } else {
                st.budget_bytes = 512ULL << 20;
            }
            if (st.budget_bytes > (2050ULL << 20)) {
                st.budget_bytes = 2050ULL << 20;
            }
        }

        if (st.print_stats) {
            atexit(mgpu_flash_moe_atexit);
        }
    }
    return &st;
}

/* Does not initialize budget early (so MemAvailable is sampled post-dense-load) */
static inline int mgpu_flash_moe_enabled(void) {
    const char* env_en = getenv("MGPU_FLASH_MOE");
    if (env_en && env_en[0] != '\0') {
        return (atoi(env_en) != 0) ? 1 : 0;
    }
    return 1;
}

static inline mgpu_moe_slot_t* mgpu_flash_moe_lookup(mgpu_flash_moe_state_t* st,
                                                     uintptr_t tensor_base,
                                                     int32_t expert_id,
                                                     size_t expert_stride) {
    uint64_t h = ((uint64_t)tensor_base >> 6) ^ ((uint64_t)(uint32_t)expert_id * 0x9e3779b97f4a7c15ULL);
    uint32_t idx = (uint32_t)((h ^ (h >> 27)) & MGPU_MOE_TABLE_MASK);

    for (uint32_t probe = 0; probe < MGPU_MOE_TABLE_SIZE; ++probe) {
        mgpu_moe_slot_t* s = &st->slots[idx];
        if (!s->used) {
            const size_t ps = st->page_size;
            const uintptr_t raw_beg = tensor_base + (uintptr_t)expert_id * expert_stride;
            const uintptr_t raw_end = raw_beg + expert_stride;

            /* Outer page-aligned range for WILLNEED prefetch */
            const uintptr_t pf_beg = raw_beg & ~(uintptr_t)(ps - 1U);
            const uintptr_t pf_end = (raw_end + ps - 1U) & ~(uintptr_t)(ps - 1U);

            /* Inner page-aligned range for DONTNEED eviction (never drops shared boundary pages) */
            const uintptr_t ev_beg = (raw_beg + ps - 1U) & ~(uintptr_t)(ps - 1U);
            const uintptr_t ev_end = raw_end & ~(uintptr_t)(ps - 1U);

            s->tensor_base   = tensor_base;
            s->expert_id     = expert_id;
            s->hits          = 0;
            s->used          = 1;
            s->resident      = 0;
            s->clock_ref     = 0;
            s->pinned_step   = 0;
            s->prefetch_addr = pf_beg;
            s->prefetch_len  = (pf_end > pf_beg) ? (size_t)(pf_end - pf_beg) : 0U;
            s->evict_addr    = ev_beg;
            s->evict_len     = (ev_end > ev_beg) ? (size_t)(ev_end - ev_beg) : 0U;
            return s;
        }
        if (s->tensor_base == tensor_base && s->expert_id == expert_id) {
            return s;
        }
        idx = (idx + 1U) & MGPU_MOE_TABLE_MASK;
    }
    return NULL;
}

/*
 * Called on `ith == 0` in `ggml_compute_forward_mul_mat_id` right after `matrix_row_counts`
 * is computed and BEFORE `ggml_barrier(params->threadpool)`.
 *
 * Refresh dynamic budget against live `/proc/meminfo` every 64 misses so external OS
 * fluctuations are respected, evict cold low-hit experts via `MADV_DONTNEED` if over
 * budget, and queue non-resident active experts for parallel UFS burst prefetch.
 */
static inline void mgpu_flash_moe_prepare_step(const void* tensor_data,
                                               size_t nb02,
                                               int n_as,
                                               const int64_t* matrix_row_counts) {
    mgpu_flash_moe_state_t* st = mgpu_flash_moe_ctx();
    st->num_misses = 0;
    if (!st->enabled || nb02 < 32768U || !tensor_data || !matrix_row_counts) {
        return;
    }

    const uintptr_t base = (uintptr_t)tensor_data;
    mgpu_moe_slot_t* active_slots[MGPU_MOE_MAX_ACTIVE];
    uint32_t n_active = 0;
    size_t   miss_bytes_needed = 0;

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        if (matrix_row_counts[cur_a] <= 0) continue;
        mgpu_moe_slot_t* s = mgpu_flash_moe_lookup(st, base, cur_a, nb02);
        if (!s) continue;
        s->pinned_step = 1;
        if (n_active < MGPU_MOE_MAX_ACTIVE) {
            active_slots[n_active++] = s;
        }
        if (s->hits < 65530U) s->hits++;
        s->clock_ref = 1;

        if (s->resident) {
            st->stat_hits++;
        } else {
            miss_bytes_needed += s->evict_len;
            if (st->num_misses < MGPU_MOE_MAX_ACTIVE && s->prefetch_len > 0) {
                st->misses[st->num_misses].addr = s->prefetch_addr;
                st->misses[st->num_misses].len  = s->prefetch_len;
                st->num_misses++;
            }
        }
    }

#if defined(__linux__)
    /* Guard against unexpected system RAM pressure via periodic lightweight check */
    if (miss_bytes_needed > 0 && (st->stat_prefetches & 63ULL) == 0ULL) {
        size_t avail = mgpu_read_mem_available_bytes();
        const size_t floor_bytes = 750ULL << 20;
        if (avail > 0 && avail < floor_bytes && st->resident_bytes > (256ULL << 20)) {
            size_t shrink = floor_bytes - avail;
            if (shrink < st->resident_bytes / 2) {
                st->budget_bytes = st->resident_bytes - shrink;
            }
        }
    }

    /* Frequency-Weighted Clock (LFU-Clock) eviction of cold file-backed expert slices */
    if (miss_bytes_needed > 0 && st->resident_bytes + miss_bytes_needed > st->budget_bytes) {
        uint32_t scanned = 0;
        const uint32_t max_scan = MGPU_MOE_TABLE_SIZE * 3U;
        while (st->resident_bytes + miss_bytes_needed > st->budget_bytes && scanned < max_scan) {
            mgpu_moe_slot_t* cand = &st->slots[st->clock_hand];
            st->clock_hand = (st->clock_hand + 1U) & MGPU_MOE_TABLE_MASK;
            scanned++;

            if (!cand->used || !cand->resident || cand->pinned_step) {
                continue;
            }
            if (cand->clock_ref) {
                cand->clock_ref = 0;
                /* Give high-frequency hot experts (>= 4 hits) a second chance + age counter */
                if (cand->hits >= 4U) {
                    cand->hits >>= 1;
                    continue;
                }
                if (scanned < MGPU_MOE_TABLE_SIZE) {
                    continue;
                }
            }

            if (cand->evict_len > 0) {
                (void)madvise((void*)cand->evict_addr, cand->evict_len, MADV_DONTNEED);
                if (st->resident_bytes >= cand->evict_len) {
                    st->resident_bytes -= cand->evict_len;
                } else {
                    st->resident_bytes = 0;
                }
                st->stat_evictions++;
                st->stat_bytes_evicted += cand->evict_len;
            }
            cand->resident = 0;
        }
    }
#endif

    for (uint32_t i = 0; i < n_active; ++i) {
        mgpu_moe_slot_t* s = active_slots[i];
        if (!s->resident) {
            s->resident = 1;
            st->resident_bytes += s->evict_len;
            st->stat_prefetches++;
            st->stat_bytes_prefetched += s->prefetch_len;
        }
        s->pinned_step = 0;
    }
}

/*
 * Called by ALL `nth` worker threads immediately after `ggml_barrier(params->threadpool)`
 * in `ggml_compute_forward_mul_mat_id` to submit parallel `POSIX_MADV_WILLNEED` I/O
 * requests into the UFS 2.1 multi-queue block layer before computing expert 0.
 */
static inline void mgpu_flash_moe_prefetch_parallel(int ith, int nth) {
#if defined(__unix__) || defined(__linux__) || defined(__APPLE__)
    const mgpu_flash_moe_state_t* st = mgpu_flash_moe_ctx();
    const uint32_t nm = st->num_misses;
    if (nm == 0) return;
    for (uint32_t i = (uint32_t)ith; i < nm; i += (uint32_t)nth) {
        (void)posix_madvise((void*)st->misses[i].addr, st->misses[i].len, POSIX_MADV_WILLNEED);
    }
#else
    (void)ith; (void)nth;
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* MGPU_FLASH_MOE_H */
