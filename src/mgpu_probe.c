/*
 * mgpu_probe.c — Bare-Metal Silicon, Driver & Roofline Prober for ARM64 Android
 *
 * Targets Realme 8i (MediaTek Helio G96 MT6781 + ARM Mali-G57 MC2 Valhall v9)
 * on stock unrooted Android 13. Zero external headers or SDK dependencies.
 *
 * Probes 4 hardware/driver layers in one <50 KB native binary:
 *   [1] ARMv8.2-A CPU Silicon (CTR_EL0 asm, AT_HWCAP, NEON SDOT GOPS, LPDDR4X GB/s)
 *   [2] Direct /dev/mali0 (`mali_kbase`) Kernel UAPI + SAME_VA Zero-Copy MMU Ceiling
 *   [3] Stock OEM Vulkan Compute (`libvulkan.so`) Subgroup/Buffer/Extension Limits
 *   [4] Stock OEM OpenCL + Android SPHAL Namespace Bypass (`libGLES_mali.so`)
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "mgpu_mali_kbase.h"
#include "mgpu_vk_abi.h"
#include "mgpu_cl_abi.h"

/* High-resolution monotonic clock in nanoseconds */
static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int read_sysfs_long(const char* path, long* out) {
    FILE* f = fopen(path, "r");
    if (!f) return -1;
    int ok = (fscanf(f, "%ld", out) == 1) ? 0 : -1;
    fclose(f);
    return ok;
}

/* ==========================================================================
 * [1] ARM64 CPU Silicon & LPDDR4X / NEON SDOT Roofline Micro-Benchmarks
 * ========================================================================== */
#ifndef HWCAP_ASIMD
#define HWCAP_ASIMD    (1UL << 1)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP  (1UL << 10)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP  (1UL << 20)
#endif
#ifndef HWCAP_SVE
#define HWCAP_SVE      (1UL << 22)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM    (1UL << 13)
#endif

static void probe_cpu_and_memory_roofline(void) {
    printf("======================================================================\n");
    printf("[1] ARM64 SoC & LPDDR4X MEMORY / NEON SDOT ROOFLINE\n");
    printf("======================================================================\n");

    unsigned long hwcap  = getauxval(AT_HWCAP);
    unsigned long hwcap2 = getauxval(AT_HWCAP2);

#if defined(__aarch64__)
    uint64_t ctr_el0 = 0;
    uint64_t cntfrq  = 0;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr_el0));
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(cntfrq));
    uint32_t dline_bytes = 4U << ((ctr_el0 >> 16) & 0xFU);
    uint32_t iline_bytes = 4U << (ctr_el0 & 0xFU);
    printf("  Arch Timer Freq : %.2f MHz | Cache Line: D=%u B, I=%u B (CTR_EL0=0x%llx)\n",
           (double)cntfrq / 1e6, dline_bytes, iline_bytes, (unsigned long long)ctr_el0);
#endif

    printf("  ISA Extensions  : NEON=%s | FP16=%s | DOTPROD(SDOT)=%s | I8MM=%s | SVE=%s\n",
           (hwcap & HWCAP_ASIMD)   ? "YES" : "no",
           (hwcap & HWCAP_ASIMDHP) ? "YES" : "no",
           (hwcap & HWCAP_ASIMDDP) ? "YES" : "no",
           (hwcap2 & HWCAP2_I8MM)  ? "YES" : "no",
           (hwcap & HWCAP_SVE)     ? "YES" : "no");

    /* Topology & max frequencies across cores */
    printf("  Core Topology   :");
    for (int cpu = 0; cpu < 16; ++cpu) {
        char path[128];
        long khz = 0;
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
        if (read_sysfs_long(path, &khz) == 0) {
            printf(" cpu%d=%.2fGHz", cpu, (double)khz / 1e6);
        }
    }
    printf("\n");

    /* Micro-benchmark A: Single-core LPDDR4X streaming read bandwidth (64 MB) */
    const size_t buf_bytes = 64ULL * 1024ULL * 1024ULL;
    uint8_t* buf = NULL;
    if (posix_memalign((void**)&buf, 4096, buf_bytes) == 0 && buf != NULL) {
        memset(buf, 0x5A, buf_bytes);

        const int passes = 8;
        uint64_t t0 = now_ns();
#if defined(__aarch64__)
        uint64_t acc0 = 0, acc1 = 0;
        for (int p = 0; p < passes; ++p) {
            const uint8_t* ptr = buf;
            const uint8_t* end = buf + buf_bytes;
            __asm__ volatile(
                "eor v0.16b, v0.16b, v0.16b\n\t"
                "eor v1.16b, v1.16b, v1.16b\n\t"
                "1:\n\t"
                "ldp q2, q3, [%[ptr]], #32\n\t"
                "ldp q4, q5, [%[ptr]], #32\n\t"
                "ldp q6, q7, [%[ptr]], #32\n\t"
                "ldp q16, q17, [%[ptr]], #32\n\t"
                "add v0.4s, v0.4s, v2.4s\n\t"
                "add v1.4s, v1.4s, v6.4s\n\t"
                "cmp %[ptr], %[end]\n\t"
                "b.lo 1b\n\t"
                "umov %w[a0], v0.s[0]\n\t"
                "umov %w[a1], v1.s[0]\n\t"
                : [ptr] "+r"(ptr), [a0] "=r"(acc0), [a1] "=r"(acc1)
                : [end] "r"(end)
                : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "cc", "memory");
        }
        volatile uint64_t sink = acc0 ^ acc1;
        (void)sink;
#endif
        uint64_t dt = now_ns() - t0;
        double gb_s = ((double)buf_bytes * (double)passes) / (double)dt; /* bytes/ns == GB/s */
        printf("  1-Core DRAM Read: %.2f GB/s (64 MB x %d streaming NEON ldp)\n", gb_s, passes);
        free(buf);
    }

#if defined(__aarch64__)
    /* Micro-benchmark B: Peak 1-Core ARMv8.2 SDOT (INT8 Dot-Product) GOPS */
    if (hwcap & HWCAP_ASIMDDP) {
        const uint64_t iters = 25000000ULL;
        /* 16 independent SDOT.4S per loop iteration * 16 MACs (32 INT8 ops) per SDOT = 512 INT8 OPS/iter */
        uint64_t t0 = now_ns();
        uint64_t count = iters;
        uint32_t out_sink = 0;
        __asm__ volatile(
            "movi v16.16b, #3\n\t"
            "movi v17.16b, #5\n\t"
            "eor v0.16b, v0.16b, v0.16b\n\t"
            "eor v1.16b, v1.16b, v1.16b\n\t"
            "eor v2.16b, v2.16b, v2.16b\n\t"
            "eor v3.16b, v3.16b, v3.16b\n\t"
            "eor v4.16b, v4.16b, v4.16b\n\t"
            "eor v5.16b, v5.16b, v5.16b\n\t"
            "eor v6.16b, v6.16b, v6.16b\n\t"
            "eor v7.16b, v7.16b, v7.16b\n\t"
            "1:\n\t"
            ".inst 0x4e919600\n\t" /* sdot v0.4s, v16.16b, v17.16b */
            ".inst 0x4e919601\n\t" /* sdot v1.4s, v16.16b, v17.16b */
            ".inst 0x4e919602\n\t" /* sdot v2.4s, v16.16b, v17.16b */
            ".inst 0x4e919603\n\t" /* sdot v3.4s, v16.16b, v17.16b */
            ".inst 0x4e919604\n\t" /* sdot v4.4s, v16.16b, v17.16b */
            ".inst 0x4e919605\n\t" /* sdot v5.4s, v16.16b, v17.16b */
            ".inst 0x4e919606\n\t" /* sdot v6.4s, v16.16b, v17.16b */
            ".inst 0x4e919607\n\t" /* sdot v7.4s, v16.16b, v17.16b */
            ".inst 0x4e919600\n\t"
            ".inst 0x4e919601\n\t"
            ".inst 0x4e919602\n\t"
            ".inst 0x4e919603\n\t"
            ".inst 0x4e919604\n\t"
            ".inst 0x4e919605\n\t"
            ".inst 0x4e919606\n\t"
            ".inst 0x4e919607\n\t"
            "subs %[cnt], %[cnt], #1\n\t"
            "b.ne 1b\n\t"
            "add v0.4s, v0.4s, v1.4s\n\t"
            "umov %w[out], v0.s[0]\n\t"
            : [cnt] "+r"(count), [out] "=r"(out_sink)
            :
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "cc");
        uint64_t dt = now_ns() - t0;
        double gops = ((double)iters * 512.0) / (double)dt;
        printf("  1-Core INT8 SDOT: %.2f GOPS (raw Cortex-A76 inline asm ceiling, sink=%u)\n",
               gops, out_sink);
    }
#endif
}

/* ==========================================================================
 * [2] Direct Bare-Metal /dev/mali0 (`mali_kbase`) Kernel UAPI Probe
 * ========================================================================== */
static const char* mali_product_name(uint64_t pid) {
    switch (pid) {
        case 0x6000: case 0x6001: return "Mali-G71 (Bifrost)";
        case 0x7093: return "Mali-G31 (Bifrost)";
        case 0x7212: return "Mali-G52 (Bifrost)";
        case 0x7402: return "Mali-G76 (Bifrost)";
        case 0x9091: case 0x9093: return "Mali-G57 (Valhall v9 JM)";
        case 0x9080: return "Mali-G77 (Valhall v9 JM)";
        case 0x9202: case 0x9204: return "Mali-G68/G78 (Valhall v9 JM)";
        case 0xa862: return "Mali-G610 (Valhall v10 CSF)";
        default: return "ARM Mali GPU";
    }
}

static void probe_mali_kbase_direct(void) {
    printf("\n======================================================================\n");
    printf("[2] BARE-METAL /dev/mali0 (`mali_kbase`) KERNEL UAPI & MMU PROBE\n");
    printf("======================================================================\n");

    uint64_t t_open0 = now_ns();
    int fd = open("/dev/mali0", O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        printf("  [ERROR] open(/dev/mali0) failed: %s (errno=%d)\n", strerror(errno), errno);
        return;
    }

    struct kbase_ioctl_version_check ver = { .major = 11, .minor = 38 };
    int is_csf = 0;
    if (ioctl(fd, KBASE_IOCTL_VERSION_CHECK, &ver) < 0) {
        ver.major = 0; ver.minor = 0;
        if (ioctl(fd, KBASE_IOCTL_VERSION_CHECK, &ver) < 0) {
            if (ioctl(fd, KBASE_IOCTL_VERSION_CHECK_CSF, &ver) == 0) {
                is_csf = 1;
            } else {
                printf("  [ERROR] KBASE_IOCTL_VERSION_CHECK failed: %s\n", strerror(errno));
                close(fd);
                return;
            }
        }
    }

    struct kbase_ioctl_set_flags flags = { .create_flags = 0 };
    int flags_rc = ioctl(fd, KBASE_IOCTL_SET_FLAGS, &flags);

    long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) page_sz = 4096;

    void* tracking_page = mmap(NULL, (size_t)page_sz, PROT_NONE,
                               MAP_SHARED, fd, (off_t)BASE_MEM_MAP_TRACKING_HANDLE);
    uint64_t init_us = (now_ns() - t_open0) / 1000ULL;

    printf("  /dev/mali0 Init : SUCCESS in %llu us (0 userspace blobs loaded!)\n",
           (unsigned long long)init_us);
    printf("  kbase UAPI Ver  : %u.%u (%s Frontend) | SET_FLAGS rc=%d | TrackingVMA=%s\n",
           ver.major, ver.minor,
           is_csf ? "CSF Command-Stream" : "JM Job-Manager",
           flags_rc,
           (tracking_page != MAP_FAILED) ? "OK" : "FAILED");

    /* Query self-describing TLV GPU property table */
    struct kbase_ioctl_get_gpuprops gp = { .buffer = 0, .size = 0, .flags = 0 };
    int prop_bytes = ioctl(fd, KBASE_IOCTL_GET_GPUPROPS, &gp);
    if (prop_bytes > 0) {
        uint8_t* pbuf = (uint8_t*)calloc(1, (size_t)prop_bytes);
        gp.buffer = (uint64_t)(uintptr_t)pbuf;
        gp.size   = (uint32_t)prop_bytes;
        if (ioctl(fd, KBASE_IOCTL_GET_GPUPROPS, &gp) >= 0) {
            uint64_t product_id = 0, major_rev = 0, minor_rev = 0, raw_gpu_id = 0;
            uint64_t shader_mask = 0, l2_log2 = 0, l2_line_log2 = 0, l2_slices = 0;
            uint64_t max_threads = 0, max_wg = 0, max_barrier = 0, max_regs = 0;
            uint64_t js_present = 0, mmu_feat = 0, freq_khz_max = 0;

            size_t off = 0;
            int prop_count = 0;
            while (off + 4 <= (size_t)prop_bytes) {
                uint32_t tag = 0;
                memcpy(&tag, pbuf + off, 4);
                off += 4;
                uint32_t prop_id = tag >> 2;
                size_t   vsize   = (size_t)1U << (tag & 3U);
                if (off + vsize > (size_t)prop_bytes) break;

                uint64_t val = 0;
                memcpy(&val, pbuf + off, vsize);
                off += vsize;
                prop_count++;

                switch (prop_id) {
                    case KBASE_GPUPROP_PRODUCT_ID:       product_id   = val; break;
                    case KBASE_GPUPROP_MAJOR_REVISION:   major_rev    = val; break;
                    case KBASE_GPUPROP_MINOR_REVISION:   minor_rev    = val; break;
                    case KBASE_GPUPROP_GPU_FREQ_KHZ_MAX: freq_khz_max = val; break;
                    case KBASE_GPUPROP_L2_LOG2_LINE_SIZE:  l2_line_log2 = val; break;
                    case KBASE_GPUPROP_L2_LOG2_CACHE_SIZE: l2_log2      = val; break;
                    case KBASE_GPUPROP_L2_NUM_L2_SLICES:   l2_slices    = val; break;
                    case KBASE_GPUPROP_MAX_THREADS:        max_threads  = val; break;
                    case KBASE_GPUPROP_MAX_WORKGROUP_SIZE: max_wg       = val; break;
                    case KBASE_GPUPROP_MAX_BARRIER_SIZE:   max_barrier  = val; break;
                    case KBASE_GPUPROP_MAX_REGISTERS:      max_regs     = val; break;
                    case KBASE_GPUPROP_RAW_SHADER_PRESENT: shader_mask  = val; break;
                    case KBASE_GPUPROP_RAW_GPU_ID:         raw_gpu_id   = val; break;
                    case KBASE_GPUPROP_RAW_MMU_FEATURES:   mmu_feat     = val; break;
                    case KBASE_GPUPROP_RAW_JS_PRESENT:     js_present   = val; break;
                    default: break;
                }
            }

            int core_count = __builtin_popcountll(shader_mask);
            printf("  Silicon ID      : 0x%04llx -> %s MC%d (r%llup%llu, RAW_GPU_ID=0x%llx)\n",
                   (unsigned long long)product_id, mali_product_name(product_id), core_count,
                   (unsigned long long)major_rev, (unsigned long long)minor_rev,
                   (unsigned long long)raw_gpu_id);
            printf("  Shader Cores    : %d active (mask=0x%llx) | Job Slots mask=0x%llx | %d TLV props\n",
                   core_count, (unsigned long long)shader_mask,
                   (unsigned long long)js_present, prop_count);
            printf("  L2 Cache        : %llu KB (%llu slice(s), %llu-byte cache lines)\n",
                   l2_log2 ? ((1ULL << l2_log2) / 1024ULL) : 0ULL,
                   (unsigned long long)l2_slices,
                   l2_line_log2 ? (1ULL << l2_line_log2) : 0ULL);
            printf("  Thread Limits   : MaxThreads=%llu | MaxWorkgroup=%llu | MaxBarrier=%llu | MaxRegs=%llu\n",
                   (unsigned long long)max_threads, (unsigned long long)max_wg,
                   (unsigned long long)max_barrier, (unsigned long long)max_regs);
            printf("  MMU & Freq      : VA_BITS=%llu, PA_BITS=%llu | Kernel Reported MaxFreq=%llu MHz\n",
                   (unsigned long long)(mmu_feat & 0xFFULL),
                   (unsigned long long)((mmu_feat >> 8) & 0xFFULL),
                   (unsigned long long)(freq_khz_max / 1000ULL));
        }
        free(pbuf);
    }

    /* Test Bare-Metal Zero-Copy Unified Memory (BASE_MEM_SAME_VA) & Max Allocation Ceiling */
    if (tracking_page != MAP_FAILED) {
        const size_t test_mb_list[] = { 16, 256, 512, 1024, 1536, 2048, 2560, 3072 };
        size_t max_ok_mb = 0;
        uint64_t alloc_16mb_us = 0;

        for (size_t i = 0; i < sizeof(test_mb_list) / sizeof(test_mb_list[0]); ++i) {
            size_t mb = test_mb_list[i];
            uint64_t pages = (mb * 1024ULL * 1024ULL) / (uint64_t)page_sz;
            union kbase_ioctl_mem_alloc alloc_req;
            memset(&alloc_req, 0, sizeof(alloc_req));
            alloc_req.in.va_pages = pages;
            if (mb <= 16) {
                /* Eager physical + GPU MMU zero-copy shared page commit */
                alloc_req.in.commit_pages = pages;
                alloc_req.in.extent       = 0;
                alloc_req.in.flags        = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
                                            BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
                                            BASE_MEM_CACHED_CPU;
            } else {
                /* Demand-paged GPU page-fault growable zero-copy region */
                alloc_req.in.commit_pages = 16;
                alloc_req.in.extent       = 256;
                alloc_req.in.flags        = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
                                            BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
                                            BASE_MEM_GROW_ON_GPF | BASE_MEM_CACHED_CPU;
            }

            uint64_t ta0 = now_ns();
            if (ioctl(fd, KBASE_IOCTL_MEM_ALLOC, &alloc_req) == 0) {
                /* On SAME_VA, mmap returns the unified CPU+GPU virtual address! */
                void* ptr = mmap(NULL, pages * (uint64_t)page_sz, PROT_READ | PROT_WRITE,
                                 MAP_SHARED, fd, (off_t)alloc_req.out.gpu_va);
                uint64_t dt_us = (now_ns() - ta0) / 1000ULL;
                if (ptr != MAP_FAILED) {
                    if (mb == 16) {
                        alloc_16mb_us = dt_us;
                        /* Touch first & last pages to verify real CPU<->GPU shared physical page backing */
                        volatile uint32_t* words = (volatile uint32_t*)ptr;
                        words[0] = 0xCAFEBABEU;
                        words[(pages * (uint64_t)page_sz) / 4ULL - 1ULL] = 0xDEADBEEFU;
                    }
                    max_ok_mb = mb;
                    munmap(ptr, pages * (uint64_t)page_sz);
                    struct kbase_ioctl_mem_free mf = { .gpu_addr = alloc_req.out.gpu_va };
                    ioctl(fd, KBASE_IOCTL_MEM_FREE, &mf);
                } else {
                    struct kbase_ioctl_mem_free mf = { .gpu_addr = alloc_req.out.gpu_va };
                    ioctl(fd, KBASE_IOCTL_MEM_FREE, &mf);
                    printf("  [DEBUG] mmap failed at %zu MB (gpu_va=0x%llx): %s\n",
                           mb, (unsigned long long)alloc_req.out.gpu_va, strerror(errno));
                    break;
                }
            } else {
                printf("  [DEBUG] MEM_ALLOC failed at %zu MB: %s (errno=%d)\n",
                       mb, strerror(errno), errno);
                break;
            }
        }
        printf("  SAME_VA ZeroCopy: 16 MB unified CPU==GPU mmap in %llu us | Max Unified VA Probe >= %zu MB\n",
               (unsigned long long)alloc_16mb_us, max_ok_mb);

        munmap(tracking_page, (size_t)page_sz);
    }

    close(fd);
}

/* ==========================================================================
 * [3] Stock OEM Vulkan Compute (`libvulkan.so`) Probe
 * ========================================================================== */
static void probe_vulkan_compute(void) {
    printf("\n======================================================================\n");
    printf("[3] STOCK OEM VULKAN COMPUTE (`libvulkan.so`)\n");
    printf("======================================================================\n");

    uint64_t t0 = now_ns();
    void* libvk = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!libvk) {
        printf("  [WARN] dlopen(libvulkan.so) failed: %s\n", dlerror());
        return;
    }

    PFN_vkGetInstanceProcAddr gipa =
        (PFN_vkGetInstanceProcAddr)dlsym(libvk, "vkGetInstanceProcAddr");
    if (!gipa) {
        printf("  [ERROR] vkGetInstanceProcAddr missing\n");
        dlclose(libvk);
        return;
    }

    PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "mgpu-probe",
        .apiVersion = VK_MAKE_VERSION(1, 1, 0)
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app
    };
    VkInstance inst = NULL;
    if (!create_inst || create_inst(&ici, NULL, &inst) != VK_SUCCESS) {
        app.apiVersion = VK_MAKE_VERSION(1, 0, 0);
        if (!create_inst || create_inst(&ici, NULL, &inst) != VK_SUCCESS) {
            printf("  [ERROR] vkCreateInstance failed\n");
            dlclose(libvk);
            return;
        }
    }

    PFN_vkEnumeratePhysicalDevices enum_devs =
        (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties get_props =
        (PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
    PFN_vkGetPhysicalDeviceProperties2 get_props2 =
        (PFN_vkGetPhysicalDeviceProperties2)gipa(inst, "vkGetPhysicalDeviceProperties2");
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem =
        (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qf =
        (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    PFN_vkEnumerateDeviceExtensionProperties enum_ext =
        (PFN_vkEnumerateDeviceExtensionProperties)gipa(inst, "vkEnumerateDeviceExtensionProperties");
    PFN_vkDestroyInstance destroy_inst =
        (PFN_vkDestroyInstance)gipa(inst, "vkDestroyInstance");

    uint32_t dev_count = 0;
    VkPhysicalDevice devs[4];
    if (enum_devs && enum_devs(inst, &dev_count, NULL) == VK_SUCCESS && dev_count > 0) {
        if (dev_count > 4) dev_count = 4;
        enum_devs(inst, &dev_count, devs);
        uint64_t vk_init_us = (now_ns() - t0) / 1000ULL;

        VkPhysicalDevice pd = devs[0];
        VkPhysicalDeviceProperties props;
        memset(&props, 0, sizeof(props));
        get_props(pd, &props);

        uint32_t subgroup_sz = 0;
        if (get_props2) {
            VkPhysicalDeviceSubgroupProperties sg;
            memset(&sg, 0, sizeof(sg));
            sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 p2;
            memset(&p2, 0, sizeof(p2));
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &sg;
            get_props2(pd, &p2);
            subgroup_sz = sg.subgroupSize;
        }

        printf("  Vulkan Cold Init: %llu us (compare vs /dev/mali0 direct init!)\n",
               (unsigned long long)vk_init_us);
        printf("  Device Name     : %s (Vendor=0x%04x, Device=0x%04x)\n",
               props.deviceName, props.vendorID, props.deviceID);
        printf("  Vulkan API Ver  : %u.%u.%u | Driver Raw=0x%08x | Warp/Subgroup Size=%u\n",
               VK_VERSION_MAJOR(props.apiVersion),
               VK_VERSION_MINOR(props.apiVersion),
               VK_VERSION_PATCH(props.apiVersion),
               props.driverVersion, subgroup_sz);
        printf("  Compute Limits  : SharedMem=%u KB | MaxWGInvocations=%u | MaxWGSize=(%u,%u,%u)\n",
               props.limits.maxComputeSharedMemorySize / 1024U,
               props.limits.maxComputeWorkGroupInvocations,
               props.limits.maxComputeWorkGroupSize[0],
               props.limits.maxComputeWorkGroupSize[1],
               props.limits.maxComputeWorkGroupSize[2]);
        printf("  Buffer Limits   : MaxStorageBuffer=%u MB | MaxPushConst=%u B | Timestamp=%.2f ns/tick\n",
               props.limits.maxStorageBufferRange / (1024U * 1024U),
               props.limits.maxPushConstantsSize,
               props.limits.timestampPeriod);

        if (get_mem) {
            VkPhysicalDeviceMemoryProperties mp;
            get_mem(pd, &mp);
            for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
                printf("  Memory Heap[%u]  : %llu MB (flags=0x%x)\n",
                       h, (unsigned long long)(mp.memoryHeaps[h].size / (1024ULL * 1024ULL)),
                       mp.memoryHeaps[h].flags);
            }
        }

        if (get_qf) {
            uint32_t qf_count = 0;
            get_qf(pd, &qf_count, NULL);
            if (qf_count > 0 && qf_count <= 16) {
                VkQueueFamilyProperties qfs[16];
                get_qf(pd, &qf_count, qfs);
                for (uint32_t q = 0; q < qf_count; ++q) {
                    printf("  QueueFamily[%u]  : count=%u | GRAPHICS=%d COMPUTE=%d TRANSFER=%d | tsBits=%u\n",
                           q, qfs[q].queueCount,
                           (qfs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) ? 1 : 0,
                           (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT)  ? 1 : 0,
                           (qfs[q].queueFlags & VK_QUEUE_TRANSFER_BIT) ? 1 : 0,
                           qfs[q].timestampValidBits);
                }
            }
        }

        if (enum_ext) {
            uint32_t ext_count = 0;
            if (enum_ext(pd, NULL, &ext_count, NULL) == VK_SUCCESS && ext_count > 0) {
                VkExtensionProperties* exts =
                    (VkExtensionProperties*)calloc(ext_count, sizeof(VkExtensionProperties));
                if (exts && enum_ext(pd, NULL, &ext_count, exts) == VK_SUCCESS) {
                    const char* watch[] = {
                        "VK_KHR_shader_float16_int8",
                        "VK_KHR_16bit_storage",
                        "VK_KHR_8bit_storage",
                        "VK_KHR_shader_integer_dot_product",
                        "VK_KHR_cooperative_matrix",
                        "VK_KHR_buffer_device_address",
                        "VK_ANDROID_external_memory_android_hardware_buffer",
                        "VK_KHR_external_semaphore_fd",
                        "VK_EXT_global_priority",
                        "VK_ARM_shader_core_builtins"
                    };
                    printf("  Device Exts (%u):\n", ext_count);
                    for (size_t w = 0; w < sizeof(watch) / sizeof(watch[0]); ++w) {
                        int found = 0;
                        for (uint32_t e = 0; e < ext_count; ++e) {
                            if (strcmp(exts[e].extensionName, watch[w]) == 0) {
                                found = 1;
                                break;
                            }
                        }
                        printf("    %-52s : %s\n", watch[w], found ? "SUPPORTED" : "missing");
                    }
                }
                free(exts);
            }
        }
    }

    if (destroy_inst && inst) destroy_inst(inst, NULL);
    dlclose(libvk);
}

/* ==========================================================================
 * [4] Stock OEM OpenCL & Bionic SPHAL Vendor Namespace Bypass Probe
 * ========================================================================== */
static void* load_opencl_driver(const char** how_out) {
    const char* direct_candidates[] = {
        "libOpenCL.so",
        "/vendor/lib64/libOpenCL.so",
        "/vendor/lib64/egl/libGLES_mali.so",
        "/system/vendor/lib64/egl/libGLES_mali.so"
    };
    for (size_t i = 0; i < sizeof(direct_candidates) / sizeof(direct_candidates[0]); ++i) {
        void* h = dlopen(direct_candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (h && dlsym(h, "clGetPlatformIDs")) {
            *how_out = direct_candidates[i];
            return h;
        }
        if (h) dlclose(h);
    }

    /* Android 12/13+ SPHAL namespace loader via libvndksupport.so */
    void* vndk = dlopen("libvndksupport.so", RTLD_NOW | RTLD_LOCAL);
    if (vndk) {
        PFN_android_load_sphal_library load_sphal =
            (PFN_android_load_sphal_library)dlsym(vndk, "android_load_sphal_library");
        if (load_sphal) {
            const char* sphal_candidates[] = {
                "libOpenCL.so",
                "egl/libGLES_mali.so",
                "/vendor/lib64/egl/libGLES_mali.so"
            };
            for (size_t i = 0; i < sizeof(sphal_candidates) / sizeof(sphal_candidates[0]); ++i) {
                void* h = load_sphal(sphal_candidates[i], RTLD_NOW | RTLD_LOCAL);
                if (h && dlsym(h, "clGetPlatformIDs")) {
                    *how_out = "SPHAL:egl/libGLES_mali.so";
                    return h;
                }
            }
        }
    }
    *how_out = "NONE";
    return NULL;
}

static void probe_opencl_compute(void) {
    printf("\n======================================================================\n");
    printf("[4] STOCK OEM OPENCL & ANDROID SPHAL NAMESPACE PROBE\n");
    printf("======================================================================\n");

    uint64_t t0 = now_ns();
    const char* loaded_via = NULL;
    void* libcl = load_opencl_driver(&loaded_via);
    if (!libcl) {
        printf("  [INFO] OpenCL blocked or absent in current linker namespace (last err: %s)\n",
               dlerror());
        return;
    }

    PFN_clGetPlatformIDs  get_plats = (PFN_clGetPlatformIDs)dlsym(libcl, "clGetPlatformIDs");
    PFN_clGetPlatformInfo get_pinfo = (PFN_clGetPlatformInfo)dlsym(libcl, "clGetPlatformInfo");
    PFN_clGetDeviceIDs    get_devs  = (PFN_clGetDeviceIDs)dlsym(libcl, "clGetDeviceIDs");
    PFN_clGetDeviceInfo   get_dinfo = (PFN_clGetDeviceInfo)dlsym(libcl, "clGetDeviceInfo");

    cl_platform_id plat = NULL;
    cl_uint num_plats = 0;
    if (!get_plats || get_plats(1, &plat, &num_plats) != CL_SUCCESS || num_plats == 0) {
        printf("  [WARN] clGetPlatformIDs returned 0 platforms\n");
        return;
    }

    cl_device_id dev = NULL;
    cl_uint num_devs = 0;
    if (!get_devs || get_devs(plat, CL_DEVICE_TYPE_ALL, 1, &dev, &num_devs) != CL_SUCCESS || num_devs == 0) {
        printf("  [WARN] clGetDeviceIDs returned 0 devices\n");
        return;
    }

    uint64_t cl_init_us = (now_ns() - t0) / 1000ULL;

    char pver[256] = {0}, dname[256] = {0}, drv[256] = {0}, cver[128] = {0};
    cl_uint cus = 0, freq = 0, cl_line = 0;
    size_t max_wg = 0;
    cl_ulong gmem = 0, max_alloc = 0, lmem = 0, gcache = 0;

    get_pinfo(plat, CL_PLATFORM_VERSION, sizeof(pver), pver, NULL);
    get_dinfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    get_dinfo(dev, CL_DRIVER_VERSION, sizeof(drv), drv, NULL);
    get_dinfo(dev, CL_DEVICE_OPENCL_C_VERSION, sizeof(cver), cver, NULL);
    get_dinfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, NULL);
    get_dinfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(freq), &freq, NULL);
    get_dinfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, NULL);
    get_dinfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, NULL);
    get_dinfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, NULL);
    get_dinfo(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, NULL);
    get_dinfo(dev, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, sizeof(gcache), &gcache, NULL);
    get_dinfo(dev, CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE, sizeof(cl_line), &cl_line, NULL);

    printf("  OpenCL Loaded   : via `%s` in %llu us\n", loaded_via, (unsigned long long)cl_init_us);
    printf("  Platform / DDK  : %s | Driver=%s\n", pver, drv);
    printf("  Device          : %s | CUs=%u | MaxFreq=%u MHz | %s\n", dname, cus, freq, cver);
    printf("  Memory Caps     : GlobalMem=%llu MB | MaxSingleAlloc=%llu MB (OEM Cap!)\n",
           (unsigned long long)(gmem / (1024ULL * 1024ULL)),
           (unsigned long long)(max_alloc / (1024ULL * 1024ULL)));
    printf("  Cache & Local   : LocalMem=%llu KB | L2Cache=%llu KB (%u B line) | MaxWG=%zu\n",
           (unsigned long long)(lmem / 1024ULL),
           (unsigned long long)(gcache / 1024ULL),
           cl_line, max_wg);

    size_t ext_len = 0;
    get_dinfo(dev, CL_DEVICE_EXTENSIONS, 0, NULL, &ext_len);
    if (ext_len > 0) {
        char* exts = (char*)calloc(1, ext_len + 1);
        if (exts && get_dinfo(dev, CL_DEVICE_EXTENSIONS, ext_len, exts, NULL) == CL_SUCCESS) {
            const char* watch_cl[] = {
                "cl_khr_fp16",
                "cl_khr_subgroups",
                "cl_arm_integer_dot_product_int8",
                "cl_arm_integer_dot_product_accumulate_int8",
                "cl_arm_integer_dot_product_accumulate_saturate_int8",
                "cl_arm_import_memory",
                "cl_arm_import_memory_android_hardware_buffer",
                "cl_arm_job_slot_selection",
                "cl_arm_scheduling_controls"
            };
            printf("  ARM OpenCL Exts :\n");
            for (size_t w = 0; w < sizeof(watch_cl) / sizeof(watch_cl[0]); ++w) {
                int found = (strstr(exts, watch_cl[w]) != NULL);
                printf("    %-52s : %s\n", watch_cl[w], found ? "SUPPORTED" : "missing");
            }
        }
        free(exts);
    }
}

int main(void) {
    printf("mgpu-probe v0.1 — Bare-Metal ARM64 Mobile Silicon & GPU Driver Audit\n");
    probe_cpu_and_memory_roofline();
    probe_mali_kbase_direct();
    probe_vulkan_compute();
    probe_opencl_compute();
    printf("\n======================================================================\n");
    return 0;
}
