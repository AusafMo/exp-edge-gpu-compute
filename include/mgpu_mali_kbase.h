#ifndef MGPU_MALI_KBASE_H
#define MGPU_MALI_KBASE_H

/*
 * Zero-dependency ARM Mali `mali_kbase` (/dev/mali0) Kernel UAPI &
 * Valhall v9 Job Manager (JM) hardware descriptor definitions.
 *
 * Targets stock Android Linux kernels (e.g. MediaTek MT6781 / Mali-G57 MC2)
 * without requiring libGLES_mali.so, OpenCL, or Vulkan userspace blobs.
 */

#include <stdint.h>
#include <sys/ioctl.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KBASE_IOCTL_TYPE 0x80

/* Special mmap page offset required by mali_kbase before memory allocations */
#define BASE_MEM_MAP_TRACKING_HANDLE (3ULL << 12)

/* Memory protection and coherence flags (mali_base_mem_priv.h / mali_base_kernel.h) */
#define BASE_MEM_PROT_CPU_RD      (1U << 0)
#define BASE_MEM_PROT_CPU_WR      (1U << 1)
#define BASE_MEM_PROT_GPU_RD      (1U << 2)
#define BASE_MEM_PROT_GPU_WR      (1U << 3)
#define BASE_MEM_PROT_GPU_EX      (1U << 4)
#define BASE_MEM_SAME_VA          (1U << 5)
#define BASE_MEM_FREED_BY_KERNEL  (1U << 6)
#define BASE_MEM_GROW_ON_GPF      (1U << 9)
#define BASE_MEM_COHERENT_SYSTEM  (1U << 10)
#define BASE_MEM_COHERENT_LOCAL   (1U << 11)
#define BASE_MEM_CACHED_CPU       (1U << 12)

/* 1. Version handshake (JM uses cmd 0; CSF uses cmd 52) */
struct kbase_ioctl_version_check {
    uint16_t major;
    uint16_t minor;
};

#define KBASE_IOCTL_VERSION_CHECK \
    _IOWR(KBASE_IOCTL_TYPE, 0, struct kbase_ioctl_version_check)
#define KBASE_IOCTL_VERSION_CHECK_CSF \
    _IOWR(KBASE_IOCTL_TYPE, 52, struct kbase_ioctl_version_check)

/* 2. Context creation flags */
struct kbase_ioctl_set_flags {
    uint32_t create_flags;
};

#define KBASE_IOCTL_SET_FLAGS \
    _IOW(KBASE_IOCTL_TYPE, 1, struct kbase_ioctl_set_flags)

/* 3. Job Manager (JM) hardware job chain submission */
struct base_jd_udata {
    uint64_t blob[2];
};

struct base_dependency {
    uint8_t dep_0;
    uint8_t dep_1;
};

/* Core JM atom submitted directly to Mali Job Slots (JS0/JS1/JS2) */
struct base_jd_atom_v2 {
    uint64_t jc;                  /* 64-bit GPU VA of first 64-byte Job Descriptor */
    struct base_jd_udata udata;   /* User data returned on completion */
    uint64_t extres_list;         /* External resources pointer (optional) */
    uint16_t nr_extres;
    uint8_t  jit_id[2];
    struct base_dependency pre_dep[2];
    uint8_t  atom_number;         /* 1..255 ring slot ID */
    uint8_t  prio;                /* BASE_JD_PRIO_MEDIUM = 0, HIGH = 1, LOW = 2 */
    uint8_t  device_nr;
    uint8_t  job_slot;            /* Compute uses JS1 (or JS2 for compute-only) */
    uint32_t core_req;            /* BASE_JD_REQ_CS (1 << 1) | BASE_JD_REQ_ONLY_COMPUTE */
    uint64_t renderpass_id;       /* Present on newer JM DDKs (r28+); probed via stride */
};

struct kbase_ioctl_job_submit {
    uint64_t addr;
    uint32_t nr_atoms;
    uint32_t stride;
};

#define KBASE_IOCTL_JOB_SUBMIT \
    _IOW(KBASE_IOCTL_TYPE, 2, struct kbase_ioctl_job_submit)

/* 4. Self-describing TLV GPU silicon property table */
struct kbase_ioctl_get_gpuprops {
    uint64_t buffer;
    uint32_t size;
    uint32_t flags;
};

#define KBASE_IOCTL_GET_GPUPROPS \
    _IOW(KBASE_IOCTL_TYPE, 3, struct kbase_ioctl_get_gpuprops)

/* 5. GPU MMU virtual & physical page allocation / unified SAME_VA mapping */
union kbase_ioctl_mem_alloc {
    struct {
        uint64_t va_pages;
        uint64_t commit_pages;
        uint64_t extent;
        uint64_t flags;
    } in;
    struct {
        uint64_t flags;
        uint64_t gpu_va;
    } out;
};

#define KBASE_IOCTL_MEM_ALLOC \
    _IOWR(KBASE_IOCTL_TYPE, 5, union kbase_ioctl_mem_alloc)

struct kbase_ioctl_mem_free {
    uint64_t gpu_addr;
};

#define KBASE_IOCTL_MEM_FREE \
    _IOW(KBASE_IOCTL_TYPE, 7, struct kbase_ioctl_mem_free)

/*
 * TLV Property IDs returned by KBASE_IOCTL_GET_GPUPROPS
 * Encoding: uint32_t tag -> prop_id = (tag >> 2), byte_size = 1 << (tag & 3)
 */
enum kbase_gpuprop_id {
    KBASE_GPUPROP_PRODUCT_ID                = 1,
    KBASE_GPUPROP_VERSION_STATUS            = 2,
    KBASE_GPUPROP_MINOR_REVISION            = 3,
    KBASE_GPUPROP_MAJOR_REVISION            = 4,
    KBASE_GPUPROP_GPU_FREQ_KHZ_MAX          = 6,
    KBASE_GPUPROP_L2_LOG2_LINE_SIZE         = 13,
    KBASE_GPUPROP_L2_LOG2_CACHE_SIZE        = 14,
    KBASE_GPUPROP_L2_NUM_L2_SLICES          = 15,
    KBASE_GPUPROP_MAX_THREADS               = 35,
    KBASE_GPUPROP_MAX_WORKGROUP_SIZE        = 36,
    KBASE_GPUPROP_MAX_BARRIER_SIZE          = 37,
    KBASE_GPUPROP_MAX_REGISTERS             = 38,
    KBASE_GPUPROP_IMPL_TECH                 = 39,
    KBASE_GPUPROP_RAW_SHADER_PRESENT        = 62,
    KBASE_GPUPROP_RAW_TILER_PRESENT         = 63,
    KBASE_GPUPROP_RAW_L2_PRESENT            = 64,
    KBASE_GPUPROP_RAW_L2_FEATURES           = 73,
    KBASE_GPUPROP_RAW_CORE_FEATURES         = 74,
    KBASE_GPUPROP_RAW_GPU_ID                = 77,
    KBASE_GPUPROP_RAW_TILER_FEATURES        = 78,
    KBASE_GPUPROP_RAW_MEM_FEATURES          = 79,
    KBASE_GPUPROP_RAW_MMU_FEATURES          = 80,
    KBASE_GPUPROP_RAW_AS_PRESENT            = 81,
    KBASE_GPUPROP_RAW_JS_PRESENT            = 82
};

/*
 * Valhall v9 Hardware Job Manager Header (64-byte aligned in SAME_VA RAM)
 * Matches Mesa panfrost genxml v9.xml "Job Header" layout.
 * Hardware chains multiple kernels sequentially via `next_job` + `job_dependency_index_*`
 * with zero CPU round-trips ("Hardware CUDA Graphs").
 */
struct mali_v9_job_header {
    uint32_t exception_status;
    uint32_t first_incomplete_task;
    uint64_t fault_pointer;
    uint8_t  is_64b_flags;        /* bit 0: is_64b, bits 1..7: job_type (COMPUTE = 4) */
    uint8_t  job_flags_hi;
    uint16_t job_index;           /* 16-bit DAG node index */
    uint16_t job_dep_index_1;     /* Wait on prior job_index in silicon */
    uint16_t job_dep_index_2;     /* Wait on second prior job_index in silicon */
    uint64_t next_job;            /* 64-bit GPU VA of next Job Descriptor in chain */
};

#ifdef __cplusplus
}
#endif

#endif /* MGPU_MALI_KBASE_H */
