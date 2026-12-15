#ifndef MGPU_CL_ABI_H
#define MGPU_CL_ABI_H

/*
 * Zero-dependency minimal OpenCL 2.0 / 3.0 + ARM Mali vendor extensions ABI.
 * Supports direct dlopen as well as Android Bionic SPHAL namespace loading
 * via libvndksupport.so (`android_load_sphal_library`).
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_ALL 0xFFFFFFFFULL

/* Platform info */
#define CL_PLATFORM_PROFILE    0x0900U
#define CL_PLATFORM_VERSION    0x0901U
#define CL_PLATFORM_NAME       0x0902U
#define CL_PLATFORM_VENDOR     0x0903U
#define CL_PLATFORM_EXTENSIONS 0x0904U

/* Device info */
#define CL_DEVICE_MAX_COMPUTE_UNITS          0x1002U
#define CL_DEVICE_MAX_WORK_GROUP_SIZE        0x1004U
#define CL_DEVICE_MAX_CLOCK_FREQUENCY        0x100CU
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE         0x1010U
#define CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE  0x101DU
#define CL_DEVICE_GLOBAL_MEM_CACHE_SIZE      0x101EU
#define CL_DEVICE_GLOBAL_MEM_SIZE            0x101FU
#define CL_DEVICE_LOCAL_MEM_SIZE             0x1023U
#define CL_DEVICE_NAME                       0x102BU
#define CL_DEVICE_VENDOR                     0x102CU
#define CL_DRIVER_VERSION                    0x102DU
#define CL_DEVICE_VERSION                    0x102FU
#define CL_DEVICE_EXTENSIONS                 0x1030U
#define CL_DEVICE_HOST_UNIFIED_MEMORY        0x1035U
#define CL_DEVICE_OPENCL_C_VERSION           0x103DU

/* ARM Mali vendor-specific device queries (cl_arm_core_id / job_slot) */
#define CL_DEVICE_COMPUTE_UNITS_BITFIELD_ARM 0x40BFU

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_device_type;
typedef uint32_t cl_platform_info;
typedef uint32_t cl_device_info;

typedef struct _cl_platform_id* cl_platform_id;
typedef struct _cl_device_id*   cl_device_id;

typedef cl_int (*PFN_clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
typedef cl_int (*PFN_clGetPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void*, size_t*);
typedef cl_int (*PFN_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
typedef cl_int (*PFN_clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*);

/* Android Bionic SPHAL linker namespace bypass (libvndksupport.so) */
typedef void* (*PFN_android_load_sphal_library)(const char* name, int flags);

#ifdef __cplusplus
}
#endif

#endif /* MGPU_CL_ABI_H */
