#ifndef MGPU_VALHALL_KERNELS_H
#define MGPU_VALHALL_KERNELS_H

/*
 * Raw 64-bit ARM Mali Valhall v9 (Mali-G57) Machine-Code Compute Kernels.
 * Executed directly via /dev/mali0 (`mali_kbase` Job Manager) with zero
 * OpenCL, Vulkan, or libGLES_mali.so userspace driver dependencies.
 */

#include <stdint.h>

/*
 * Kernel 1: Float32 Vector Add (`C[i] = A[i] + B[i]`)
 * - Preload mask: 0x00001000 (R60 = GlobalInvocationID.x)
 * - Workgroup size: (64, 1, 1)
 * - FAU uniform layout (3 x 64-bit = fau_count 3):
 *     fau[0] (u0:u1) = uint64_t ptr_C
 *     fau[1] (u2:u3) = uint64_t ptr_A
 *     fau[2] (u4:u5) = uint64_t ptr_B
 */
#define VALHALL_FADD_PRELOAD   0x00001000U
#define VALHALL_FADD_FAU_COUNT 3U

static const uint64_t VALHALL_FADD_F32_ISA[] = {
    0x01a3c00020273c82ULL, /* SHADDX.u64 r0, u2, r60.u32, shift:2        */
    0x0060808218000040ULL, /* LOAD.i32.unsigned.slot0 @r0, ^r0, offset:0 */
    0x01a3c20020273c84ULL, /* SHADDX.u64 r2, u4, r60.u32, shift:2        */
    0x0060818218000042ULL, /* LOAD.i32.unsigned.slot0 @r1, ^r2, offset:0 */
    0x09a3c20020277c80ULL, /* SHADDX.u64.wait0 r2, u0, ^r60.u32, shift:2 */
    0x00a4c00000004041ULL, /* FADD.f32 r0, ^r1, ^r0                      */
    0x7861400218000042ULL, /* STORE.i32.slot0.end @r0, ^r2, offset:0     */
};

/*
 * Kernel 2: 128-Bit Burst-Loaded Warp-Coalesced INT8 GEMV (`Q8_0` AI Matrix-Vector)
 *   Y[row] = scales[row] * sum_{k=0..K-1}( W[row, k] * X[k] )
 *
 * Architecture highlights:
 * - 64 threads/workgroup = four 16-lane Valhall warps (4 output rows per WG).
 * - Uses full-width 128-bit `LOAD.i128` (`@r8:r9:r10:r11` & `@r12:r13:r14:r15`)
 *   loading 16 INT8 weights + 16 INT8 activations per lane per iteration (256 bytes
 *   = 4 full 64-byte Mali L2 cache lines per warp iteration).
 * - Fires 4 back-to-back hardware 4-way signed INT8 dot-product instructions
 *   (`IDP.v4s8`, 16 INT8 MACs = 32 INT8 ops per loop step!).
 * - Reduces across all 16 lanes in registers using 4 butterfly `CLPER` subgroup
 *   shuffles (zero shared local memory / zero workgroup barriers).
 *
 * - Preload mask: 0x00000280 (R55 = LocalID, R57 = WorkgroupID.x)
 * - Workgroup size: (64, 1, 1), Workgroup count X: M / 4
 * - FAU uniform layout (6 x 64-bit = fau_count 6):
 *     fau[0] (u0:u1)   = 0ULL
 *     fau[1] (u2:u3)   = uint64_t ptr_Y      (float[M])
 *     fau[2] (u4:u5)   = uint64_t ptr_scales (const float[M])
 *     fau[3] (u6:u7)   = uint64_t ptr_X      (const int8_t[K])
 *     fau[4] (u8:u9)   = uint64_t ptr_W      (const int8_t[M * K])
 *     fau[5] (u10:u11) = (uint64_t)(K / 16) | (0x0FULL << 32)
 */
#define VALHALL_Q8_GEMV_PRELOAD   0x00000280U
#define VALHALL_Q8_GEMV_FAU_COUNT 6U

static const uint64_t VALHALL_Q8_GEMV_IDP_ISA[] = {
    0x00a0c00000008079ULL,
    0x00a0c000100ac940ULL,
    0x00b4c12011c0c937ULL, /* warp = lid >> 4, row = (group_id << 2) + warp         */
    0x00a0c00000004041ULL,
    0x00b4c121108bc077ULL, /* lane = lid & 15                                       */
    0x00f0c20280c08a01ULL,
    0x0110c400000000c0ULL, /* acc = 0; check k < K16                                */
    0x501fc00000000e42ULL,
    0x00a0c200000a8a00ULL, /* row * K16 offset                                      */
    0x0091c60000000001ULL,
    0x51a3c20020474288ULL, /* w_row = ptr_W (u8:u9) + row * K16 * 16                */
    0x01a3c80020470602ULL, /* addr_w = w_row + k * 16                               */
    0x006088f838000048ULL, /* LOAD.i128.slot0 @r8:r9:r10:r11, ^r8   (16x int8 W!)   */
    0x01a3cc0020470686ULL, /* addr_x = ptr_X (u6:u7) + k * 16                       */
    0x00608cf83800004cULL, /* LOAD.i128.slot0 @r12:r13:r14:r15, ^r12 (16x int8 X!)  */
    0x00a0c6001000cc46ULL, /* k += 16                                               */
    0x08f0c50180c0068aULL, /* .wait0 + (k < K16)                                    */
    0x00c2c40000444c48ULL, /* IDP.v4s8 r4, ^r8,  ^r12, r4  (bytes  0..3)            */
    0x00c2c40000444d49ULL, /* IDP.v4s8 r4, ^r9,  ^r13, r4  (bytes  4..7)            */
    0x00c2c40000444e4aULL, /* IDP.v4s8 r4, ^r10, ^r14, r4  (bytes  8..11)           */
    0x00c2c40000444f4bULL, /* IDP.v4s8 r4, ^r11, ^r15, r4  (bytes 12..15)           */
    0x501fc007fffff545ULL, /* BRANCHZ.back loop_head                                */
    0x00a0c2321c0fc404ULL, /* CLPER subgroup xor 8 butterfly shuffle                */
    0x00a0c20000004442ULL, /* IADD.s32                                              */
    0x00a0c332180fc802ULL, /* CLPER subgroup xor 4 butterfly shuffle                */
    0x00a0c20000004243ULL, /* IADD.s32                                              */
    0x00a0c332100fc902ULL, /* CLPER subgroup xor 2 butterfly shuffle                */
    0x00a0c20000004243ULL, /* IADD.s32                                              */
    0x00a0c332100fca02ULL, /* CLPER subgroup xor 1 butterfly shuffle                */
    0x501fc00000000741ULL, /* if (lane != 0) skip store                             */
    0x00a0c10000004243ULL, /* sum = final reduced warp dot product                  */
    0x01a3c20020270084ULL, /* addr_scale = ptr_scales + row * 4                     */
    0x0060828218000042ULL, /* LOAD.i32.slot0 @r2, addr_scale                        */
    0x0890c10000090041ULL, /* .wait0 + S32_TO_F32(sum)                              */
    0x00b2c10400c04142ULL, /* FMUL.f32 res, (float)sum, scales[row]                 */
    0x01a3c20020270082ULL, /* addr_y = ptr_Y + row * 4                              */
    0x5061410218000042ULL, /* STORE.i32.slot0 @r1, addr_y                           */
    0x7800c00000000000ULL, /* NOP.end                                               */
};

/*
 * Kernel 3: 2D Warp-Tiled `block_q8_0 x block_q8_0` INT8 GEMM (`4x16` Output Tile / Warp)
 *   Computes `C[jj, ii + 0..3] = sum_{l=0..K-1} dot_s8_32(A[ii+0..3, l].qs, B[jj, l].qs) * A[ii+0..3, l].d * B[jj, l].d`
 *   for standard GGUF `Q8_0` LLM prompt-prefill (`ggml_compute_forward_mul_mat`).
 *
 * Architecture highlights:
 * - Zero register spill: fits in 32 VGPRs/thread (`spd[0] = 0x80000018`, 100% warp occupancy).
 * - Zero `CLPER` subgroup reduction overhead: each 16-lane Valhall warp computes a `4 rows x 16 cols`
 *   (`64` FP32 outputs) tile directly in registers (`32 x IDP.v4s8` = 128 INT8 MACs / lane / block).
 * - 100% 64-byte Mali L2 cacheline coalescing across `B_qs` and `B_d` + L1 uniform broadcast across `A_qs` and `A_d`.
 * - Single 128-bit `STORE.i128` (`float4`) writeback per lane.
 *
 * - Preload mask: 0x00000680 (R55 = LocalID.x, R57 = WorkgroupID.x, R58 = WorkgroupID.y)
 * - Workgroup size: (64, 1, 1) [4 warps/WG -> 16 rows x 16 cols = 256 outputs/WG]
 * - Workgroup grid: (M_gpu / 16, (N + 15) / 16, 1)
 * - FAU uniform layout (9 x 64-bit = fau_count 9):
 *     fau[0] (u0:u1)   = 0ULL
 *     fau[1] (u2:u3)   = 0ULL
 *     fau[2] (u4:u5)   = uint64_t ptr_C_out (float4[N_pad16 * (M_gpu / 4)])
 *     fau[3] (u6:u7)   = uint64_t ptr_B_d   (const float[N_groups16 * K * 16])
 *     fau[4] (u8:u9)   = uint64_t ptr_B_qs  (const int8_t[N_groups16 * K * 2 * 16 * 16])
 *     fau[5] (u10:u11) = uint64_t ptr_A_d   (const float4[(M_gpu / 4) * K])
 *     fau[6] (u12:u13) = uint64_t ptr_A_qs  (const int8_t[(M_gpu / 4) * K * 8 * 16])
 *     fau[7] (u14:u15) = (uint64_t)(M_gpu / 4) | ((uint64_t)K << 32)
 *     fau[8] (u16:u17) = 0x000002000000000FULL (u16 = 15 lane mask, u17 = 512 B_qs block stride)
 */
#define VALHALL_Q8_0_GEMM_PRELOAD   0x00000680U
#define VALHALL_Q8_0_GEMM_FAU_COUNT 9U

static const uint64_t VALHALL_Q8_0_GEMM_4X16_ISA[] = {
    0x00a0c00000008079ULL,
    0x00a0c000100ac940ULL,
    0x00b4c12011c0c937ULL,
    0x00a0c00000004041ULL,
    0x00b4c2211090c077ULL,
    0x00a0c1000000827aULL,
    0x0091c5000000008fULL,
    0x501fc0000000058fULL,
    0x0110c400000000c0ULL,
    0x0110c300000000c0ULL,
    0x0110cc00000000c0ULL,
    0x0110cd00000000c0ULL,
    0x501fc00000004ec1ULL,
    0x00a0c400000a8f01ULL,
    0x00a0c800000a8f00ULL,
    0x00a0ca00140ac504ULL,
    0x00a0c400100acc44ULL,
    0x0110c300000000c0ULL,
    0x01a3cc0020270486ULL,
    0x01a3c6002047088aULL,
    0x00a0c800100aca48ULL,
    0x01a3ca0020474a88ULL,
    0x01a3c8002047488cULL,
    0x01a3ca000047024aULL,
    0x01a3ce000027024cULL,
    0x0110c400000000c0ULL,
    0x0110c300000000c0ULL,
    0x0110cc00000000c0ULL,
    0x5110cd00000000c0ULL,
    0x0060b0f83800000aULL,
    0x0060b4f838003008ULL,
    0x0060b8f878002008ULL,
    0x0060bcf8b8007008ULL,
    0x08a0c5000000c145ULL,
    0x00c2f40000c03074ULL,
    0x10c2f40000743175ULL,
    0x00c2f50000c03078ULL,
    0x00c2f50000753179ULL,
    0x00c2f5000075327aULL,
    0x00c2f5000075337bULL,
    0x0060b8f838001008ULL,
    0x00c2f40000743276ULL,
    0x08c2f40000743377ULL,
    0x00c2f60000c03078ULL,
    0x00c2f60000763179ULL,
    0x00c2f6000076327aULL,
    0x00c2f6000076337bULL,
    0x0860b8f838000008ULL,
    0x00c2f00000c07078ULL,
    0x00c2f00000707179ULL,
    0x00c2f0000070727aULL,
    0x00c2f0000070737bULL,
    0x0060b8f83801000aULL,
    0x29a3ca002400904aULL,
    0x00c2f1000074387cULL,
    0x00c2f1000071397dULL,
    0x00c2f10000713a7eULL,
    0x00c2f10000713b7fULL,
    0x0090f10000090071ULL,
    0x0860bcf838006008ULL,
    0x00c2f2000075387cULL,
    0x00c2f2000072397dULL,
    0x00c2f20000723a7eULL,
    0x00c2f20000723b7fULL,
    0x0860bcf838005008ULL,
    0x00c2f3000076387cULL,
    0x0060b4f838004008ULL,
    0x00c2f3000073397dULL,
    0x00c2f30000733a7eULL,
    0x00c2f30000733b7fULL,
    0x09a3c8001800d048ULL,
    0x00c2f00000707874ULL,
    0x0060b4821800000eULL,
    0x00c2f00000707975ULL,
    0x00c2f00000707a76ULL,
    0x00c2f00000707b77ULL,
    0x0090f00000090070ULL,
    0x0060b8f838000006ULL,
    0x01a3ce001c00dc4eULL,
    0x09a3c6001000cc46ULL,
    0x00b2f50400c0347bULL,
    0x00b2cd00004d7571ULL,
    0x0090f10000090072ULL,
    0x00b2f60400c0347aULL,
    0x00b2cc00004c7671ULL,
    0x0090f10000090073ULL,
    0x00b2f70400c03479ULL,
    0x00b2c30000437771ULL,
    0x00b2f40400c07478ULL,
    0x00b2c40000447470ULL,
    0x501fc007ffffc205ULL,
    0x00a0c100100acc41ULL,
    0x00a0c10000004241ULL,
    0x00a0c100000a8e41ULL,
    0x00a0c00000004041ULL,
    0x0091c50000000043ULL,
    0x01a3c00020474084ULL,
    0x0091c6000000004cULL,
    0x0091c7000000004dULL,
    0x7861440838000040ULL,
};

#endif /* MGPU_VALHALL_KERNELS_H */
