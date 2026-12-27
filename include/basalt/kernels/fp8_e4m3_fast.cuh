// include/basalt/kernels/fp8_e4m3_fast.cuh - branchless hardware E4M3 -> FP16/FP32 and E2M1x2 -> FP16x2
// conversions for sm_89+ (Ada Lovelace / Hopper / Blackwell).
//
// On sm_89, CUDA's <cuda_fp8.h> __nv_cvt_fp8_to_halfraw / __nv_cvt_fp8x2_to_halfraw2 helpers lower to
// software subroutines that ptxas outlines into CALL.REL + BSSY/BSYNC.  Using the native 1-instruction
// `cvt.rn.f16x2.e4m3x2` PTX op on sm_89+ and `__byte_perm` for E2M1x2 eliminates all outlined calls
// bit-for-bit on every finite E4M3 / E2M1 code.
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

/// Convert two E4M3 bytes (low 16 bits of `x`, low byte -> low half) into packed FP16x2.
__device__ __forceinline__ __half2 e4m3x2_to_half2_fast(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned f;
    const unsigned short v = static_cast<unsigned short>(x);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
    return *reinterpret_cast<const __half2*>(&f);
#else
    return __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(x), __NV_E4M3));
#endif
}

/// Convert one E4M3 byte into raw FP16 bits (uint16_t).
__device__ __forceinline__ uint16_t e4m3_to_f16raw_fast(uint32_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned f;
    const unsigned short v = static_cast<unsigned short>(code & 0xffu);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
    return static_cast<uint16_t>(f & 0xffffu);
#else
    return __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3).x;
#endif
}

/// Convert one E4M3 byte into FP32 (exact, zero outlined calls on sm_89+).
__device__ __forceinline__ float e4m3_to_f32_fast(uint32_t code) {
    return __half2float(__ushort_as_half(e4m3_to_f16raw_fast(code)));
}

/// Convert one byte holding two E2M1 codes (low nibble -> low half, high nibble -> high half)
/// into exact FP16x2 using 4 ALU instructions (`__byte_perm` + sign OR, zero LUT memory loads).
__device__ __forceinline__ __half2 e2m1x2_to_half2_fast(uint32_t codes) {
    const unsigned select = ((codes & 0x7u) << 4) | ((codes & 0x70u) << 8);
    const unsigned bits = __byte_perm(0x3E3C3800u, 0x46444240u, select) |
                          ((codes & 0x8u) << 12) | ((codes & 0x80u) << 24);
    return *reinterpret_cast<const __half2*>(&bits);
}

}  // namespace basalt::kernels
