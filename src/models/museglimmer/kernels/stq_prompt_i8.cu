// src/models/museglimmer/kernels/stq_prompt_i8.cu - Ada sm_89 W8A8 INT8 (mma m16n8k32 s8) prompt path for Muse
// Glimmer's dense STQ-Trellis (PAIR1) projections:
//   - Input Hadamard-128 (* suh, with optional fused FP32 RMS norm) + exact per-token INT8 quantization (zero temp VRAM)
//   - Single-CTA 16-row PAIR1 -> row-scaled INT8 strip dequantization (2-pass L1/L2, zero extra VRAM) with static
//     specializations for all rates 32..64 (even) plus dynamic fallback for 24..30
//   - Delegates matmul to basalt::prefill::i8::gemm_segmented (exact int32 K-accum, Ada sm_89 cp.async kernel)
//   - Output Hadamard-128 * svh epilogue preserving Hadamard-basis isotropy and bitwise row/chunk invariance
//   - Fused stripped gate+up+SwiGLU+down MLP using aliased sc.hi_in pool (<= 130 MiB) and sc.inv_down block scales
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/i8_rows.cuh"
#include "stq_pair_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

using stq_detail::DynPairWin;
using stq_detail::PairRow;
using stq_detail::StaticPairWin;
using stq_detail::fwht128;
using stq_detail::kHad;
using stq_detail::load_act;
using stq_detail::pair_mask1_rot3;
using stq_detail::pair_row;

namespace i8 = basalt::prefill::i8;

constexpr int kInThreads = 1024;   // 8 groups of 128 threads (whole Hadamard-128 blocks)
constexpr int kFastInHeld = 8;     // covers K <= 8192 in registers (E = 6656, qd = 4096)
constexpr int kDqThreads = 256;    // 8 warps per 16-row x full-K dequant CTA
constexpr int kQuantThreads = 256; // 256 threads per token for FP16-block -> INT8 quantization

size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

void check_cuda_i8(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

void validate_i8_mat(const StqDenseMat& m, int rows, const StqPromptScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) throw std::invalid_argument("stq_prompt_i8: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        throw std::invalid_argument("stq_prompt_i8: shape not divisible by 128");
    if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
        throw std::invalid_argument("stq_prompt_i8: invalid PAIR1 rate_n");
    if (rows < 1 || rows > sc.max_rows) throw std::invalid_argument("stq_prompt_i8: rows outside 1..max_rows");
}

void validate_i8_out(const float* out, int64_t ld_out, int64_t mat_rows) {
    if (!out) throw std::invalid_argument("stq_prompt_i8: null output pointer");
    if ((reinterpret_cast<uintptr_t>(out) & 7u) != 0)
        throw std::invalid_argument("stq_prompt_i8: output pointer not 8-byte aligned");
    if (ld_out < mat_rows || (ld_out & 1) != 0)
        throw std::invalid_argument("stq_prompt_i8: ld_out must be even and >= rows");
}

int max_strip_rows_i8(size_t free_bytes, int K, int cap_rows) {
    // Each strip row uses K bytes of int8 codes + 4 bytes of FP32 scale (+ 512 B for 256-byte alignment slack).
    const size_t row_bytes = (size_t) K + sizeof(float);
    if (free_bytes <= 512u || row_bytes == 0) return 0;
    const int fit = (int) ((free_bytes - 512u) / row_bytes);
    const int aligned = (fit / 128) * 128;
    return std::min(cap_rows, aligned);
}

// ---- Stage 1: input Hadamard-128 (* suh, optional fused RMS norm) + exact per-token INT8 quantization ----------------

__device__ __forceinline__ float block_sum_1024(float v, float* part, float& total_s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < kInThreads / 32; ++i) s += part[i];
        total_s = s;
    }
    __syncthreads();
    const float r = total_s;
    __syncthreads();
    return r;
}

__device__ __forceinline__ void store_block128_i8(float v, float inv, int8_t* sbuf_grp, int8_t* codes_row,
                                                  int blk, bool live, int i128) {
    sbuf_grp[i128] = static_cast<int8_t>(i8::code(v, inv));
    __syncthreads();
    if (live && i128 < 32) {
        reinterpret_cast<uint32_t*>(codes_row + (size_t) blk * kHad)[i128] =
            reinterpret_cast<const uint32_t*>(sbuf_grp)[i128];
    }
    __syncthreads();
}

// Fast 1-pass path for K <= 8192 (registers hold rotated values, zero temp VRAM, zero FP16 round-trip).
// Supports 1 matrix (suh1 == nullptr) or 2 matrices (gate + up), with optional fused FP32 RMS norm.
__global__ void __launch_bounds__(kInThreads) stq_prompt_i8_in_fast_kernel(
    const void* x, bool x_bf16, const float* norm_w, float norm_eps,
    const uint16_t* suh0, const uint16_t* suh1,
    int8_t* codes0, float* scales0, int8_t* codes1, float* scales1, int K) {
    __shared__ float sm[8][kHad];
    __shared__ float red[kInThreads / 32];
    __shared__ float total_s;
    alignas(16) __shared__ int8_t sbuf[8][kHad];

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const size_t row_off = (size_t) t * (size_t) K;

    float xv[kFastInHeld];
    if (norm_w) {
        const float* xr = static_cast<const float*>(x) + row_off;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < kFastInHeld; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb) {
                const float v = xr[(size_t) blk * kHad + (size_t) i128];
                xv[j] = v;
                ss += v * v;
            } else {
                xv[j] = 0.0f;
            }
        }
        const float inv_rms = 1.0f / sqrtf(block_sum_1024(ss, red, total_s) / (float) K + norm_eps);
#pragma unroll
        for (int j = 0; j < kFastInHeld; ++j) {
            const int blk = j * 8 + grp;
            xv[j] = blk < nb ? (xv[j] * inv_rms * norm_w[(size_t) blk * kHad + (size_t) i128]) : 0.0f;
        }
    } else {
#pragma unroll
        for (int j = 0; j < kFastInHeld; ++j) {
            const int blk = j * 8 + grp;
            xv[j] = blk < nb ? load_act(x, x_bf16, row_off + (size_t) blk * kHad + (size_t) i128) : 0.0f;
        }
    }

    const int n_mat = suh1 ? 2 : 1;
    for (int m = 0; m < n_mat; ++m) {
        const uint16_t* suh = m == 0 ? suh0 : suh1;
        int8_t* codes_row = (m == 0 ? codes0 : codes1) + row_off;
        float* scale_out = (m == 0 ? scales0 : scales1) + t;
        float vh[kFastInHeld];
        float local_amax = 0.0f;
#pragma unroll
        for (int j = 0; j < kFastInHeld; ++j) {
            if (j < n_iter) {
                const int blk = j * 8 + grp;
                const bool live = blk < nb;
                const float sv = live ? __half2float(__ushort_as_half(suh[(size_t) blk * kHad + (size_t) i128])) : 0.0f;
                const float r = fwht128(xv[j] * sv, sm[grp], i128);
                vh[j] = r;
                if (live) local_amax = fmaxf(local_amax, fabsf(r));
            }
        }
        const float amax = i8::block_amax<kInThreads>(local_amax, red);
        const float inv = i8::row_inv(amax);
        if (tid == 0) *scale_out = i8::row_scale(amax);
#pragma unroll
        for (int j = 0; j < kFastInHeld; ++j) {
            if (j < n_iter) {
                const int blk = j * 8 + grp;
                store_block128_i8(vh[j], inv, sbuf[grp], codes_row, blk, blk < nb, i128);
            }
        }
    }
}

// General 2-pass path for arbitrary K divisible by 128 (e.g. K = 19968 when stq_prompt_i8_gemm is called on ffn_down).
// Zero temp VRAM and zero intermediate FP16 rounding loss; Pass 2 hits L1/L2 cache for x and suh.
__global__ void __launch_bounds__(kInThreads) stq_prompt_i8_in_2pass_kernel(
    const void* x, bool x_bf16, const uint16_t* suh, int8_t* codes, float* scales, int K) {
    __shared__ float sm[8][kHad];
    __shared__ float red[kInThreads / 32];
    alignas(16) __shared__ int8_t sbuf[8][kHad];

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const size_t row_off = (size_t) t * (size_t) K;
    int8_t* codes_row = codes + row_off;

    float local_amax = 0.0f;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const size_t idx = live ? (size_t) blk * kHad + (size_t) i128 : 0;
        const float xv = live ? load_act(x, x_bf16, row_off + idx) : 0.0f;
        const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.0f;
        const float r = fwht128(xv * sv, sm[grp], i128);
        if (live) local_amax = fmaxf(local_amax, fabsf(r));
    }
    const float amax = i8::block_amax<kInThreads>(local_amax, red);
    const float inv = i8::row_inv(amax);
    if (tid == 0) scales[t] = i8::row_scale(amax);

    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const size_t idx = live ? (size_t) blk * kHad + (size_t) i128 : 0;
        const float xv = live ? load_act(x, x_bf16, row_off + idx) : 0.0f;
        const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.0f;
        const float r = fwht128(xv * sv, sm[grp], i128);
        store_block128_i8(r, inv, sbuf[grp], codes_row, blk, live, i128);
    }
}

// Quantizes block-scaled FP16 h_rot [rows][F] (with per-128-block inverse scales h_blk_inv [rows][F/128])
// into exact per-token INT8 codes [rows][F] + FP32 scales [rows] (2-pass L1/L2, zero extra VRAM).
__global__ void __launch_bounds__(kQuantThreads) stq_quant_f16blk_i8_kernel(
    const __half* __restrict__ h_rot, const float* __restrict__ h_blk_inv,
    int8_t* __restrict__ h_codes, float* __restrict__ h_scales, int F) {
    __shared__ float red[kQuantThreads / 32];
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int nb_f = F / kHad;
    const int n4 = F >> 2;
    const __half* hr = h_rot + (size_t) t * (size_t) F;
    const float* br = h_blk_inv + (size_t) t * (size_t) nb_f;
    int8_t* cr = h_codes + (size_t) t * (size_t) F;

    float local_amax = 0.0f;
    for (int idx = tid; idx < n4; idx += kQuantThreads) {
        const float bs = __ldg(br + (idx >> 5));
        const __half2* hp = reinterpret_cast<const __half2*>(hr + (idx << 2));
        const float2 p0 = __half22float2(hp[0]);
        const float2 p1 = __half22float2(hp[1]);
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))) * bs);
    }
    const float amax = i8::block_amax<kQuantThreads>(local_amax, red);
    const float inv = i8::row_inv(amax);
    if (tid == 0) h_scales[t] = i8::row_scale(amax);

    for (int idx = tid; idx < n4; idx += kQuantThreads) {
        const float bs = __ldg(br + (idx >> 5));
        const float s = bs * inv;
        const __half2* hp = reinterpret_cast<const __half2*>(hr + (idx << 2));
        const float2 p0 = __half22float2(hp[0]);
        const float2 p1 = __half22float2(hp[1]);
        i8::codes4(cr + (idx << 2), p0.x, p0.y, p1.x, p1.y, s);
    }
}

// ---- Stage 2: Single-CTA 16-row PAIR1 -> row-scaled INT8 strip dequantization (2-pass L1/L2) -------------------------

struct DqI8Args {
    const uint32_t* w;
    int8_t* w_codes;
    float* w_scales;
    int K, row0, strip_rows, n;
    uint32_t mult, mask0, mask1;
};

template<int N>
struct StaticDqI8Policy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DqI8Args&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DqI8Args&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynDqI8Policy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DqI8Args& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DqI8Args& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, af);
    }
};

__device__ __forceinline__ float af_pair_amax(uint32_t h0, uint32_t h2) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    return fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f2.x), fabsf(f2.y)));
}

__device__ __forceinline__ void pack_row16_i8(uint32_t h0, uint32_t h2, float inv, uint8_t* dst16, int tig) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    *reinterpret_cast<char2*>(dst16 + 2 * tig) = char2{i8::code(f0.x, inv), i8::code(f0.y, inv)};
    *reinterpret_cast<char2*>(dst16 + 8 + 2 * tig) = char2{i8::code(f2.x, inv), i8::code(f2.y, inv)};
}

// 1 CTA = 16 rows x full K (8 warps).
// Pass 1: decode PAIR1 fragments into registers, reduce per-row amax[16] across the 8 warps.
// Pass 2: re-decode (L1/L2 hit!), quantize to int8 using inv[r] = 127 / amax[r], coalesced uint4 stores.
template<class Policy>
__global__ void __launch_bounds__(kDqThreads) stq_dequant_pair1_i8_kernel(const __grid_constant__ DqI8Args a) {
    __shared__ float s_amax[8][16];
    __shared__ float s_inv[16];
    alignas(16) __shared__ uint8_t smem_q[8][16][32];   // 4 KiB staging for 16x32 coalesced uint4 stores

    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tx = (int) threadIdx.x, warp = tx >> 5, lane = tx & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int r_local_base = (int) blockIdx.x * 16;
    const int r_global_base = a.row0 + r_local_base;
    const int pb_global = r_global_base >> 5;
    const int bd = (r_global_base >> 4) & 1;
    const int kt_n = a.K / 16;
    const int n_bk = a.K / 32;   // K is a multiple of 128, so kt_n is a multiple of 8 and n_bk is a multiple of 4
    const uint32_t* base = a.w + (size_t) pb_global * (size_t) kt_n * (size_t) n + bd * W;

    // Pass 1: per-row amax over all K.
    float mx0 = 0.0f, mx1 = 0.0f;
    for (int kt = warp; kt < kt_n; kt += 8) {
        const uint32_t* p = base + (size_t) kt * (size_t) n;
        uint32_t w0[LW::NW], af[4];
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p + lw.idx[j]);
        Policy::frag(lw, w0, a, af);
        mx0 = fmaxf(mx0, af_pair_amax(af[0], af[2]));
        mx1 = fmaxf(mx1, af_pair_amax(af[1], af[3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    if (tig == 0) {
        s_amax[warp][gid] = mx0;
        s_amax[warp][gid + 8] = mx1;
    }
    __syncthreads();

    if (tx < 16) {
        float amax = s_amax[0][tx];
#pragma unroll
        for (int w = 1; w < 8; ++w) amax = fmaxf(amax, s_amax[w][tx]);
        s_inv[tx] = i8::row_inv(amax);
        a.w_scales[r_local_base + tx] = i8::row_scale(amax);
    }
    __syncthreads();

    // Pass 2: re-decode (L1/L2 hit), quantize to int8, coalesced uint4 writes.
    const float inv0 = s_inv[gid];
    const float inv1 = s_inv[gid + 8];
    for (int bk = warp; bk < n_bk; bk += 8) {
        const uint32_t* p0 = base + (size_t) (2 * bk) * (size_t) n;
        const uint32_t* p1 = base + (size_t) (2 * bk + 1) * (size_t) n;
        uint32_t w0[LW::NW], af0[4], af1[4];
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p0 + lw.idx[j]);
        Policy::frag(lw, w0, a, af0);
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p1 + lw.idx[j]);
        Policy::frag(lw, w0, a, af1);

        pack_row16_i8(af0[0], af0[2], inv0, smem_q[warp][gid], tig);
        pack_row16_i8(af1[0], af1[2], inv0, smem_q[warp][gid] + 16, tig);
        pack_row16_i8(af0[1], af0[3], inv1, smem_q[warp][gid + 8], tig);
        pack_row16_i8(af1[1], af1[3], inv1, smem_q[warp][gid + 8] + 16, tig);
        __syncwarp();
        const int rl = lane >> 1, half16 = lane & 1;
        *reinterpret_cast<uint4*>(a.w_codes + (size_t) (r_local_base + rl) * (size_t) a.K +
                                  (size_t) bk * 32 + (size_t) half16 * 16) =
            *reinterpret_cast<const uint4*>(&smem_q[warp][rl][half16 * 16]);
        __syncwarp();
    }
}

// ---- Stage 3: in-place output Hadamard-128 * svh, and stripped SwiGLU + block-scaled FP16 down rotation -------------

__global__ void __launch_bounds__(kHad) stq_prompt_i8_out_inplace_kernel(
    float* y, const uint16_t* svh, int row0, int64_t ld_y) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) r_local;
    *p = fwht128(*p, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[row0 + r_local]));
}

__global__ void __launch_bounds__(kHad) stq_prompt_i8_swiglu_strip_kernel(
    const float* ug, const float* uu, const uint16_t* svh_g, const uint16_t* svh_u,
    int row0, int strip_rows, int total_rows, uint16_t* h_bf16, float* h_f32,
    const uint16_t* down_suh, __half* h_rot_f16, float* h_blk_inv) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    const int t = (int) blockIdx.y;
    const int tx = (int) threadIdx.x;
    const int r_local = (int) blockIdx.x * kHad + tx;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = fwht128(ug[idx_s], sm, tx) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(uu[idx_s], sm, tx) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (h_f32) h_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (h_bf16) h_bf16[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, tx);
        const int warp = tx >> 5, lane = tx & 31;
        float mx = fabsf(dv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) smax[warp] = mx;
        __syncthreads();
        const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
        const bool live = amax >= 0x1p-100f;
        const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
        const float s = live ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.0f;
        h_rot_f16[(size_t) t * (size_t) total_rows + (size_t) r] = __float2half_rn(dv * s);
        if (tx == 0) {
            h_blk_inv[(size_t) t * (size_t) (total_rows / kHad) + (size_t) (r / kHad)] =
                live ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.0f;
        }
    }
}

// ---- Host launchers --------------------------------------------------------------------------------------------------

void launch_dequant_i8(const StqDenseMat& m, int8_t* w_codes, float* w_scales, int row0, int strip_rows,
                       cudaStream_t st) {
    const PairRow pr = pair_row(m.rate_n);
    DqI8Args a{};
    a.w = reinterpret_cast<const uint32_t*>(m.trellis);
    a.w_codes = w_codes;
    a.w_scales = w_scales;
    a.K = (int) m.K;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m.rate_n;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);

    const dim3 grd((unsigned) (strip_rows / 16));
    const dim3 blk(kDqThreads);
    switch (a.n) {
        case 32: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<32>><<<grd, blk, 0, st>>>(a); break;
        case 34: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<34>><<<grd, blk, 0, st>>>(a); break;
        case 36: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<36>><<<grd, blk, 0, st>>>(a); break;
        case 38: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<38>><<<grd, blk, 0, st>>>(a); break;
        case 40: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<40>><<<grd, blk, 0, st>>>(a); break;
        case 42: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<42>><<<grd, blk, 0, st>>>(a); break;
        case 44: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<44>><<<grd, blk, 0, st>>>(a); break;
        case 46: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<46>><<<grd, blk, 0, st>>>(a); break;
        case 48: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<48>><<<grd, blk, 0, st>>>(a); break;
        case 50: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<50>><<<grd, blk, 0, st>>>(a); break;
        case 52: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<52>><<<grd, blk, 0, st>>>(a); break;
        case 54: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<54>><<<grd, blk, 0, st>>>(a); break;
        case 56: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<56>><<<grd, blk, 0, st>>>(a); break;
        case 58: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<58>><<<grd, blk, 0, st>>>(a); break;
        case 60: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<60>><<<grd, blk, 0, st>>>(a); break;
        case 62: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<62>><<<grd, blk, 0, st>>>(a); break;
        case 64: stq_dequant_pair1_i8_kernel<StaticDqI8Policy<64>><<<grd, blk, 0, st>>>(a); break;
        default:
            if (a.n <= 42) stq_dequant_pair1_i8_kernel<DynDqI8Policy<1>><<<grd, blk, 0, st>>>(a);
            else stq_dequant_pair1_i8_kernel<DynDqI8Policy<2>><<<grd, blk, 0, st>>>(a);
            break;
    }
    check_cuda_i8("stq_dequant_pair1_i8");
}

void run_single_i8_strips(const StqDenseMat& m, const int8_t* a_codes, const float* a_scales,
                          uint8_t* w_pool, size_t w_pool_bytes, float* out, int64_t ld_out, int rows,
                          cudaStream_t st) {
    const int strip_max = max_strip_rows_i8(w_pool_bytes, (int) m.K, StqPromptScratch::kStripRows);
    if (strip_max < 128) throw std::runtime_error("stq_prompt_i8: weight strip pool too small");
    const int total = (int) m.rows;
    for (int r0 = 0; r0 < total; r0 += strip_max) {
        const int strip = std::min(strip_max, total - r0);
        int8_t* w_codes = reinterpret_cast<int8_t*>(w_pool);
        float* w_scales = reinterpret_cast<float*>(w_pool + align256((size_t) strip * (size_t) m.K));
        launch_dequant_i8(m, w_codes, w_scales, r0, strip, st);

        i8::Segment seg{};
        seg.w = w_codes;
        seg.rows = strip;
        seg.dst = out + r0;
        seg.ld_dst = ld_out;
        seg.scales = w_scales;
        seg.planes = false;
        i8::gemm_segmented(&seg, 1, m.K, a_codes, rows, i8::Epilogue::Store, st, nullptr, 0, a_scales);

        stq_prompt_i8_out_inplace_kernel<<<dim3((unsigned) (strip / kHad), (unsigned) rows), dim3(kHad), 0, st>>>(
            out + r0, m.svh, r0, ld_out);
        check_cuda_i8("stq_prompt_i8_out_inplace");
    }
}

void run_swiglu_i8_impl(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                        const float* norm_w, float norm_eps, int rows, uint16_t* h_bf16, float* h_f32,
                        const uint16_t* down_suh, __half* h_rot_f16, float* h_blk_inv,
                        int8_t* a_g_codes, float* a_g_scales, int8_t* a_u_codes, float* a_u_scales,
                        uint8_t* w_pool, size_t w_pool_bytes, const StqPromptScratch& sc, cudaStream_t st) {
    const int K = (int) gate.K;
    const int F = (int) gate.rows;

    if (K <= kFastInHeld * kInThreads) {
        stq_prompt_i8_in_fast_kernel<<<dim3((unsigned) rows), dim3(kInThreads), 0, st>>>(
            x, x_bf16, norm_w, norm_eps, gate.suh, up.suh, a_g_codes, a_g_scales, a_u_codes, a_u_scales, K);
        check_cuda_i8("stq_prompt_i8_in_gu");
    } else {
        if (norm_w) throw std::invalid_argument("stq_prompt_i8: fused norm_w requires K <= 8192");
        stq_prompt_i8_in_2pass_kernel<<<dim3((unsigned) rows), dim3(kInThreads), 0, st>>>(
            x, x_bf16, gate.suh, a_g_codes, a_g_scales, K);
        check_cuda_i8("stq_prompt_i8_in_g_2pass");
        stq_prompt_i8_in_2pass_kernel<<<dim3((unsigned) rows), dim3(kInThreads), 0, st>>>(
            x, x_bf16, up.suh, a_u_codes, a_u_scales, K);
        check_cuda_i8("stq_prompt_i8_in_u_2pass");
    }

    const int strip_max = max_strip_rows_i8(w_pool_bytes, K, StqPromptScratch::kStripRows);
    if (strip_max < 128) throw std::runtime_error("stq_prompt_i8: gate/up weight strip pool too small");

    for (int f0 = 0; f0 < F; f0 += strip_max) {
        const int strip = std::min(strip_max, F - f0);
        int8_t* w_codes = reinterpret_cast<int8_t*>(w_pool);
        float* w_scales = reinterpret_cast<float*>(w_pool + align256((size_t) strip * (size_t) K));
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) rows * (size_t) strip;

        launch_dequant_i8(gate, w_codes, w_scales, f0, strip, st);
        i8::Segment sg{};
        sg.w = w_codes;
        sg.rows = strip;
        sg.dst = ug;
        sg.ld_dst = strip;
        sg.scales = w_scales;
        sg.planes = false;
        i8::gemm_segmented(&sg, 1, K, a_g_codes, rows, i8::Epilogue::Store, st, nullptr, 0, a_g_scales);

        launch_dequant_i8(up, w_codes, w_scales, f0, strip, st);
        i8::Segment su{};
        su.w = w_codes;
        su.rows = strip;
        su.dst = uu;
        su.ld_dst = strip;
        su.scales = w_scales;
        su.planes = false;
        i8::gemm_segmented(&su, 1, K, a_u_codes, rows, i8::Epilogue::Store, st, nullptr, 0, a_u_scales);

        stq_prompt_i8_swiglu_strip_kernel<<<dim3((unsigned) (strip / kHad), (unsigned) rows), dim3(kHad), 0, st>>>(
            ug, uu, gate.svh, up.svh, f0, strip, F, h_bf16, h_f32, down_suh, h_rot_f16, h_blk_inv);
        check_cuda_i8("stq_prompt_i8_swiglu_strip");
    }
}

}  // namespace

void stq_prompt_i8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* out, int64_t ld_out, int rows,
                        const StqPromptScratch& sc, void* stream) {
    if (rows <= 0) return;
    validate_i8_mat(m, rows, sc);
    validate_i8_out(out, ld_out, m.rows);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);

    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = (m.K > sc.max_e) ? sc.mlp_pool_bytes : sc.attn_pool_bytes;
    const size_t a_codes_b = align256((size_t) rows * (size_t) m.K);
    const size_t a_scales_b = align256((size_t) rows * sizeof(float));
    if (a_codes_b + a_scales_b >= pool_bytes) throw std::runtime_error("stq_prompt_i8_gemm: scratch pool too small");

    int8_t* a_codes = reinterpret_cast<int8_t*>(pool);
    float* a_scales = reinterpret_cast<float*>(pool + a_codes_b);
    uint8_t* w_pool = pool + a_codes_b + a_scales_b;
    const size_t w_pool_bytes = pool_bytes - (a_codes_b + a_scales_b);

    const int K = (int) m.K;
    if (K <= kFastInHeld * kInThreads) {
        stq_prompt_i8_in_fast_kernel<<<dim3((unsigned) rows), dim3(kInThreads), 0, st>>>(
            x, x_bf16, nullptr, 0.0f, m.suh, nullptr, a_codes, a_scales, nullptr, nullptr, K);
        check_cuda_i8("stq_prompt_i8_in");
    } else {
        stq_prompt_i8_in_2pass_kernel<<<dim3((unsigned) rows), dim3(kInThreads), 0, st>>>(
            x, x_bf16, m.suh, a_codes, a_scales, K);
        check_cuda_i8("stq_prompt_i8_in_2pass");
    }
    run_single_i8_strips(m, a_codes, a_scales, w_pool, w_pool_bytes, out, ld_out, rows, st);
}

void stq_prompt_i8_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                          uint16_t* h_bf16, float* h_f32, int rows, const StqPromptScratch& sc, void* stream) {
    if (rows <= 0) return;
    validate_i8_mat(gate, rows, sc);
    validate_i8_mat(up, rows, sc);
    if (gate.rows != up.rows || gate.K != up.K || gate.K > sc.max_e)
        throw std::invalid_argument("stq_prompt_i8_swiglu: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);

    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t a_c_b = align256((size_t) rows * (size_t) gate.K);
    const size_t a_s_b = align256((size_t) rows * sizeof(float));
    const size_t a_gu_b = 2u * (a_c_b + a_s_b);
    if (a_gu_b >= pool_bytes) throw std::runtime_error("stq_prompt_i8_swiglu: scratch pool too small");

    int8_t* a_g_codes = reinterpret_cast<int8_t*>(pool);
    float* a_g_scales = reinterpret_cast<float*>(pool + a_c_b);
    int8_t* a_u_codes = reinterpret_cast<int8_t*>(pool + a_c_b + a_s_b);
    float* a_u_scales = reinterpret_cast<float*>(pool + 2u * a_c_b + a_s_b);
    uint8_t* w_pool = pool + a_gu_b;
    const size_t w_pool_bytes = pool_bytes - a_gu_b;

    run_swiglu_i8_impl(gate, up, x, x_bf16, nullptr, 0.0f, rows, h_bf16, h_f32, nullptr, nullptr, nullptr,
                       a_g_codes, a_g_scales, a_u_codes, a_u_scales, w_pool, w_pool_bytes, sc, st);
}

void stq_prompt_i8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                       bool x_bf16, const float* norm_w, float norm_eps, float* out, int64_t ld_out, int rows,
                       const StqPromptScratch& sc, void* stream) {
    if (rows <= 0) return;
    validate_i8_mat(gate, rows, sc);
    validate_i8_mat(up, rows, sc);
    validate_i8_mat(down, rows, sc);
    validate_i8_out(out, ld_out, down.rows);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f)
        throw std::invalid_argument("stq_prompt_i8_mlp: gate/up/down shape or scratch mismatch");
    if (norm_w && (x_bf16 || gate.K > kFastInHeld * kInThreads))
        throw std::invalid_argument("stq_prompt_i8_mlp: fused norm_w requires FP32 x and K <= 8192");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);

    // Pool aliasing inside sc.hi_in (sc.mlp_pool_bytes = 136 MiB in prompt.cpp, 130 MiB in standalone parity):
    //   Phase A (gate + up + SwiGLU):
    //     [0 .. a_gu_b)                   : a_g_codes, a_g_scales, a_u_codes, a_u_scales (26.02 MiB @ M=2048, E=6656)
    //     [a_gu_b .. h_rot_off)           : gate/up weight strip pool (25.98..31.98 MiB; 1 strip = 13.01 MiB)
    //     [h_rot_off .. pool_bytes)       : block-scaled FP16 h_rot [rows][F] (78.00 MiB @ M=2048, F=19968)
    //     sc.inv_down                     : per-128-block FP32 inverse scales [rows][F/128] (already allocated)
    //   Phase B (quantize h_rot -> h_codes/h_scales; a_g/a_u/w_pool are dead, h_c_b+h_s_b <= h_rot_off):
    //     [0 .. h_c_b + h_s_b)            : h_codes, h_scales (39.01 MiB @ M=2048, F=19968)
    //     [h_rot_off .. pool_bytes)       : h_rot read source (non-overlapping with [0 .. 39.01 MiB))
    //   Phase C (down strips; h_rot is dead):
    //     [0 .. h_c_b + h_s_b)            : h_codes, h_scales (39.01 MiB)
    //     [h_c_b + h_s_b .. pool_bytes)   : down weight strip pool (90.99..96.99 MiB; 1 strip = 39.01 MiB)
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t E = (size_t) gate.K;
    const size_t F = (size_t) down.K;

    const size_t h_rot_b = align256((size_t) rows * F * sizeof(uint16_t));
    if (h_rot_b >= pool_bytes) throw std::runtime_error("stq_prompt_i8_mlp: scratch pool too small for h_rot");
    const size_t h_rot_off = pool_bytes - h_rot_b;

    const size_t a_c_b = align256((size_t) rows * E);
    const size_t a_s_b = align256((size_t) rows * sizeof(float));
    const size_t a_gu_b = 2u * (a_c_b + a_s_b);
    if (a_gu_b >= h_rot_off) throw std::runtime_error("stq_prompt_i8_mlp: scratch pool too small for gate/up activations");

    const size_t h_c_b = align256((size_t) rows * F);
    const size_t h_s_b = align256((size_t) rows * sizeof(float));
    if (h_c_b + h_s_b > h_rot_off)
        throw std::runtime_error("stq_prompt_i8_mlp: h_codes overlaps h_rot inside scratch pool");
    if (h_c_b + h_s_b >= pool_bytes) throw std::runtime_error("stq_prompt_i8_mlp: scratch pool too small for down strip");

    int8_t* a_g_codes = reinterpret_cast<int8_t*>(pool);
    float* a_g_scales = reinterpret_cast<float*>(pool + a_c_b);
    int8_t* a_u_codes = reinterpret_cast<int8_t*>(pool + a_c_b + a_s_b);
    float* a_u_scales = reinterpret_cast<float*>(pool + 2u * a_c_b + a_s_b);
    uint8_t* w_pool_gu = pool + a_gu_b;
    const size_t w_pool_gu_bytes = h_rot_off - a_gu_b;
    __half* h_rot_f16 = reinterpret_cast<__half*>(pool + h_rot_off);

    run_swiglu_i8_impl(gate, up, x, x_bf16, norm_w, norm_eps, rows, nullptr, nullptr, down.suh, h_rot_f16,
                       sc.inv_down, a_g_codes, a_g_scales, a_u_codes, a_u_scales, w_pool_gu, w_pool_gu_bytes, sc, st);

    int8_t* h_codes = reinterpret_cast<int8_t*>(pool);
    float* h_scales = reinterpret_cast<float*>(pool + h_c_b);
    stq_quant_f16blk_i8_kernel<<<dim3((unsigned) rows), dim3(kQuantThreads), 0, st>>>(
        h_rot_f16, sc.inv_down, h_codes, h_scales, (int) F);
    check_cuda_i8("stq_quant_f16blk_i8");

    uint8_t* w_pool_dn = pool + h_c_b + h_s_b;
    const size_t w_pool_dn_bytes = pool_bytes - (h_c_b + h_s_b);
    run_single_i8_strips(down, h_codes, h_scales, w_pool_dn, w_pool_dn_bytes, out, ld_out, rows, st);
}

}  // namespace basalt::models::museglimmer
