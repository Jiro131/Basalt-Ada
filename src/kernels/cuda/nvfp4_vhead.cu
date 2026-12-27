// src/kernels/cuda/nvfp4_vhead.cu - see include/basalt/kernels/nvfp4_vhead.hpp.
//
// Two-stage NVFP4_PLANES verify head for Muse Glimmer 1.5 (n_in = 6656, n_out a multiple of 128):
//   Stage 1: 2-bit int8 tensor-core proxy scoring (WARPS = 13, QPW = 4, GPW = 16, 416 threads/CTA, disjoint-chunk
//            maximum histogram scaled by *w_scale before storing y and histogramming).
//   Stage 2: cooperative 16-warp exact NVFP4_PLANES x BF16 mma.sync.m16n8k16 rescoring reading x_bf16 via __ldg from
//            L2 (avoiding >99 KiB SMEM staging on sm_89) and multiplying final sums by *w_scale.
//   Quant:   fused BF16 -> Q8_1 quantization via q8_1_fm.cuh matching to_f32 + native_quantize_q8_1 bit-for-bit.
#include "basalt/kernels/nvfp4_vhead.hpp"

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/narrow_bf16.cuh"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int WARP = 32;
constexpr int VHIST = 1024;          // bins per column of the disjoint-chunk maximum histogram
constexpr float VBIN = 8.0f;         // bins per logit unit, centred on zero
constexpr int VRESCORE = 512;        // threads of a rescoring block (16 warps)
constexpr int VLIST = 8 * VRESCORE;  // candidate list per block (4096 rows)
constexpr float VDELTA = 5.5f;       // rescored: within this of the column's 64th best (scaled approximate) logit
constexpr float VDEPTH_DELTA = 12.0f; // rescored: within this + `depth` of the column's best (scaled approximate) logit
constexpr int VKEEP = 64;            // the sampler's widest narrow list
constexpr int VTARGET = 2048;        // target disjoint tile-group maxima in the histogram (independent of SM count)

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36 && sizeof(Q81Fm) == 36);

struct VScratch {   // the scoring kernel's last block leaves its part zeroed for the next call
    unsigned hist[kNvfp4VheadMaxCols][VHIST];
    float thr[kNvfp4VheadMaxCols];
    unsigned done_score;
};

__host__ __device__ constexpr int v_xblk(int n_in) { return n_in / 32; }      // 208 for n_in = 6656
__host__ __device__ constexpr int v_quads(int n_in) { return n_in / 128; }    // 52  for n_in = 6656
__host__ __device__ constexpr int v_warps(int n_in) { return n_in == 6656 ? 13 : 0; }
__host__ __device__ constexpr int v_qpw(int n_in) { return v_quads(n_in) / v_warps(n_in); }   // 4
__host__ __device__ constexpr int v_gpw(int n_in) { return v_qpw(n_in) * 4; }                 // 16
__host__ __device__ inline size_t vtiles(int64_t n) { return (size_t) (n / 16); }
__host__ __device__ inline size_t vlevels_bytes(int n_in, int64_t n) {
    return vtiles(n) * (size_t) v_quads(n_in) * 32 * 16;
}

__device__ __forceinline__ float e2m1_f32(unsigned code) {
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float m = kMag[code & 7u];
    return (code & 8u) ? -m : m;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Fused BF16 -> Q8_1 quantization matching to_f32 + native_quantize_q8_1 bit-for-bit.
__global__ void __launch_bounds__(256, 1)
    nvfp4_quantize_q8_1_bf16_kernel(const uint16_t* __restrict__ x_bf16, Q81Fm* __restrict__ y, int64_t n_total) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * 256 + (int64_t) threadIdx.x;
    if (i >= n_total) return;   // n_in is a multiple of 32: only whole warps return.
    const float xi = __bfloat162float(__ushort_as_bfloat16(x_bf16[i]));
    q8_1_store_fm(xi, y, (size_t) (i >> 5), (int) (i & 31));
}

// One thread per 32-weight group: fit unscaled NVFP4_PLANES weights (ue4m3(scale) * e2m1(code) in [-2688, 2688]) into
// the 2-bit int8 tensor-core proxy layout.  Leaving w_scale out prevents FP16 underflow for small tensor scales.
template <int N_IN>
__global__ void nvfp4_vproxy_pack_kernel(const uint8_t* __restrict__ planes, int64_t n, uint32_t* __restrict__ wq,
                                         __half* __restrict__ sc) {
    constexpr int XBLK = v_xblk(N_IN);
    constexpr int VQ = v_quads(N_IN);
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * XBLK) return;
    const int64_t row = i / XBLK;
    const int g = (int) (i - row * XBLK);
    const uint8_t* row_codes = planes + (size_t) row * (N_IN / 2) + (size_t) g * 16;
    const uint8_t* scales_base = planes + nvfp4p::scale_offset(n, N_IN);
    float w[32];
    float amax = 0.0f;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const uint8_t sb = scales_base[nvfp4p::scale_index(row, 2 * g + sub, N_IN)];
        const float d = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sb, __NV_E4M3)));
        const uint8_t* qc = row_codes + sub * 8;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint8_t q = qc[b];
            const float v0 = d * e2m1_f32(q & 0x0fu);
            const float v1 = d * e2m1_f32(q >> 4);
            w[sub * 16 + 2 * b] = v0;
            w[sub * 16 + 2 * b + 1] = v1;
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
    }
    const size_t tile = (size_t) (row >> 4);
    const int rr = (int) (row & 15), gg = rr & 7, hi8 = rr >> 3, quad = g / 4, k = g % 4;
    if (amax == 0.0f) {
        // wq is zero-initialized by cudaMemsetAsync before launch; skip fit_group to avoid 0/0 NaN in level().
        sc[(((tile * VQ + quad) * 8 + gg) * 4 + k) * 2 + hi8] = __float2half(0.0f);
        return;
    }
    float sh;
    const __half hs = px::fit_group<true>(w, sh);
    for (int t = 0; t < 4; ++t) {
        uint32_t word = 0u;
        for (int half = 0; half < 2; ++half)
            for (int bb = 0; bb < 4; ++bb) {
                const int lvl = sh > 0.0f ? px::level(w[16 * half + 4 * t + bb], sh) : 0;
                word |= (uint32_t) lvl << (8 * bb + 2 * (2 * half + hi8));
            }
        atomicOr(wq + ((tile * VQ + quad) * 32 + gg * 4 + t) * 4 + k, word);
    }
    sc[(((tile * VQ + quad) * 8 + gg) * 4 + k) * 2 + hi8] = hs;
}

template <int NC>
__device__ __forceinline__ void emit_vscore_max(float& vmax, int lane, int ocol, float logit_scale, VScratch* vs) {
#pragma unroll
    for (int o = 8; o; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
    if ((lane & 15) == 0 && ocol < NC && vmax > __int_as_float(0xff800000)) {
        const int bin = min(VHIST - 1, max(0, (int) floorf(vmax * logit_scale * VBIN) + VHIST / 2));
        atomicAdd(&vs->hist[ocol][bin], 1u);
    }
    vmax = __int_as_float(0xff800000);
}

// Approximate scaled logits of every row into y for 1..8 columns, persistent blocks of WARPS warps (13 warps / 416
// threads for N_IN = 6656).
template <int N_IN, int NC>
__global__ void __launch_bounds__(v_warps(N_IN) * WARP, 1)
    nvfp4_vscore_kernel(const uint4* __restrict__ wq, const uint4* __restrict__ sc, const float* __restrict__ w_scale,
                        const Q81Block* __restrict__ x, float* __restrict__ y, int n_out, VScratch* __restrict__ vs,
                        const int* __restrict__ col_from, int64_t ld_y, float depth, float logit_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int XBLK = v_xblk(N_IN);
    constexpr int VQ = v_quads(N_IN);
    constexpr int WARPS = v_warps(N_IN);
    constexpr int QPW = v_qpw(N_IN);
    constexpr int GPW = v_gpw(N_IN);
    constexpr int THREADS = WARPS * WARP;
    static_assert(WARPS * QPW == VQ && WARPS >= 4, "exact quad split and >= 128 threads for 8 output columns");
    __shared__ float4 xf[XBLK][4];
    __shared__ float red[WARPS][16][9];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    int tile = blockIdx.x;
    uint4 cw[QPW], cs[QPW];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < QPW; ++j) {
            cw[j] = __ldcs(wq + ((size_t) tile * VQ + warp * QPW + j) * 32 + lane);
            cs[j] = __ldcs(sc + ((size_t) tile * VQ + warp * QPW + j) * 8 + g);
        }
    }
    pdl_wait();
    if (col_from != nullptr && *(volatile const int*) col_from >= NC) return;
    const float gsc = w_scale ? __ldg(w_scale) : 1.0f;
    for (int i = tid; i < XBLK * 8; i += THREADS) {
        const int grp = i >> 3, col = i & 7;
        float dd = 0.0f, xs = 0.0f;
        if (col < NC) {
            const Q81Block* b = x + (size_t) col * XBLK + grp;
            const int* q = reinterpret_cast<const int*>(b->qs);
            int sum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
            dd = __low2float(b->ds);
            xs = -1.5f * dd * (float) sum;
        }
        float* f = reinterpret_cast<float*>(&xf[grp][col >> 1]);
        f[col & 1] = dd;
        f[2 + (col & 1)] = xs;
    }
    uint32_t bf[GPW][2];
#pragma unroll
    for (int j = 0; j < GPW; ++j) {
        const int grp = warp * GPW + j;
        if (g < NC) {
            const int* q = reinterpret_cast<const int*>(x[(size_t) g * XBLK + grp].qs);
            bf[j][0] = (uint32_t) __ldg(q + t);
            bf[j][1] = (uint32_t) __ldg(q + 4 + t);
        } else {
            bf[j][0] = bf[j][1] = 0u;
        }
    }
    __syncthreads();
    const int orow = tid & 15, ocol = tid >> 4;
    const int chunk = max(1, n_tiles / VTARGET);
    int sub = 0;
    float vmax = __int_as_float(0xff800000);
    for (; tile < n_tiles; tile += gridDim.x) {
        const int nt = tile + gridDim.x;
        uint4 nw[QPW], ns[QPW];
        if (nt < n_tiles) {
#pragma unroll
            for (int j = 0; j < QPW; ++j) {
                nw[j] = __ldcs(wq + ((size_t) nt * VQ + warp * QPW + j) * 32 + lane);
                ns[j] = __ldcs(sc + ((size_t) nt * VQ + warp * QPW + j) * 8 + g);
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < QPW; ++j) {
            const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
            const uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jj = j * 4 + k;
                const uint32_t a[4] = {ww[k] & 0x03030303u, (ww[k] >> 2) & 0x03030303u, (ww[k] >> 4) & 0x03030303u,
                                       (ww[k] >> 6) & 0x03030303u};
                int c[4];
                mma_s8(c, a, bf[jj][0], bf[jj][1]);
                const float4 f = xf[warp * GPW + jj][t];
                const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&ss[k]));
                acc[0] += s2.x * fmaf(f.x, (float) c[0], f.z);
                acc[1] += s2.x * fmaf(f.y, (float) c[1], f.w);
                acc[2] += s2.y * fmaf(f.x, (float) c[2], f.z);
                acc[3] += s2.y * fmaf(f.y, (float) c[3], f.w);
            }
        }
        red[warp][g][2 * t] = acc[0];
        red[warp][g][2 * t + 1] = acc[1];
        red[warp][g + 8][2 * t] = acc[2];
        red[warp][g + 8][2 * t + 1] = acc[3];
        __syncthreads();
        if (ocol < NC) {
            float v = red[0][orow][ocol];
#pragma unroll
            for (int w = 1; w < WARPS; ++w) v += red[w][orow][ocol];
            v *= gsc;
            y[(size_t) ocol * (size_t) ld_y + (size_t) tile * 16 + orow] = v;
            vmax = fmaxf(vmax, v);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < QPW; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
        if (++sub == chunk) {
            emit_vscore_max<NC>(vmax, lane, ocol, logit_scale, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_vscore_max<NC>(vmax, lane, ocol, logit_scale, vs);
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float inv_lsc = 1.0f / logit_scale;
    for (int c = warp; c < NC; c += WARPS) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0, top_v = 0;
        int row = -1, top = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (top < 0 && tot[i] > 0) { top = i; top_v = v[i]; }
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (depth > 0.0f && bin > 0) {
            const int best = top * 32 + 31 - __clz((int) __ballot_sync(0xffffffffu, top_v > 0u));
            bin = min(bin, max(0, best - (int) ((depth + VDEPTH_DELTA - VDELTA) * VBIN)));
        }
        if (lane == 0)
            vs->thr[c] = bin > 0 ? ((float) (bin - VHIST / 2) / VBIN - VDELTA) * inv_lsc : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
#else
    (void) wq; (void) sc; (void) w_scale; (void) x; (void) y; (void) n_out; (void) vs; (void) col_from; (void) ld_y;
    (void) depth; (void) logit_scale;
    __trap();
#endif
}

// Register-resident 2-slab proxy scoring for 9..16 columns (covers DFlash-2 T=15 draft and T=16 verify):
// keeps all 16 columns' Q8_1 codes in registers (bf[2][16][2] = 64 regs/thread) and pre-expanded scales/sums in
// static SMEM (40.7 KiB <= 48 KiB), reading each 2-bit proxy tile once with zero global/L2 activation loads in the
// tile loop and matching nvfp4_vscore_kernel<N_IN, 1> bit-for-bit.
template <int N_IN, int NC>
__global__ void __launch_bounds__(v_warps(N_IN) * WARP, 1)
    nvfp4_vscore_2slab_kernel(const uint4* __restrict__ wq, const uint4* __restrict__ sc,
                              const float* __restrict__ w_scale, const Q81Block* __restrict__ x, float* __restrict__ y,
                              int n_out, VScratch* __restrict__ vs, const int* __restrict__ col_from, int64_t ld_y,
                              float depth, float logit_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int XBLK = v_xblk(N_IN);
    constexpr int VQ = v_quads(N_IN);
    constexpr int WARPS = v_warps(N_IN);
    constexpr int QPW = v_qpw(N_IN);
    constexpr int GPW = v_gpw(N_IN);
    constexpr int THREADS = WARPS * WARP;
    static_assert(NC > 8 && NC <= 16 && THREADS >= 256, "2-slab kernel serves 9..16 columns with >= 256 threads");
    __shared__ float4 xf[2][XBLK][4];
    __shared__ float red[WARPS][16][17];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    pdl_wait();
    if (col_from != nullptr && *(volatile const int*) col_from >= NC) return;
    const float gsc = w_scale ? __ldg(w_scale) : 1.0f;
    for (int i = tid; i < XBLK * 16; i += THREADS) {
        const int grp = i >> 4, col = i & 15;
        const int sl = col >> 3, lc = col & 7;
        float dd = 0.0f, xs = 0.0f;
        if (col < NC) {
            const Q81Block* b = x + (size_t) col * XBLK + grp;
            const int* q = reinterpret_cast<const int*>(b->qs);
            int sum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
            dd = __low2float(b->ds);
            xs = -1.5f * dd * (float) sum;
        }
        float* f = reinterpret_cast<float*>(&xf[sl][grp][lc >> 1]);
        f[lc & 1] = dd;
        f[2 + (lc & 1)] = xs;
    }
    uint32_t bf[2][GPW][2];
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
        const int col = sl * 8 + g;
#pragma unroll
        for (int j = 0; j < GPW; ++j) {
            const int grp = warp * GPW + j;
            if (col < NC) {
                const int* q = reinterpret_cast<const int*>(x[(size_t) col * XBLK + grp].qs);
                bf[sl][j][0] = (uint32_t) __ldg(q + t);
                bf[sl][j][1] = (uint32_t) __ldg(q + 4 + t);
            } else {
                bf[sl][j][0] = bf[sl][j][1] = 0u;
            }
        }
    }
    __syncthreads();
    const int orow = tid & 15, ocol = tid >> 4;
    const int chunk = max(1, n_tiles / VTARGET);
    int sub = 0;
    float vmax = __int_as_float(0xff800000);
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        uint4 cw[QPW], cs[QPW];
#pragma unroll
        for (int j = 0; j < QPW; ++j) {
            cw[j] = __ldcs(wq + ((size_t) tile * VQ + warp * QPW + j) * 32 + lane);
            cs[j] = __ldcs(sc + ((size_t) tile * VQ + warp * QPW + j) * 8 + g);
        }
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < QPW; ++j) {
            const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
            const uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jj = j * 4 + k;
                const uint32_t a[4] = {ww[k] & 0x03030303u, (ww[k] >> 2) & 0x03030303u, (ww[k] >> 4) & 0x03030303u,
                                       (ww[k] >> 6) & 0x03030303u};
                const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&ss[k]));
                int c0[4], c1[4];
                mma_s8(c0, a, bf[0][jj][0], bf[0][jj][1]);
                const float4 f0 = xf[0][warp * GPW + jj][t];
                acc0[0] += s2.x * fmaf(f0.x, (float) c0[0], f0.z);
                acc0[1] += s2.x * fmaf(f0.y, (float) c0[1], f0.w);
                acc0[2] += s2.y * fmaf(f0.x, (float) c0[2], f0.z);
                acc0[3] += s2.y * fmaf(f0.y, (float) c0[3], f0.w);
                mma_s8(c1, a, bf[1][jj][0], bf[1][jj][1]);
                const float4 f1 = xf[1][warp * GPW + jj][t];
                acc1[0] += s2.x * fmaf(f1.x, (float) c1[0], f1.z);
                acc1[1] += s2.x * fmaf(f1.y, (float) c1[1], f1.w);
                acc1[2] += s2.y * fmaf(f1.x, (float) c1[2], f1.z);
                acc1[3] += s2.y * fmaf(f1.y, (float) c1[3], f1.w);
            }
        }
        red[warp][g][2 * t] = acc0[0];
        red[warp][g][2 * t + 1] = acc0[1];
        red[warp][g + 8][2 * t] = acc0[2];
        red[warp][g + 8][2 * t + 1] = acc0[3];
        red[warp][g][8 + 2 * t] = acc1[0];
        red[warp][g][8 + 2 * t + 1] = acc1[1];
        red[warp][g + 8][8 + 2 * t] = acc1[2];
        red[warp][g + 8][8 + 2 * t + 1] = acc1[3];
        __syncthreads();
        if (ocol < NC) {
            float v = red[0][orow][ocol];
#pragma unroll
            for (int w = 1; w < WARPS; ++w) v += red[w][orow][ocol];
            v *= gsc;
            y[(size_t) ocol * (size_t) ld_y + (size_t) tile * 16 + orow] = v;
            vmax = fmaxf(vmax, v);
        }
        __syncthreads();
        if (++sub == chunk) {
            emit_vscore_max<NC>(vmax, lane, ocol, logit_scale, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_vscore_max<NC>(vmax, lane, ocol, logit_scale, vs);
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float inv_lsc = 1.0f / logit_scale;
    for (int c = warp; c < NC; c += WARPS) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0, top_v = 0;
        int row = -1, top = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (top < 0 && tot[i] > 0) { top = i; top_v = v[i]; }
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (depth > 0.0f && bin > 0) {
            const int best = top * 32 + 31 - __clz((int) __ballot_sync(0xffffffffu, top_v > 0u));
            bin = min(bin, max(0, best - (int) ((depth + VDEPTH_DELTA - VDELTA) * VBIN)));
        }
        if (lane == 0)
            vs->thr[c] = bin > 0 ? ((float) (bin - VHIST / 2) / VBIN - VDELTA) * inv_lsc : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
#else
    (void) wq; (void) sc; (void) w_scale; (void) x; (void) y; (void) n_out; (void) vs; (void) col_from; (void) ld_y;
    (void) depth; (void) logit_scale;
    __trap();
#endif
}

__device__ __forceinline__ void emit_vscore_wide_max(float (&vmax_s)[kNvfp4VheadMaxCols][16], int nslabs, int ncols,
                                                     int lane, int orow, int ocol, float logit_scale, VScratch* vs) {
    for (int sl = 0; sl < nslabs; ++sl) {
        const int col = sl * 8 + ocol;
        float vm = (ocol < 8 && col < ncols) ? vmax_s[col][orow] : __int_as_float(0xff800000);
#pragma unroll
        for (int o = 8; o; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, o));
        if ((lane & 15) == 0 && ocol < 8 && col < ncols && vm > __int_as_float(0xff800000)) {
            const int bin = min(VHIST - 1, max(0, (int) floorf(vm * logit_scale * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[col][bin], 1u);
        }
        if (ocol < 8 && col < ncols) vmax_s[col][orow] = __int_as_float(0xff800000);
    }
}

// Approximate scaled logits for 17..kNvfp4VheadMaxCols columns: reads the 2-bit proxy tiles once per block and sweeps
// 8-column slabs over L2-resident x_q8_1, keeping every column bitwise identical to nvfp4_vscore_kernel<N_IN, 1>.
template <int N_IN>
__global__ void __launch_bounds__(v_warps(N_IN) * WARP, 1)
    nvfp4_vscore_wide_kernel(const uint4* __restrict__ wq, const uint4* __restrict__ sc,
                             const float* __restrict__ w_scale, const Q81Block* __restrict__ x, float* __restrict__ y,
                             int n_out, int ncols, VScratch* __restrict__ vs, const int* __restrict__ col_from,
                             int64_t ld_y, float depth, float logit_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int XBLK = v_xblk(N_IN);
    constexpr int VQ = v_quads(N_IN);
    constexpr int WARPS = v_warps(N_IN);
    constexpr int QPW = v_qpw(N_IN);
    constexpr int GPW = v_gpw(N_IN);
    constexpr int THREADS = WARPS * WARP;
    extern __shared__ __align__(16) uint2 xf_dyn[];
    __shared__ float red[WARPS][16][9];
    __shared__ float vmax_s[kNvfp4VheadMaxCols][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    int tile = blockIdx.x;
    uint4 cw[QPW], cs[QPW];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < QPW; ++j) {
            cw[j] = __ldcs(wq + ((size_t) tile * VQ + warp * QPW + j) * 32 + lane);
            cs[j] = __ldcs(sc + ((size_t) tile * VQ + warp * QPW + j) * 8 + g);
        }
    }
    pdl_wait();
    if (col_from != nullptr && *(volatile const int*) col_from >= ncols) return;
    const float gsc = w_scale ? __ldg(w_scale) : 1.0f;
    const int nslabs = (ncols + 7) >> 3;
    const int orow = tid & 15, ocol = tid >> 4;
    for (int sl = 0; sl < nslabs; ++sl) {
        for (int i = tid; i < XBLK * 8; i += THREADS) {
            const int grp = i >> 3, lc = i & 7, col = sl * 8 + lc;
            uint32_t pk = 0u;
            if (col < ncols) {
                const Q81Block* b = x + (size_t) col * XBLK + grp;
                const int* q = reinterpret_cast<const int*>(b->qs);
                int sum = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
                const uint16_t dd_bits = __half_as_ushort(__low2half(b->ds));
                const uint16_t sum_bits = (uint16_t) (int16_t) sum;
                pk = (uint32_t) dd_bits | ((uint32_t) sum_bits << 16);
            }
            reinterpret_cast<uint32_t*>(&xf_dyn[((size_t) sl * XBLK + grp) * 4 + (lc >> 1)])[lc & 1] = pk;
        }
        const int col = sl * 8 + ocol;
        if (ocol < 8 && col < ncols) vmax_s[col][orow] = __int_as_float(0xff800000);
    }
    __syncthreads();
    const int chunk = max(1, n_tiles / VTARGET);
    int sub = 0;
    for (; tile < n_tiles; tile += gridDim.x) {
        const int nt = tile + gridDim.x;
        uint4 nw[QPW], ns[QPW];
        if (nt < n_tiles) {
#pragma unroll
            for (int j = 0; j < QPW; ++j) {
                nw[j] = __ldcs(wq + ((size_t) nt * VQ + warp * QPW + j) * 32 + lane);
                ns[j] = __ldcs(sc + ((size_t) nt * VQ + warp * QPW + j) * 8 + g);
            }
        }
        for (int sl = 0; sl < nslabs; ++sl) {
            const int c0 = sl * 8;
            const int col_g = c0 + g;
            const bool valid_g = col_g < ncols;
            const Q81Block* xg = valid_g ? (x + (size_t) col_g * XBLK + warp * GPW) : nullptr;
            const uint2* xf_sl = xf_dyn + ((size_t) sl * XBLK + warp * GPW) * 4;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < QPW; ++j) {
                const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
                const uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int jj = j * 4 + k;
                    const uint32_t a[4] = {ww[k] & 0x03030303u, (ww[k] >> 2) & 0x03030303u,
                                           (ww[k] >> 4) & 0x03030303u, (ww[k] >> 6) & 0x03030303u};
                    uint32_t b0 = 0u, b1 = 0u;
                    if (valid_g) {
                        const int* q = reinterpret_cast<const int*>(xg[jj].qs);
                        b0 = (uint32_t) __ldg(q + t);
                        b1 = (uint32_t) __ldg(q + 4 + t);
                    }
                    int c[4];
                    mma_s8(c, a, b0, b1);
                    const uint2 pk = xf_sl[jj * 4 + t];
                    const float fx = __half2float(__ushort_as_half((uint16_t) (pk.x & 0xffffu)));
                    const float fy = __half2float(__ushort_as_half((uint16_t) (pk.y & 0xffffu)));
                    const float fz = -1.5f * fx * (float) (int16_t) (pk.x >> 16);
                    const float fw = -1.5f * fy * (float) (int16_t) (pk.y >> 16);
                    const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&ss[k]));
                    acc[0] += s2.x * fmaf(fx, (float) c[0], fz);
                    acc[1] += s2.x * fmaf(fy, (float) c[1], fw);
                    acc[2] += s2.y * fmaf(fx, (float) c[2], fz);
                    acc[3] += s2.y * fmaf(fy, (float) c[3], fw);
                }
            }
            red[warp][g][2 * t] = acc[0];
            red[warp][g][2 * t + 1] = acc[1];
            red[warp][g + 8][2 * t] = acc[2];
            red[warp][g + 8][2 * t + 1] = acc[3];
            __syncthreads();
            if (ocol < 8 && c0 + ocol < ncols) {
                float v = red[0][orow][ocol];
#pragma unroll
                for (int w = 1; w < WARPS; ++w) v += red[w][orow][ocol];
                v *= gsc;
                y[(size_t) (c0 + ocol) * (size_t) ld_y + (size_t) tile * 16 + orow] = v;
                vmax_s[c0 + ocol][orow] = fmaxf(vmax_s[c0 + ocol][orow], v);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < QPW; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
        if (++sub == chunk) {
            emit_vscore_wide_max(vmax_s, nslabs, ncols, lane, orow, ocol, logit_scale, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_vscore_wide_max(vmax_s, nslabs, ncols, lane, orow, ocol, logit_scale, vs);
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float inv_lsc = 1.0f / logit_scale;
    for (int c = warp; c < ncols; c += WARPS) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0, top_v = 0;
        int row = -1, top = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (top < 0 && tot[i] > 0) { top = i; top_v = v[i]; }
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (depth > 0.0f && bin > 0) {
            const int best = top * 32 + 31 - __clz((int) __ballot_sync(0xffffffffu, top_v > 0u));
            bin = min(bin, max(0, best - (int) ((depth + VDEPTH_DELTA - VDELTA) * VBIN)));
        }
        if (lane == 0)
            vs->thr[c] = bin > 0 ? ((float) (bin - VHIST / 2) / VBIN - VDELTA) * inv_lsc : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
#else
    (void) wq; (void) sc; (void) w_scale; (void) x; (void) y; (void) n_out; (void) ncols; (void) vs; (void) col_from;
    (void) ld_y; (void) depth; (void) logit_scale;
    __trap();
#endif
}

// Cooperative 16-warp exact 16-row x up-to-8-column NVFP4_PLANES x BF16 product on BF16 tensor cores
// (mma.sync.m16n8k16).  Activations x_bf16 are read directly via __ldg from L2 cache (no >99 KiB SMEM staging).
// Matches window_gemm_sm89.cuh's e2m1x16_bf16x2_scaled + mma k-slot layout; a row's result is independent of ncols
// and of what other rows/columns are present.
template <int N_IN>
__device__ __forceinline__ void nvfp4_rescore_group16(const uint8_t* __restrict__ codes_base,
                                                      const uint8_t* __restrict__ scales_base,
                                                      const uint16_t* __restrict__ x_bf16, float gsc,
                                                      float* __restrict__ y, int64_t ld_y, int c0, int sc,
                                                      const uint32_t* __restrict__ list, unsigned grp, unsigned n,
                                                      int tid, float* __restrict__ s_part) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NB64 = N_IN / 64;
    constexpr int64_t RB = N_IN / 2;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const unsigned base = grp * 16u;
    const unsigned ia = base + (unsigned) g;
    const unsigned ib = ia + 8u;
    const int row_a = (int) (list[ia < n ? ia : n - 1u] & 0x00ffffffu);
    const int row_b = (int) (list[ib < n ? ib : n - 1u] & 0x00ffffffu);
    const uint8_t* wra = codes_base + (int64_t) row_a * RB;
    const uint8_t* wrb = codes_base + (int64_t) row_b * RB;
    const int64_t sa_line = (int64_t) (row_a >> 7) * NB64;
    const int64_t sb_line = (int64_t) (row_b >> 7) * NB64;
    const int sa_off = (row_a & 31) * 16 + ((row_a & 127) >> 5) * 4 + t;
    const int sb_off = (row_b & 31) * 16 + ((row_b & 127) >> 5) * 4 + t;
    const bool valid_g = g < sc;
    const uint8_t* xg = valid_g ? reinterpret_cast<const uint8_t*>(x_bf16 + (size_t) (c0 + g) * N_IN) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 2
    for (int b = wp; b < NB64; b += 16) {
        const uint2 w0 = __ldg(reinterpret_cast<const uint2*>(wra + b * 32 + t * 8));
        const uint2 w1 = __ldg(reinterpret_cast<const uint2*>(wrb + b * 32 + t * 8));
        const unsigned s0 = __ldg(scales_base + (sa_line + b) * 512 + sa_off);
        const unsigned s1 = __ldg(scales_base + (sb_line + b) * 512 + sb_off);
        unsigned h0[8], h1[8];
        e2m1x16_bf16x2_scaled(w0, s0, h0);
        e2m1x16_bf16x2_scaled(w1, s1, h1);
        uint4 xa = make_uint4(0u, 0u, 0u, 0u), xb = make_uint4(0u, 0u, 0u, 0u);
        if (valid_g) {
            const uint4* xp = reinterpret_cast<const uint4*>(xg + b * 128 + t * 32);
            xa = __ldg(xp);
            xb = __ldg(xp + 1);
        }
        const unsigned xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int s = 0; s < 4; ++s)
            mma_bf16(acc, h0[2 * s], h1[2 * s], h0[2 * s + 1], h1[2 * s + 1], xw[2 * s], xw[2 * s + 1]);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
        s_part[(col * 16 + row) * 17 + wp] = acc[q];
    }
    __syncthreads();
    if (tid < 128) {
        const int row = tid & 15, col = tid >> 4;
        const unsigned idx = base + (unsigned) row;
        if (col < sc && idx < n) {
            const uint32_t entry = list[idx];
            if ((entry >> 24) & (1u << col)) {
                const float* p = s_part + (col * 16 + row) * 17;
                float wv[8];
#pragma unroll
                for (int w = 0; w < 8; ++w) wv[w] = __fadd_rn(p[w], p[8 + w]);
                const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
                const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
                y[(size_t) (c0 + col) * (size_t) ld_y + (size_t) (entry & 0x00ffffffu)] =
                    __fmul_rn(__fadd_rn(r0, r1), gsc);
            }
        }
    }
    __syncthreads();
#else
    (void) codes_base; (void) scales_base; (void) x_bf16; (void) gsc; (void) y; (void) ld_y; (void) c0; (void) sc;
    (void) list; (void) grp; (void) n; (void) tid; (void) s_part;
    __trap();
#endif
}

// Rescore every row at or above its column's threshold in 8-column slabs with 16 warps cooperating per 16-row group.
// Each listed row carries an 8-bit column mask in its top byte so unioned candidates share weight loads while untouched
// columns keep their exact single-column approximate bits.
template <int N_IN>
__global__ void __launch_bounds__(VRESCORE)
    nvfp4_vrescore_kernel(const uint8_t* __restrict__ planes, const float* __restrict__ w_scale,
                          const uint16_t* __restrict__ x_bf16, float* __restrict__ y, int n_out, int ncols,
                          const VScratch* __restrict__ vs, const int* __restrict__ col_from, int64_t ld_y) {
    __shared__ uint32_t list[VLIST];
    __shared__ float s_part[8 * 16 * 17];
    __shared__ float thr[8];
    __shared__ unsigned count;
    const int tid = threadIdx.x, lane = tid & 31;
    pdl_wait();
    const int cf = col_from != nullptr ? max(0, *(volatile const int*) col_from) : 0;
    if (cf >= ncols) return;
    const float gsc = w_scale ? __ldg(w_scale) : 1.0f;
    const uint8_t* scales_base = planes + nvfp4p::scale_offset(n_out, N_IN);
    const int n4 = n_out / 4;
    constexpr int step = VRESCORE;
    for (int c0 = (cf / 8) * 8; c0 < ncols; c0 += 8) {
        const int sc = min(8, ncols - c0);
        const int sc_from = max(0, cf - c0);
        if (tid < sc) thr[tid] = __ldcg(&vs->thr[c0 + tid]);
        if (tid == 0) count = 0u;
        __syncthreads();
        for (int i0 = blockIdx.x * step; i0 < n4; i0 += gridDim.x * step) {
            const int r4 = i0 + tid;
            uint32_t cm0 = 0u, cm1 = 0u, cm2 = 0u, cm3 = 0u;
            if (r4 < n4) {
                for (int col = sc_from; col < sc; ++col) {
                    const float th = thr[col];
                    const float4 v =
                        __ldcg(reinterpret_cast<const float4*>(y + (size_t) (c0 + col) * (size_t) ld_y) + r4);
                    const uint32_t bit = 1u << col;
                    if (v.x >= th) cm0 |= bit;
                    if (v.y >= th) cm1 |= bit;
                    if (v.z >= th) cm2 |= bit;
                    if (v.w >= th) cm3 |= bit;
                }
            }
            const int cnt = (cm0 != 0u) + (cm1 != 0u) + (cm2 != 0u) + (cm3 != 0u);
            int pre = cnt;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, pre, o);
                if (lane >= o) pre += u;
            }
            const int wtot = __shfl_sync(0xffffffffu, pre, 31);
            bool full = false;
            if (wtot > 0) {
                unsigned base = 0;
                if (lane == 31) base = atomicAdd(&count, (unsigned) wtot);
                base = __shfl_sync(0xffffffffu, base, 31);
                full = base + (unsigned) wtot > (unsigned) (VLIST - 4 * step);
                base += (unsigned) (pre - cnt);
                if (cm0 != 0u) list[base++] = (cm0 << 24) | (uint32_t) (4 * r4 + 0);
                if (cm1 != 0u) list[base++] = (cm1 << 24) | (uint32_t) (4 * r4 + 1);
                if (cm2 != 0u) list[base++] = (cm2 << 24) | (uint32_t) (4 * r4 + 2);
                if (cm3 != 0u) list[base++] = (cm3 << 24) | (uint32_t) (4 * r4 + 3);
            }
            if (__syncthreads_or(full) || i0 + gridDim.x * step >= n4) {
                const unsigned n = count;
                const unsigned ng = (n + 15u) >> 4;
                for (unsigned grp = 0u; grp < ng; ++grp)
                    nvfp4_rescore_group16<N_IN>(planes, scales_base, x_bf16, gsc, y, ld_y, c0, sc, list, grp, n, tid,
                                                s_part);
                if (tid == 0) count = 0u;
                __syncthreads();
            }
        }
    }
}

template <int N_IN>
constexpr size_t vscore_wide_smem(int ncols) {
    return (size_t) ((ncols + 7) / 8) * (size_t) v_xblk(N_IN) * 4 * sizeof(uint2);
}
static_assert(vscore_wide_smem<6656>(kNvfp4VheadMaxCols) +
                      sizeof(float) * (v_warps(6656) * 16 * 9 + kNvfp4VheadMaxCols * 16) + 64 <=
                  99u * 1024u,
              "max wide-score total smem must fit within sm_89's 99 KiB opt-in limit");

int cur_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        basalt::log::error("basalt", "nvfp4_vhead: device %d out of range", dev);
        std::abort();
    }
    return dev;
}

std::mutex& vhead_mutex() {
    static std::mutex m;
    return m;
}

int sm_count() {
    static std::atomic<int> sms[64];
    const int dev = cur_device();
    int n = sms[dev].load(std::memory_order_acquire);
    if (n == 0) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        if (n <= 0) n = 1;
        sms[dev].store(n, std::memory_order_release);
    }
    return n;
}

template <int N_IN>
int vscore_grid(int n_out) {
    static std::atomic<int> grid_max[64];
    const int dev = cur_device();
    int gm = grid_max[dev].load(std::memory_order_acquire);
    if (gm == 0) {
        int sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, nvfp4_vscore_kernel<N_IN, 8>, v_warps(N_IN) * WARP, 0);
        gm = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
        grid_max[dev].store(gm, std::memory_order_release);
    }
    const int tiles = n_out / 16;
    return tiles < gm ? tiles : gm;
}

template <int N_IN, int NC>
void vscore_launch(const void* proxy, const float* w_scale, const void* x, float* y, int n_out, int64_t ld_y,
                   VScratch* vs, const int* col_from, cudaStream_t s, float depth, float logit_scale) {
    const unsigned grid = (unsigned) vscore_grid<N_IN>(n_out);
    const uint4* wq = (const uint4*) proxy;
    const uint4* sc = (const uint4*) ((const char*) proxy + vlevels_bytes(N_IN, n_out));
    launch_pdl(nvfp4_vscore_kernel<N_IN, NC>, dim3(grid), dim3(v_warps(N_IN) * WARP), 0, s, wq, sc, w_scale,
               (const Q81Block*) x, y, n_out, vs, col_from, ld_y, depth, logit_scale);
}

template <int N_IN, int NC>
void vscore_2slab_launch(const void* proxy, const float* w_scale, const void* x, float* y, int n_out, int64_t ld_y,
                         VScratch* vs, const int* col_from, cudaStream_t s, float depth, float logit_scale) {
    const unsigned grid = (unsigned) vscore_grid<N_IN>(n_out);
    const uint4* wq = (const uint4*) proxy;
    const uint4* sc = (const uint4*) ((const char*) proxy + vlevels_bytes(N_IN, n_out));
    launch_pdl(nvfp4_vscore_2slab_kernel<N_IN, NC>, dim3(grid), dim3(v_warps(N_IN) * WARP), 0, s, wq, sc, w_scale,
               (const Q81Block*) x, y, n_out, vs, col_from, ld_y, depth, logit_scale);
}

template <int N_IN>
void vscore_wide_launch(const void* proxy, const float* w_scale, const void* x, float* y, int n_out, int64_t ld_y,
                        int ncols, VScratch* vs, const int* col_from, cudaStream_t s, float depth, float logit_scale) {
    const unsigned grid = (unsigned) vscore_grid<N_IN>(n_out);
    const uint4* wq = (const uint4*) proxy;
    const uint4* sc = (const uint4*) ((const char*) proxy + vlevels_bytes(N_IN, n_out));
    launch_pdl(nvfp4_vscore_wide_kernel<N_IN>, dim3(grid), dim3(v_warps(N_IN) * WARP), vscore_wide_smem<N_IN>(ncols),
               s, wq, sc, w_scale, (const Q81Block*) x, y, n_out, ncols, vs, col_from, ld_y, depth, logit_scale);
}

template <int N_IN>
void vscore_dispatch(const void* proxy, const float* w_scale, const void* x_q8_1, float* y, int n_out, int64_t ld_y,
                     int ncols, VScratch* vs, const int* col_from, cudaStream_t s, float depth, float logit_scale) {
    static std::atomic<bool> ready[64];
    const int dev = cur_device();
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(vhead_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            const cudaError_t we = cudaFuncSetAttribute(
                nvfp4_vscore_wide_kernel<N_IN>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int) vscore_wide_smem<N_IN>(kNvfp4VheadMaxCols));
            if (we != cudaSuccess) {
                basalt::log::error("basalt", "nvfp4_vhead: shared-memory opt-in failed: %s", cudaGetErrorString(we));
                std::abort();
            }
            ready[dev].store(true, std::memory_order_release);
        }
    }
    switch (ncols) {
        case 1: vscore_launch<N_IN, 1>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 2: vscore_launch<N_IN, 2>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 3: vscore_launch<N_IN, 3>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 4: vscore_launch<N_IN, 4>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 5: vscore_launch<N_IN, 5>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 6: vscore_launch<N_IN, 6>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 7: vscore_launch<N_IN, 7>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 8: vscore_launch<N_IN, 8>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 9: vscore_2slab_launch<N_IN, 9>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 10: vscore_2slab_launch<N_IN, 10>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 11: vscore_2slab_launch<N_IN, 11>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 12: vscore_2slab_launch<N_IN, 12>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 13: vscore_2slab_launch<N_IN, 13>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 14: vscore_2slab_launch<N_IN, 14>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 15: vscore_2slab_launch<N_IN, 15>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        case 16: vscore_2slab_launch<N_IN, 16>(proxy, w_scale, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth, logit_scale); break;
        default: vscore_wide_launch<N_IN>(proxy, w_scale, x_q8_1, y, n_out, ld_y, ncols, vs, col_from, s, depth, logit_scale); break;
    }
}

template <int N_IN>
void vrescore_launch(const void* planes, const float* w_scale, const uint16_t* x_bf16, float* y, int n_out,
                     int64_t ld_y, int ncols, const VScratch* vs, const int* col_from, cudaStream_t s) {
    const unsigned max_blocks = (unsigned) ((n_out / 4 + VRESCORE - 1) / VRESCORE);
    const unsigned grid = std::max(1u, std::min<unsigned>(2u * (unsigned) sm_count(), max_blocks));
    launch_pdl(nvfp4_vrescore_kernel<N_IN>, dim3(grid), dim3(VRESCORE), 0, s, (const uint8_t*) planes, w_scale,
               x_bf16, y, n_out, ncols, vs, col_from, ld_y);
}

constexpr bool supported_width(int n_in) { return n_in == 6656; }

void vhead_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

bool vhead_args_common(const char* what, const float* y, int n_in, int n_out, int ncols, const void* scratch,
                       int64_t ld_y, int64_t& ld) {
    ld = ld_y == 0 ? (int64_t) n_out : ld_y;
    if (nvfp4_vhead_supported(n_in, n_out, ncols) && y && scratch && ld >= n_out && ld % 4 == 0 &&
        (reinterpret_cast<uintptr_t>(y) & 15) == 0)
        return true;
    basalt::log::error("basalt", "%s: unsupported shape (n_in %d, n_out %d, ld_y %lld, ncols %d)", what, n_in, n_out,
                       (long long) ld_y, ncols);
    return false;
}

}  // namespace

size_t nvfp4_vproxy_bytes(int n_in, int64_t n) {
    if (!supported_width(n_in) || n <= 0 || n % 128 != 0) return 0;
    return vlevels_bytes(n_in, n) + vtiles(n) * (size_t) v_quads(n_in) * 8 * 16;
}

void nvfp4_vproxy_pack(const void* nvfp4_planes, int n_in, int64_t n, void* proxy, void* stream) {
    if (!supported_width(n_in) || n <= 0 || n % 128 != 0 || !nvfp4_planes || !proxy) {
        basalt::log::error("basalt", "nvfp4_vproxy_pack: unsupported shape (n_in %d, rows %lld)", n_in, (long long) n);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    cudaMemsetAsync(proxy, 0, vlevels_bytes(n_in, n), s);
    const int64_t total = n * v_xblk(6656);
    nvfp4_vproxy_pack_kernel<6656><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
        (const uint8_t*) nvfp4_planes, n, (uint32_t*) proxy, (__half*) ((char*) proxy + vlevels_bytes(6656, n)));
    vhead_check("nvfp4_vproxy_pack");
}

void nvfp4_quantize_q8_1_bf16(const uint16_t* x_bf16, void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 32 != 0 || ncols <= 0 || !x_bf16 || !x_q8_1) {
        basalt::log::error("basalt", "nvfp4_quantize_q8_1_bf16: invalid shape (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    const int64_t n_total = (int64_t) n_in * (int64_t) ncols;
    const unsigned blocks = (unsigned) ((n_total + 255) / 256);
    launch_pdl(nvfp4_quantize_q8_1_bf16_kernel, dim3(blocks), dim3(256), 0, (cudaStream_t) stream, x_bf16,
               (Q81Fm*) x_q8_1, n_total);
    vhead_check("nvfp4_quantize_q8_1_bf16");
}

size_t nvfp4_vhead_scratch_bytes() { return sizeof(VScratch); }

bool nvfp4_vhead_supported(int n_in, int n_out, int ncols) {
    return supported_width(n_in) && n_out > 0 && n_out % 128 == 0 && n_out <= (1 << 18) && ncols >= 1 &&
           ncols <= kNvfp4VheadMaxCols;
}

void nvfp4_vhead_score(const void* proxy, const float* w_scale, const void* x_q8_1, float* y, int n_in, int n_out,
                       int ncols, void* scratch, void* stream, const int* col_from, int64_t ld_y, float depth,
                       float logit_scale) {
    int64_t ld = 0;
    if (!proxy || !x_q8_1 || !(logit_scale > 0.0f) ||
        !vhead_args_common("nvfp4_vhead_score", y, n_in, n_out, ncols, scratch, ld_y, ld))
        std::exit(1);
    vscore_dispatch<6656>(proxy, w_scale, x_q8_1, y, n_out, ld, ncols, (VScratch*) scratch, col_from,
                          (cudaStream_t) stream, depth, logit_scale);
    vhead_check("nvfp4_vhead_score");
}

float* nvfp4_vhead_cutoffs(void* scratch) { return static_cast<VScratch*>(scratch)->thr; }

void nvfp4_vhead_rescore(const void* planes, const float* w_scale, const uint16_t* x_bf16, float* y, int n_in,
                         int n_out, int ncols, void* scratch, void* stream, const int* col_from, int64_t ld_y) {
    int64_t ld = 0;
    if (!planes || !x_bf16 || (reinterpret_cast<uintptr_t>(planes) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_bf16) & 15) != 0 ||
        !vhead_args_common("nvfp4_vhead_rescore", y, n_in, n_out, ncols, scratch, ld_y, ld))
        std::exit(1);
    vrescore_launch<6656>(planes, w_scale, x_bf16, y, n_out, ld, ncols, (const VScratch*) scratch, col_from,
                          (cudaStream_t) stream);
    vhead_check("nvfp4_vhead_rescore");
}

void nvfp4_vhead(const void* proxy, const void* planes, const float* w_scale, const void* x_q8_1,
                 const uint16_t* x_bf16, float* y, int n_in, int n_out, int ncols, void* scratch, void* stream,
                 const int* col_from, int64_t ld_y, float depth, float logit_scale) {
    if (!planes || !x_bf16) {
        basalt::log::error("basalt", "nvfp4_vhead: missing planes or x_bf16");
        std::exit(1);
    }
    nvfp4_vhead_score(proxy, w_scale, x_q8_1, y, n_in, n_out, ncols, scratch, stream, col_from, ld_y, depth,
                      logit_scale);
    nvfp4_vhead_rescore(planes, w_scale, x_bf16, y, n_in, n_out, ncols, scratch, stream, col_from, ld_y);
}

}  // namespace basalt::kernels
