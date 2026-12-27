// tests/kernels/nvfp4_vhead_parity.cpp - standalone parity and microbench for the two-stage NVFP4_PLANES verify head
// (nvfp4_vhead) against wgemm::gemm(Format::Nvfp4) and a CPU reference for Muse Glimmer 1.5 (n_in = 6656):
//   - proxy pack vs CPU fit_group<true> (including all-zero groups, no NaN/underflow);
//   - nvfp4_quantize_q8_1_bf16 vs dense_ops::to_f32 + native_quantize_q8_1 bit-for-bit (including edge values);
//   - rescore accuracy (max_rel <= 1e-4) vs wg::gemm(Nvfp4) across w_scale = {0.03f, 7.5e-6f};
//   - top-64 recall (0 misses) and argmax match on both spread and flat column sets;
//   - untouched rows preserve the single-column proxy score bitwise;
//   - width invariance across ncols in {1, 2, 4, 8, 9, 16, 32, 64};
//   - col_from (partial discard and full discard leaving sentinel y untouched and scratch clean);
//   - ld_y > n_out stride check (gap untouched) and depth check;
//   - cold L2-flushed microbench of wg::gemm(Nvfp4) vs nvfp4_vhead (Stage 1 + Stage 2 breakdown).
//
// Usage: nvfp4_vhead_parity [rows] [iters] [n_in] [spread|flat]    (iters 0: no microbench)
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/nvfp4_vhead.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;
namespace nvfp4p = basalt::kernels::nvfp4p;
namespace wg = basalt::kernels::wgemm;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

float e2m1_cpu(uint8_t c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float m = kMag[c & 7u];
    return (c & 8u) ? -m : m;
}

float ue4m3_cpu(uint8_t b) {
    // Positive finite E4M3 (0x00..0x7E)
    const int exp = (b >> 3) & 0x0f;
    const int man = b & 0x07;
    if (exp == 0) return std::ldexp((float) man, -9);
    if (exp == 15 && man == 7) return 0.0f;
    return std::ldexp((float) (8 + man), exp - 10);
}

uint8_t f32_to_ue4m3_cpu(float v) {
    const float av = std::min(448.0f, std::max(0.0f, v));
    if (av < 0.0009765625f) return 0u;
    uint32_t bits = 0u;
    std::memcpy(&bits, &av, sizeof(bits));
    const int e_unb = (int) ((bits >> 23) & 0xffu) - 127;
    if (e_unb < -6) {
        const int man = std::min(7, std::max(0, (int) std::lround(std::ldexp(av, 9))));
        return (uint8_t) man;
    }
    const int e4 = e_unb + 7;
    const int man = (int) (((bits >> 20) & 7u) + ((bits >> 19) & 1u));
    int code = (e4 << 3) + man;
    if (code > 126) code = 126;
    return (uint8_t) code;
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t b = 0u;
    std::memcpy(&b, &f, sizeof(b));
    if ((b & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((b >> 16) | 0x0040u);
    const uint32_t lsb = (b >> 16) & 1u;
    b += 0x7fffu + lsb;
    return (uint16_t) (b >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t b = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

float f16_bits_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

int level_cpu(float w, float sh) {
    return std::min(3, std::max(0, (int) std::floor(w / sh + 2.0f)));
}

void fit_group_unshrink_cpu(const float* w, uint16_t& hs_bits, float& sh_out) {
    float amax = 0.0f;
    for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[l]));
    if (amax == 0.0f) {
        hs_bits = f32_to_f16_bits(0.0f);
        sh_out = 0.0f;
        return;
    }
    float best_s = amax / 1.5f, best_e = std::numeric_limits<float>::infinity();
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const float sh = f16_bits_to_f32(f32_to_f16_bits(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) level_cpu(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    uint16_t hs = f32_to_f16_bits(best_s);
    const float sh = f16_bits_to_f32(hs);
    sh_out = sh;
    float ww = 0.0f, wr = 0.0f;
    for (int l = 0; l < 32; ++l) {
        const float r = ((float) level_cpu(w[l], sh) - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
    }
    if (wr > 0.0f) hs = f32_to_f16_bits(sh * std::sqrt(ww / wr));
    hs_bits = hs;
}

uint8_t quant_e2m1_cpu(float v) {
    static constexpr float kMid[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    const uint8_t s = v < 0.0f ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t c = 0u;
    for (int i = 0; i < 7; ++i) c += (a >= kMid[i]);
    return s | c;
}

void fill_planes_matrix(std::vector<uint8_t>& planes, int64_t rows, int n_in, float w_std, uint32_t seed) {
    // Realistic Gaussian weights quantized per 16-element NVFP4 group (matches mx_vhead_parity's Gaussian distribution).
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, w_std);
    planes.assign(nvfp4p::bytes(rows, n_in), 0u);
    const size_t sc_off = nvfp4p::scale_offset(rows, n_in);
    float grp[16];
    for (int64_t r = 0; r < rows; ++r) {
        uint8_t* rc = planes.data() + (size_t) r * (size_t) (n_in / 2);
        for (int g = 0; g < n_in / 16; ++g) {
            float amax = 1e-6f;
            for (int l = 0; l < 16; ++l) {
                grp[l] = nd(rng);
                amax = std::max(amax, std::fabs(grp[l]));
            }
            const uint8_t sb = std::max<uint8_t>(1u, f32_to_ue4m3_cpu(amax / 6.0f));
            planes[sc_off + (size_t) nvfp4p::scale_index(r, g, n_in)] = sb;
            const float inv_d = 1.0f / ue4m3_cpu(sb);
            for (int b = 0; b < 8; ++b) {
                const uint8_t c0 = quant_e2m1_cpu(grp[2 * b] * inv_d);
                const uint8_t c1 = quant_e2m1_cpu(grp[2 * b + 1] * inv_d);
                rc[g * 8 + b] = (uint8_t) (c0 | (c1 << 4));
            }
        }
    }
    // Force a couple of all-zero 32-weight groups in row 0 and row 15 to verify no NaN / 0-scale handling.
    std::memset(planes.data(), 0, 16);
    planes[sc_off + (size_t) nvfp4p::scale_index(0, 0, n_in)] = 0u;
    planes[sc_off + (size_t) nvfp4p::scale_index(0, 1, n_in)] = 0u;
    if (rows > 15) {
        std::memset(planes.data() + 15 * (size_t) (n_in / 2) + 16, 0, 16);
        planes[sc_off + (size_t) nvfp4p::scale_index(15, 2, n_in)] = 0u;
        planes[sc_off + (size_t) nvfp4p::scale_index(15, 3, n_in)] = 0u;
        // Small non-zero UE4M3 scale (0.0625) to ensure unscaled proxy packing avoids FP16 underflow even when w_scale is tiny.
        planes[sc_off + (size_t) nvfp4p::scale_index(1, 0, n_in)] = f32_to_ue4m3_cpu(0.0625f);
    }
}

void test_proxy_pack(const std::vector<uint8_t>& h_planes, const std::vector<uint8_t>& h_proxy, int64_t rows,
                     int n_in) {
    const int xblk = n_in / 32;
    const int vq = n_in / 128;
    const size_t lv_bytes = (size_t) (rows / 16) * (size_t) vq * 32 * 16;
    const uint32_t* wq = reinterpret_cast<const uint32_t*>(h_proxy.data());
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(h_proxy.data() + lv_bytes);
    const uint8_t* codes = h_planes.data();
    const uint8_t* scales = h_planes.data() + nvfp4p::scale_offset(rows, n_in);

    // Check first 16 tiles, last tile, and strided tiles across the matrix so even 202112 rows runs fast.
    std::vector<int64_t> check_tiles;
    const int64_t n_tiles = rows / 16;
    for (int64_t t = 0; t < std::min<int64_t>(n_tiles, 16); ++t) check_tiles.push_back(t);
    for (int64_t t = 16; t < n_tiles - 1; t += std::max<int64_t>(1, n_tiles / 16)) check_tiles.push_back(t);
    if (n_tiles > 16) check_tiles.push_back(n_tiles - 1);

    int64_t lv_bad = 0, sc_bad = 0, sc_zero_underflow = 0;
    for (int64_t tile : check_tiles) {
        for (int rr = 0; rr < 16; ++rr) {
            const int64_t row = tile * 16 + rr;
            const int gg = rr & 7, hi8 = rr >> 3;
            for (int g = 0; g < xblk; ++g) {
                const uint8_t* rc = codes + (size_t) row * (size_t) (n_in / 2) + (size_t) g * 16;
                float w[32];
                bool any_nz = false;
                for (int sub = 0; sub < 2; ++sub) {
                    const float d = ue4m3_cpu(scales[nvfp4p::scale_index(row, 2 * g + sub, n_in)]);
                    const uint8_t* qc = rc + sub * 8;
                    for (int b = 0; b < 8; ++b) {
                        const uint8_t q = qc[b];
                        const float v0 = d * e2m1_cpu(q & 0x0fu);
                        const float v1 = d * e2m1_cpu(q >> 4);
                        w[sub * 16 + 2 * b] = v0;
                        w[sub * 16 + 2 * b + 1] = v1;
                        if (v0 != 0.0f || v1 != 0.0f) any_nz = true;
                    }
                }
                uint16_t hs = 0;
                float sh = 0.0f;
                fit_group_unshrink_cpu(w, hs, sh);
                const int quad = g / 4, kk = g % 4;
                const uint16_t got_hs = sc[((((size_t) tile * vq + quad) * 8 + gg) * 4 + kk) * 2 + hi8];
                if (any_nz && got_hs == 0u) ++sc_zero_underflow;
                if (got_hs != hs) ++sc_bad;
                for (int t = 0; t < 4; ++t) {
                    uint32_t exp_bits = 0u;
                    for (int half = 0; half < 2; ++half)
                        for (int bb = 0; bb < 4; ++bb) {
                            const int lvl = sh > 0.0f ? level_cpu(w[16 * half + 4 * t + bb], sh) : 0;
                            exp_bits |= (uint32_t) lvl << (8 * bb + 2 * (2 * half + hi8));
                        }
                    const uint32_t mask = (0x03030303u << (2 * hi8)) | (0x03030303u << (2 * (2 + hi8)));
                    const uint32_t got_w = wq[(((size_t) tile * vq + quad) * 32 + gg * 4 + t) * 4 + kk] & mask;
                    if (got_w != exp_bits) ++lv_bad;
                }
            }
        }
    }
    std::printf("proxy_pack: checked %zu tiles  lv_bad=%lld sc_bad=%lld underflow=%lld  %s\n", check_tiles.size(),
                (long long) lv_bad, (long long) sc_bad, (long long) sc_zero_underflow,
                (lv_bad || sc_bad || sc_zero_underflow) ? "FAIL" : "OK");
    if (lv_bad || sc_bad || sc_zero_underflow) std::exit(1);
}

void test_quant_bf16_parity(int n_in, cudaStream_t s) {
    const int widths[] = {1, 4, 8, 13, 32, 64};
    std::mt19937 rng(12345u);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    const int max_nc = 64;
    const size_t n_elems = (size_t) max_nc * (size_t) n_in;
    std::vector<uint16_t> h_bf16(n_elems);
    for (size_t i = 0; i < n_elems; ++i) h_bf16[i] = f32_to_bf16_rn(nd(rng));
    // Edge blocks in column 0: zeros, -0.0, huge (> 65504 sum clamping), tiny values.
    for (int j = 0; j < 32; ++j) h_bf16[j] = 0x0000u;
    h_bf16[0] = 0x8000u;
    for (int j = 0; j < 32; ++j) h_bf16[32 + j] = f32_to_bf16_rn(5000.0f);
    for (int j = 0; j < 32; ++j) h_bf16[64 + j] = f32_to_bf16_rn((j & 1) ? -1.0e-5f : 1.0e-5f);
    for (int j = 0; j < 32; ++j) h_bf16[96 + j] = f32_to_bf16_rn(1.0e7f);

    uint16_t* d_bf16 = nullptr;
    float* d_f32 = nullptr;
    void* d_ref = nullptr;
    void* d_got = nullptr;
    const size_t qbytes = k::native_q8_1_bytes(n_in, max_nc);
    ck(cudaMalloc(&d_bf16, n_elems * sizeof(uint16_t)), "qtest d_bf16");
    ck(cudaMalloc(&d_f32, n_elems * sizeof(float)), "qtest d_f32");
    ck(cudaMalloc(&d_ref, qbytes), "qtest d_ref");
    ck(cudaMalloc(&d_got, qbytes), "qtest d_got");
    ck(cudaMemcpy(d_bf16, h_bf16.data(), n_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "qtest h2d");

    long bad = 0;
    for (int nc : widths) {
        const size_t b = k::native_q8_1_bytes(n_in, nc);
        ck(cudaMemsetAsync(d_ref, 0xaa, b, s), "qtest zero ref");
        ck(cudaMemsetAsync(d_got, 0x55, b, s), "qtest zero got");
        k::to_f32(d_bf16, d_f32, (int64_t) nc * n_in, s);
        k::native_quantize_q8_1(d_f32, d_ref, n_in, nc, s);
        k::nvfp4_quantize_q8_1_bf16(d_bf16, d_got, n_in, nc, s);
        ck(cudaStreamSynchronize(s), "qtest sync");
        std::vector<uint8_t> h_ref(b), h_got(b);
        ck(cudaMemcpy(h_ref.data(), d_ref, b, cudaMemcpyDeviceToHost), "qtest d2h ref");
        ck(cudaMemcpy(h_got.data(), d_got, b, cudaMemcpyDeviceToHost), "qtest d2h got");
        if (std::memcmp(h_ref.data(), h_got.data(), b) != 0) {
            size_t diffs = 0;
            for (size_t i = 0; i < b; ++i) diffs += (h_ref[i] != h_got[i]);
            std::fprintf(stderr, "quant_bf16 T=%d: %zu byte diffs\n", nc, diffs);
            bad += (long) diffs;
        }
    }
    std::printf("quantize_q8_1_bf16: bit-for-bit across 6 widths  bad=%ld  %s\n", bad, bad ? "FAIL" : "OK");
    ck(cudaFree(d_got), "free d_got");
    ck(cudaFree(d_ref), "free d_ref");
    ck(cudaFree(d_f32), "free d_f32");
    ck(cudaFree(d_bf16), "free d_bf16");
    if (bad) std::exit(1);
}

bool bits_eq(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

int run_scale_case(float w_scale, float logit_scale, int rows, int n_in, int iters, const std::string& only,
                   cudaStream_t s) {
    int fail = 0;
    std::printf("\n=== w_scale=%.6g  logit_scale=%.6g  rows=%d  n_in=%d ===\n", w_scale, logit_scale, rows, n_in);

    // Choose Gaussian weight std so unscaled weights stay well inside [0, 2688] while final scaled logits
    // (raw * logit_scale) have realistic LLM head spread (sd ~ 4.0, matching mx_vhead_parity).
    const bool tiny_scale = w_scale < 1.0e-3f;
    const float w_std = tiny_scale ? 600.0f : 1.6f;
    // Calibrate activation std so actual scaled logits have sd ~ 3.5 (matching realistic LLM head spread).
    const float x_std = (3.5f / logit_scale) / (w_scale * w_std * std::sqrt((float) n_in));

    std::vector<uint8_t> h_planes;
    fill_planes_matrix(h_planes, rows, n_in, w_std, tiny_scale ? 2026u : (logit_scale < 0.5f ? 31415u : 42u));

    const size_t proxy_bytes = k::nvfp4_vproxy_bytes(n_in, rows);
    const size_t scratch_bytes = k::nvfp4_vhead_scratch_bytes();
    const int max_nc = 64;

    uint8_t* d_planes = nullptr;
    void* d_proxy = nullptr;
    void* d_scratch = nullptr;
    float* d_wscale = nullptr;
    uint16_t* d_xbf16 = nullptr;
    void* d_xq = nullptr;
    float *d_yref = nullptr, *d_yscore = nullptr, *d_yv = nullptr, *d_y1 = nullptr, *d_ys = nullptr;
    int* d_cf = nullptr;
    void* d_flush = nullptr;

    ck(cudaMalloc(&d_planes, h_planes.size()), "d_planes");
    ck(cudaMalloc(&d_proxy, proxy_bytes), "d_proxy");
    ck(cudaMalloc(&d_scratch, scratch_bytes), "d_scratch");
    ck(cudaMalloc(&d_wscale, sizeof(float)), "d_wscale");
    ck(cudaMalloc(&d_xbf16, (size_t) max_nc * (size_t) n_in * sizeof(uint16_t)), "d_xbf16");
    ck(cudaMalloc(&d_xq, k::native_q8_1_bytes(n_in, max_nc)), "d_xq");
    const size_t y_stride_pad = (size_t) rows + 256u;
    ck(cudaMalloc(&d_yref, (size_t) max_nc * (size_t) rows * sizeof(float)), "d_yref");
    ck(cudaMalloc(&d_yscore, (size_t) max_nc * (size_t) rows * sizeof(float)), "d_yscore");
    ck(cudaMalloc(&d_yv, (size_t) max_nc * (size_t) rows * sizeof(float)), "d_yv");
    ck(cudaMalloc(&d_y1, (size_t) rows * sizeof(float)), "d_y1");
    ck(cudaMalloc(&d_ys, (size_t) max_nc * y_stride_pad * sizeof(float)), "d_ys");
    ck(cudaMalloc(&d_cf, sizeof(int)), "d_cf");
    ck(cudaMalloc(&d_flush, 256u << 20), "d_flush");

    ck(cudaMemcpy(d_planes, h_planes.data(), h_planes.size(), cudaMemcpyHostToDevice), "planes h2d");
    ck(cudaMemcpy(d_wscale, &w_scale, sizeof(float), cudaMemcpyHostToDevice), "w_scale h2d");
    ck(cudaMemset(d_scratch, 0, scratch_bytes), "scratch zero");

    k::nvfp4_vproxy_pack(d_planes, n_in, rows, d_proxy, s);
    ck(cudaStreamSynchronize(s), "pack sync");

    std::vector<uint8_t> h_proxy(proxy_bytes);
    ck(cudaMemcpy(h_proxy.data(), d_proxy, proxy_bytes, cudaMemcpyDeviceToHost), "proxy d2h");
    test_proxy_pack(h_planes, h_proxy, rows, n_in);

    // Prepare window_gemm reference workspace.
    wg::Call wc{};
    wc.fmt = wg::Format::Nvfp4;
    wc.K = n_in;
    wc.n = 1;
    wc.epi = wg::Epilogue::Store;
    wc.m[0].w = d_planes;
    wc.m[0].rows = rows;
    wc.m[0].scale = d_wscale;
    wc.m[0].y = d_yref;
    wc.m[0].ld_y = rows;
    size_t pfloats = 0, tcount = 0;
    wg::workspace_need(wc, pfloats, tcount);
    wg::Workspace ws{};
    ws.partial_floats = pfloats;
    ws.tickets_n = tcount;
    ck(cudaMalloc(&ws.partial, std::max<size_t>(1, pfloats) * sizeof(float)), "ws.partial");
    ck(cudaMalloc(&ws.tickets, std::max<size_t>(1, tcount) * sizeof(int32_t)), "ws.tickets");
    ck(cudaMemset(ws.tickets, 0, std::max<size_t>(1, tcount) * sizeof(int32_t)), "ws.tickets zero");

    cudaEvent_t e0, e1, e2;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    ck(cudaEventCreate(&e2), "e2");

    const size_t xcol_q = k::native_q8_1_bytes(n_in, 1);
    const int widths[] = {1, 2, 4, 8, 9, 15, 16, 17, 32, 64};

    auto run_set = [&](const char* name, const float scales[8]) {
        std::mt19937 rng(tiny_scale ? 9991u : 7771u);
        std::normal_distribution<float> nd(0.0f, x_std);
        std::vector<uint16_t> h_x((size_t) max_nc * (size_t) n_in);
        for (int c = 0; c < max_nc; ++c) {
            const float cs = scales[c & 7];
            for (int j = 0; j < n_in; ++j) h_x[(size_t) c * (size_t) n_in + j] = f32_to_bf16_rn(nd(rng) * cs);
        }
        ck(cudaMemcpy(d_xbf16, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "x h2d");
        k::nvfp4_quantize_q8_1_bf16(d_xbf16, d_xq, n_in, max_nc, s);
        ck(cudaStreamSynchronize(s), "qx sync");

        for (int nc : widths) {
            // Exact reference via window_gemm(Nvfp4).
            wg::gemm(wc, d_xbf16, nc, ws, s);
            // Stage 1 alone (to know exact proxy logits & cutoffs).
            k::nvfp4_vhead_score(d_proxy, d_wscale, d_xq, d_yscore, n_in, rows, nc, d_scratch, s, nullptr, 0, 0.0f,
                                 logit_scale);
            ck(cudaStreamSynchronize(s), "ref+score sync");
            std::vector<float> h_thr(k::kNvfp4VheadMaxCols);
            ck(cudaMemcpy(h_thr.data(), k::nvfp4_vhead_cutoffs(d_scratch), h_thr.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "thr d2h");
            // Full two-stage nvfp4_vhead.
            k::nvfp4_vhead(d_proxy, d_planes, d_wscale, d_xq, d_xbf16, d_yv, n_in, rows, nc, d_scratch, s, nullptr, 0,
                           0.0f, logit_scale);
            ck(cudaStreamSynchronize(s), "vhead sync");

            const size_t total = (size_t) nc * (size_t) rows;
            std::vector<float> h_ref(total), h_sc(total), h_v(total);
            ck(cudaMemcpy(h_ref.data(), d_yref, total * sizeof(float), cudaMemcpyDeviceToHost), "yref d2h");
            ck(cudaMemcpy(h_sc.data(), d_yscore, total * sizeof(float), cudaMemcpyDeviceToHost), "yscore d2h");
            ck(cudaMemcpy(h_v.data(), d_yv, total * sizeof(float), cudaMemcpyDeviceToHost), "yv d2h");

            double max_rel = 0.0, max_abs = 0.0;
            long missed = 0, argmax_bad = 0, non_resc_bad = 0, resc_total = 0;
            std::vector<int> idx(rows);
            for (int c = 0; c < nc; ++c) {
                const size_t o = (size_t) c * (size_t) rows;
                const float th = h_thr[c];
                int am_ref = 0, am_v = 0;
                for (int r = 0; r < rows; ++r) {
                    const float rv = h_ref[o + r];
                    const float sv = h_sc[o + r];
                    const float vv = h_v[o + r];
                    if (rv > h_ref[o + am_ref]) am_ref = r;
                    if (vv > h_v[o + am_v]) am_v = r;
                    if (sv >= th) {
                        ++resc_total;
                        const double da = std::fabs((double) vv - (double) rv);
                        const double dr = da / std::max(1.0, std::fabs((double) rv));
                        max_abs = std::max(max_abs, da);
                        max_rel = std::max(max_rel, dr);
                    } else if (!bits_eq(vv, sv)) {
                        ++non_resc_bad;
                    }
                }
                if (am_ref != am_v) ++argmax_bad;
                std::iota(idx.begin(), idx.end(), 0);
                const int topk = std::min(64, rows);
                std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                                  [&](int a, int b) { return h_ref[o + a] > h_ref[o + b]; });
                for (int t = 0; t < topk; ++t) {
                    if (h_sc[o + idx[t]] < th) ++missed;
                }
            }
            const double avg_exact = (double) resc_total / (double) nc;

            // Width invariance: every column matches single-column call bitwise.
            long width_bad = 0;
            for (int c = 0; c < nc; ++c) {
                k::nvfp4_vhead(d_proxy, d_planes, d_wscale, static_cast<const uint8_t*>(d_xq) + (size_t) c * xcol_q,
                               d_xbf16 + (size_t) c * n_in, d_y1, n_in, rows, 1, d_scratch, s, nullptr, 0, 0.0f,
                               logit_scale);
                ck(cudaStreamSynchronize(s), "w1 sync");
                std::vector<float> h1(rows);
                ck(cudaMemcpy(h1.data(), d_y1, (size_t) rows * sizeof(float), cudaMemcpyDeviceToHost), "y1 d2h");
                const size_t o = (size_t) c * (size_t) rows;
                for (int r = 0; r < rows; ++r)
                    if (!bits_eq(h_v[o + r], h1[r])) ++width_bad;
            }

            // col_from partial & full discard check.
            long skip_bad = 0;
            if (nc >= 2) {
                const int cf = nc / 2;
                ck(cudaMemcpy(d_cf, &cf, sizeof(int), cudaMemcpyHostToDevice), "cf h2d");
                k::nvfp4_vhead(d_proxy, d_planes, d_wscale, d_xq, d_xbf16, d_yref, n_in, rows, nc, d_scratch, s, d_cf,
                               0, 0.0f, logit_scale);
                ck(cudaStreamSynchronize(s), "cf partial sync");
                std::vector<float> hc(total);
                ck(cudaMemcpy(hc.data(), d_yref, total * sizeof(float), cudaMemcpyDeviceToHost), "cf d2h");
                for (int c = 0; c < nc; ++c) {
                    const size_t o = (size_t) c * (size_t) rows;
                    const std::vector<float>& exp = (c < cf) ? h_sc : h_v;
                    for (int r = 0; r < rows; ++r)
                        if (!bits_eq(hc[o + r], exp[o + r])) ++skip_bad;
                }
                const int cf_all = nc;
                ck(cudaMemcpy(d_cf, &cf_all, sizeof(int), cudaMemcpyHostToDevice), "cf all h2d");
                std::vector<float> sent(total, -12345.0f);
                ck(cudaMemcpy(d_yref, sent.data(), total * sizeof(float), cudaMemcpyHostToDevice), "sent h2d");
                k::nvfp4_vhead(d_proxy, d_planes, d_wscale, d_xq, d_xbf16, d_yref, n_in, rows, nc, d_scratch, s, d_cf,
                               0, 0.0f, logit_scale);
                ck(cudaStreamSynchronize(s), "cf all sync");
                ck(cudaMemcpy(hc.data(), d_yref, total * sizeof(float), cudaMemcpyDeviceToHost), "cf all d2h");
                for (size_t i = 0; i < total; ++i)
                    if (!bits_eq(hc[i], -12345.0f)) ++skip_bad;
                // Follow-up normal call must still be exact.
                k::nvfp4_vhead(d_proxy, d_planes, d_wscale, d_xq, d_xbf16, d_yref, n_in, rows, nc, d_scratch, s,
                               nullptr, 0, 0.0f, logit_scale);
                ck(cudaStreamSynchronize(s), "cf after sync");
                ck(cudaMemcpy(hc.data(), d_yref, total * sizeof(float), cudaMemcpyDeviceToHost), "cf after d2h");
                for (size_t i = 0; i < total; ++i)
                    if (!bits_eq(hc[i], h_v[i])) ++skip_bad;
            }

            // ld_y > rows stride check (gap untouched).
            long stride_bad = 0;
            {
                const int64_t ld = (int64_t) y_stride_pad;
                std::vector<float> sbuf((size_t) nc * (size_t) ld, 777.0f);
                ck(cudaMemcpy(d_ys, sbuf.data(), sbuf.size() * sizeof(float), cudaMemcpyHostToDevice), "ys h2d");
                k::nvfp4_vhead(d_proxy, d_planes, d_wscale, d_xq, d_xbf16, d_ys, n_in, rows, nc, d_scratch, s, nullptr,
                               ld, 0.0f, logit_scale);
                ck(cudaStreamSynchronize(s), "ys sync");
                ck(cudaMemcpy(sbuf.data(), d_ys, sbuf.size() * sizeof(float), cudaMemcpyDeviceToHost), "ys d2h");
                for (int c = 0; c < nc; ++c) {
                    const size_t os = (size_t) c * (size_t) ld, ov = (size_t) c * (size_t) rows;
                    for (int r = 0; r < rows; ++r)
                        if (!bits_eq(sbuf[os + r], h_v[ov + r])) ++stride_bad;
                    for (int64_t r = rows; r < ld; ++r)
                        if (!bits_eq(sbuf[os + r], 777.0f)) ++stride_bad;
                }
            }

            // depth check on all columns (depth is in scaled logit units).
            long depth_bad = 0;
            {
                const float dep = 4.0f;
                k::nvfp4_vhead_score(d_proxy, d_wscale, d_xq, d_yscore, n_in, rows, nc, d_scratch, s, nullptr, 0, dep,
                                     logit_scale);
                ck(cudaStreamSynchronize(s), "depth score sync");
                ck(cudaMemcpy(h_thr.data(), k::nvfp4_vhead_cutoffs(d_scratch), h_thr.size() * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "depth thr d2h");
                for (int c = 0; c < nc; ++c) {
                    const size_t o = (size_t) c * (size_t) rows;
                    float best = h_ref[o];
                    for (int r = 1; r < rows; ++r) best = std::max(best, h_ref[o + r]);
                    for (int r = 0; r < rows; ++r)
                        if ((h_ref[o + r] - best) * logit_scale >= -dep && h_sc[o + r] < h_thr[c]) ++depth_bad;
                }
            }

            // Cold L2-flushed microbench.
            double us_wg = 0.0, us_s1 = 0.0, us_s2 = 0.0, us_tot = 0.0;
            if (iters > 0) {
                for (int it = 0; it < iters; ++it) {
                    ck(cudaMemsetAsync(d_flush, it, 256u << 20, s), "flush wg");
                    ck(cudaEventRecord(e0, s), "e0 wg");
                    wg::gemm(wc, d_xbf16, nc, ws, s);
                    ck(cudaEventRecord(e1, s), "e1 wg");
                    ck(cudaEventSynchronize(e1), "sync wg");
                    float ms = 0.0f;
                    ck(cudaEventElapsedTime(&ms, e0, e1), "el wg");
                    us_wg += 1e3 * ms;

                    ck(cudaMemsetAsync(d_flush, it ^ 0x55, 256u << 20, s), "flush v");
                    ck(cudaEventRecord(e0, s), "e0 s1");
                    k::nvfp4_vhead_score(d_proxy, d_wscale, d_xq, d_yv, n_in, rows, nc, d_scratch, s, nullptr, 0, 0.0f,
                                         logit_scale);
                    ck(cudaEventRecord(e1, s), "e1 s1/s2");
                    k::nvfp4_vhead_rescore(d_planes, d_wscale, d_xbf16, d_yv, n_in, rows, nc, d_scratch, s);
                    ck(cudaEventRecord(e2, s), "e2 s2");
                    ck(cudaEventSynchronize(e2), "sync v");
                    float ms1 = 0.0f, ms2 = 0.0f;
                    ck(cudaEventElapsedTime(&ms1, e0, e1), "el s1");
                    ck(cudaEventElapsedTime(&ms2, e1, e2), "el s2");
                    us_s1 += 1e3 * ms1;
                    us_s2 += 1e3 * ms2;
                    us_tot += 1e3 * (ms1 + ms2);
                }
                us_wg /= iters;
                us_s1 /= iters;
                us_s2 /= iters;
                us_tot /= iters;
            }

            const bool no_prune = std::strcmp(name, "spread") == 0 && rows >= 4096 && avg_exact >= 0.5 * rows;
            const bool bad = missed || argmax_bad || non_resc_bad || width_bad || skip_bad || stride_bad ||
                             depth_bad || no_prune || max_rel > 1.0e-4;
            std::printf(
                "%-6s T=%-2d  exact=%7.0f (%4.1f%%)  miss=%ld am=%ld nr=%ld wb=%ld sk=%ld st=%ld dp=%ld  "
                "rel=%.2e  wgemm=%6.0f us  vhead=%6.0f us (s1=%5.0f s2=%5.0f)  x%.2f  %s\n",
                name, nc, avg_exact, 100.0 * avg_exact / rows, missed, argmax_bad, non_resc_bad, width_bad, skip_bad,
                stride_bad, depth_bad, max_rel, us_wg, us_tot, us_s1, us_s2, us_tot > 0.0 ? us_wg / us_tot : 0.0,
                bad ? "FAIL" : "OK");
            if (bad) {
                std::fprintf(stderr, "  max_abs=%.6g max_rel=%.6g no_prune=%d\n", max_abs, max_rel, no_prune ? 1 : 0);
                fail = 1;
            }
        }
    };

    const float spread_scale[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const float flat_scale[8] = {1.0f, 0.05f, 1.0f, 0.02f, 1.0f, 0.1f, 0.05f, 1.0f};
    if (only.empty() || only == "spread") run_set("spread", spread_scale);
    if (only.empty() || only == "flat") run_set("flat", flat_scale);

    ck(cudaEventDestroy(e2), "free e2");
    ck(cudaEventDestroy(e1), "free e1");
    ck(cudaEventDestroy(e0), "free e0");
    ck(cudaFree(ws.tickets), "free ws.tickets");
    ck(cudaFree(ws.partial), "free ws.partial");
    ck(cudaFree(d_flush), "free d_flush");
    ck(cudaFree(d_cf), "free d_cf");
    ck(cudaFree(d_ys), "free d_ys");
    ck(cudaFree(d_y1), "free d_y1");
    ck(cudaFree(d_yv), "free d_yv");
    ck(cudaFree(d_yscore), "free d_yscore");
    ck(cudaFree(d_yref), "free d_yref");
    ck(cudaFree(d_xq), "free d_xq");
    ck(cudaFree(d_xbf16), "free d_xbf16");
    ck(cudaFree(d_wscale), "free d_wscale");
    ck(cudaFree(d_scratch), "free d_scratch");
    ck(cudaFree(d_proxy), "free d_proxy");
    ck(cudaFree(d_planes), "free d_planes");
    return fail;
}

}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 65536;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 5;
    const int n_in = argc > 3 ? std::atoi(argv[3]) : 6656;
    const std::string only = argc > 4 ? argv[4] : "";

    if (!k::nvfp4_vhead_supported(n_in, rows, 1)) {
        std::fprintf(stderr, "unsupported shape: n_in=%d rows=%d\n", n_in, rows);
        return 2;
    }

    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream create");

    test_quant_bf16_parity(n_in, s);

    int fail = 0;
    fail |= run_scale_case(0.03f, 1.0f, rows, n_in, iters, only, s);
    fail |= run_scale_case(7.5e-6f, 1.0f, rows, n_in, iters, only, s);
    fail |= run_scale_case(0.03f, 0.196116135f, rows, n_in, iters, only, s);

    ck(cudaStreamDestroy(s), "stream destroy");
    return fail;
}
