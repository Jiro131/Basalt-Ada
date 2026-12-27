// include/basalt/kernels/nvfp4_vhead.hpp - the two-stage NVFP4 verify head (2-bit int8 tensor-core proxy scoring +
// exact NVFP4_PLANES BF16 tensor-core rescoring of rows near each column's top) for 1..64 columns at n_in = 6656
// (Muse Glimmer 1.5), with a separate device FP32 tensor scale `w_scale`.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Widest column count nvfp4_vhead accepts in a single call.
inline constexpr int kNvfp4VheadMaxCols = 64;

/// Widest column count served by the two-stage proxy head in Muse Glimmer decode (strictly faster than
/// window_gemm_sm89 on sm_89 regardless of logit entropy).
inline constexpr int kNvfp4VheadFastMaxCols = 4;

/// Bytes of the verify head's 2-bit copy of all n rows of an NVFP4_PLANES head (n_in = 6656, n a multiple of 128).
size_t nvfp4_vproxy_bytes(int n_in, int64_t n);

/// Packs the unscaled NVFP4_PLANES matrix (`ue4m3(scale) * e2m1(code)`, always in [0, 2688], avoiding FP16 underflow
/// when `w_scale` is small) into the 2-bit int8 tensor-core proxy layout fitted as head_proxy.cuh fits rows.
void nvfp4_vproxy_pack(const void* nvfp4_planes, int n_in, int64_t n, void* proxy, void* stream);

/// Fused BF16 -> Q8_1 quantization matching dense_ops::to_f32 followed by native_quantize_q8_1 bit-for-bit
/// (uses q8_1_fm.cuh's fast-math instruction contract).  `n_in` must be positive and a multiple of 32; `ncols` >= 1.
void nvfp4_quantize_q8_1_bf16(const uint16_t* x_bf16, void* x_q8_1, int n_in, int ncols, void* stream);

/// Scratch bytes for nvfp4_vhead (zeroed once before first use; each call leaves it zeroed).
size_t nvfp4_vhead_scratch_bytes();

/// True when nvfp4_vhead accepts (n_in, n_out, ncols).
bool nvfp4_vhead_supported(int n_in, int n_out, int ncols);

/// The two-stage verify head for 1..kNvfp4VheadMaxCols columns: y[j * ld_y + r] is row r's approximate logit from the
/// copy (multiplied by *w_scale, or 1.0f if w_scale is null), except for the rows within a margin of column j's 64th
/// largest approximate logit, which are rescored exactly against NVFP4_PLANES + BF16 tensor cores (matching
/// wgemm::gemm(Format::Nvfp4) up to K-reduction order), however many there are, so a column's logits do not depend on
/// the other columns.
/// `scratch`: nvfp4_vhead_scratch_bytes(), zeroed once before first use (each call leaves it zeroed).
/// `col_from` (device-readable, may be null: 0): the columns below it are left approximate (no rescoring); at `ncols`
/// or more nothing is scored and `y` is left as it was.
/// `ld_y`: column stride of `y` in floats (0: n_out, contiguous [ncols, n_out]); nonzero ld_y must be >= n_out and a
/// multiple of 4; `y` must be 16-byte aligned; `x_bf16` must be 16-byte aligned.
/// `depth` (0: none): rows within `depth` scaled logits of the column's best are rescored too, with margin 12.
/// `logit_scale` (> 0, default 1.0f): multiplier applied to raw head outputs before histogramming and applying the
/// rescoring margin (e.g. Muse Glimmer's `output_multiplier`), while `y` still stores raw unmultiplied head outputs.
void nvfp4_vhead(const void* proxy, const void* planes, const float* w_scale, const void* x_q8_1,
                 const uint16_t* x_bf16, float* y, int n_in, int n_out, int ncols, void* scratch, void* stream,
                 const int* col_from = nullptr, int64_t ld_y = 0, float depth = 0.0f, float logit_scale = 1.0f);

/// Stage 1 of nvfp4_vhead: writes every row's approximate scaled logit and leaves each column's rescoring cutoff in
/// `scratch` (nvfp4_vhead_cutoffs).
void nvfp4_vhead_score(const void* proxy, const float* w_scale, const void* x_q8_1, float* y, int n_in, int n_out,
                       int ncols, void* scratch, void* stream, const int* col_from = nullptr, int64_t ld_y = 0,
                       float depth = 0.0f, float logit_scale = 1.0f);

/// Device pointer to the kNvfp4VheadMaxCols rescoring cutoffs written by nvfp4_vhead_score.
float* nvfp4_vhead_cutoffs(void* scratch);

/// Stage 2 of nvfp4_vhead: rescores exactly the rows at or above each column's cutoff from `nvfp4_vhead_score`.
void nvfp4_vhead_rescore(const void* planes, const float* w_scale, const uint16_t* x_bf16, float* y, int n_in,
                         int n_out, int ncols, void* scratch, void* stream, const int* col_from = nullptr,
                         int64_t ld_y = 0);

}  // namespace basalt::kernels
