// include/basalt/kernels/gdn_prompt.hpp - the gated delta-net (GDN) layer of a prompt chunk, between its projections.
//
// T tokens at a time, row-major with the token as the slow index.  The geometry is the GDN of the Qwen hybrid models:
// state size 128, 4 conv taps (gdn_prompt_supported checks a model's).  The head counts are the model's - the full
// 16 key / 48 or 32 value heads, or a tensor-parallel card's slice (8 key / 24 value): every row and stride below uses
// C = (2 hk + hv) * 128, and a key-head-range slice is such a geometry itself (value head h meets key head h % hk).
// The recurrence runs in 16-token chunks on the tensor cores; see src/kernels/cuda/gdn_prompt.cu.
#pragma once

#include "basalt/kernels/gdn_window.hpp"

#include <cstdint>

namespace basalt::kernels {

/// Whether these kernels take a model's GDN geometry: the full 16 key heads with 48 or 32 value heads, or a
/// tensor-parallel card's 8 key / 24 value slice.
bool gdn_prompt_supported(int state, int k_heads, int v_heads, int conv_taps);
/// gate[t,h] = softplus(ab[t,h] + dt[h]) * ssm_a[h];  beta[t,h] = sigmoid(ab[t, hv + h])  (ab: [T, 2 hv])
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream, int v_heads = 48);
/// The bytes of scratch gdn_recurrence needs for T tokens and these heads.
uint64_t gdn_work_bytes(int64_t T, int v_heads = 48, int k_heads = 16);
/// The GDN over the chunk from its qkv rows [T, C]: the 4-tap causal conv + SiLU (history [C][3] in, updated to the
/// chunk's last three inputs), q/k L2-normalized (eps) and rounded to BF16, the state [key][value head][value] kept in
/// FP32; then the closing norm rmsnorm(o) * gamma * act(z) into y16 (FP16, may be null) and yn (FP32, may be null),
/// and (y8, may be null) rounded to E4M3 per token for the out projection: codes [T][hv * 128] and y8_scale[T] =
/// amax / 448 (prefill::fp8::quantize of the yn rows, bitwise), or (yq, may be null) as the rows of an i8_gemm plane:
/// codes yq [T][hv * 128], scales yq_scale[T] (prefill::i8::quantize of the y16 rows, bitwise).  y receives the
/// recurrence's output before the norm, [T][hv][128] in BF16; work is gdn_work_bytes(T, hv, hk) bytes; qkv is read, not
/// written.  `k_heads` (default 16) is a tensor-parallel card's key-head slice; the rest is this model's GDN.
void gdn_recurrence(float* state, float* history, const float* qkv, const float* conv_w, const float* gate,
                    const float* beta, const float* z, const float* gamma, float eps, void* work, void* y, uint16_t* y16,
                    int64_t T, void* stream, GdnGate act = GdnGate::Sigmoid, float* yn = nullptr, uint8_t* y8 = nullptr,
                    float* y8_scale = nullptr, int v_heads = 48, int8_t* yq = nullptr, float* yq_scale = nullptr,
                    int k_heads = 16);
/// As gdn_recurrence, of BF16 qkv and z (the prompt chunk's activations; the history stays FP32), the closing norm
/// straight to E4M3 (y8, y8_scale), or as the rows of an i8_gemm plane (yq, yq_scale: codes [T][hv * 128], scales
/// [T]), or else rounded to BF16 (yn16) with each token's largest |value| as stored (rowmax, for
/// fp4_dense::quantize_amax).
void gdn_recurrence_bf16(float* state, float* history, const uint16_t* qkv, const float* conv_w, const float* gate,
                         const float* beta, const uint16_t* z, const float* gamma, float eps, void* work, void* y, int64_t T,
                         void* stream, GdnGate act, uint8_t* y8, float* y8_scale, uint16_t* yn16 = nullptr,
                         float* rowmax = nullptr, int v_heads = 48, int8_t* yq = nullptr, float* yq_scale = nullptr,
                         int k_heads = 16);

/// Loads this file's kernels now (their first launch otherwise loads them, milliseconds, inside the first prompt).
void gdn_prompt_warm();
}  // namespace basalt::kernels
