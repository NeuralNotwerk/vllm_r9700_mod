// SPDX-License-Identifier: Apache-2.0
//
// MXFP4 MoE matrix-vector kernel for decode on RDNA4 (wave32).
//
// At decode each expert sees one or a few routed rows, so every routed row
// (token t, k-th expert) is a skinny GEMV bound by weight bandwidth. Matrix
// (WMMA) instructions would mostly multiply padding, so this kernel streams
// the weights with plain loads and FMAs:
//
//   * one workgroup = one routed row r and COLS output features; the expert is
//     read straight from topk_ids (no sort/align pass), remapped by expert_map
//     under expert parallelism (-1: the row contributes zero),
//   * lanes are grouped LPC per output feature (LPC = min(32, K/32)); each
//     lane takes whole 32-value MX blocks: one 16-byte weight load, one E8M0
//     scale byte, and the matching 32 activation values (64 bytes, cached:
//     all routed rows of a token share the same activation row in GEMM1),
//   * E2M1 codes are widened to fp32 with integer ops; the block sum is
//     multiplied by the block scale (an exact power of two),
//   * partial sums are reduced inside each lane group with shuffles; the
//     row's post scale (per-token FP8 scale, or 1) and router weight are
//     applied on write.
//
// Activation values must be exactly representable in bf16 (BF16 activations,
// FP8 E4M3 values, or MXFP4 values times their E8M0 scale all are), so every
// product is exact in fp32; only the summation order differs from a reference.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>

#include <cstdint>

namespace {

constexpr int kWave = 32;
constexpr int kWaves = 8;
constexpr int kThreads = kWave * kWaves;

__device__ __forceinline__ float e2m1_to_f32(uint32_t c) {
  // c: 4-bit code, bit 3 = sign, bits 2..1 = exponent, bit 0 = mantissa.
  const uint32_t e = (c >> 1) & 3u;
  const uint32_t m = c & 1u;
  uint32_t bits = e ? (((e + 126u) << 23) | (m << 22)) : (m ? 0x3F000000u : 0u);
  bits |= (c & 8u) << 28;
  return __uint_as_float(bits);
}

__device__ __forceinline__ float e8m0_to_f32(uint32_t s) {
  return s ? __uint_as_float(s << 23) : 5.877471754111438e-39f;  // 2^-127
}

template <typename T> __device__ __forceinline__ T to_out(float v);
template <> __device__ __forceinline__ __hip_bfloat16 to_out<__hip_bfloat16>(float v) {
  return __float2bfloat16(v);
}
template <> __device__ __forceinline__ __half to_out<__half>(float v) { return __float2half(v); }

// Four E2M1 codes (16 bits, element 0 in the low nibble) -> four FP8 E4M3
// bytes with the same bits shifted: code (s, e, m) becomes E4M3 (s, e, m<<2),
// which is exactly the E2M1 value times 2^-6 (subnormal e = 0 included). The
// 2^6 is folded into the block scale. RDNA4 converts E4M3 pairs to fp32.
__device__ __forceinline__ uint32_t e2m1x4_to_e4m3x4(uint32_t w16) {
  uint32_t t = (w16 & 0xFu) | ((w16 & 0xF0u) << 4) | ((w16 & 0xF00u) << 8) |
               ((w16 & 0xF000u) << 12);
  return ((t & 0x07070707u) << 2) | ((t & 0x08080808u) << 4);
}

// Dot product of one 32-value MX block: 16 weight bytes x 32 bf16 activations
// (16 packed bf16 pairs), in units of 2^-6.
__device__ __forceinline__ float block_dot(const uint4 wq, const uint32_t* av) {
  const uint32_t wv[4] = {wq.x, wq.y, wq.z, wq.w};
  float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t f8 = e2m1x4_to_e4m3x4((wv[q] >> (16 * h)) & 0xFFFFu);
      const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(f8, false);
      const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(f8, true);
      const uint32_t a0 = av[4 * q + 2 * h], a1 = av[4 * q + 2 * h + 1];
      s0 = fmaf(__uint_as_float(a0 << 16), lo[0], s0);
      s1 = fmaf(__uint_as_float(a0 & 0xFFFF0000u), lo[1], s1);
      s0 = fmaf(__uint_as_float(a1 << 16), hi[0], s0);
      s1 = fmaf(__uint_as_float(a1 & 0xFFFF0000u), hi[1], s1);
    }
  }
  return s0 + s1;
}

// LPC lanes per output feature; each lane owns KBPL MX blocks of K
// (K = 32 * LPC * KBPL exactly) and keeps their activations in registers for
// every feature it computes.
template <int LPC, int KBPL, typename OutT>
__global__ __launch_bounds__(kThreads) void moe_gemv_mxfp4_kernel(
    const uint16_t* __restrict__ a,       // [A rows, K] bf16 bits
    const float* __restrict__ row_scale,  // [A rows] or nullptr
    const uint8_t* __restrict__ w,        // [E, N, K/2]
    const uint8_t* __restrict__ ws,       // [E, N, K/32]
    const int32_t* __restrict__ topk_ids, // [rows] (flattened [T, top_k])
    const int32_t* __restrict__ expert_map,  // [global E] or nullptr
    const float* __restrict__ topk_w,     // [rows] or nullptr
    OutT* __restrict__ out,               // [rows, N] with row stride
    int N, int top_k_div, int cols_per_wg,
    int64_t stride_a, int64_t stride_we, int64_t stride_wn,
    int64_t stride_wse, int64_t stride_wsn, int64_t stride_out) {
  constexpr int kGroups = kWave / LPC;  // output features per wave at a time
  const int r = blockIdx.x;
  const int n0 = blockIdx.y * cols_per_wg;
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int g = lane / LPC;   // feature slot within the wave
  const int gl = lane % LPC;  // lane within the feature's group

  int64_t expert = topk_ids[r];
  if (expert_map) expert = expert >= 0 ? expert_map[expert] : -1;
  const int n_end = min(N, n0 + cols_per_wg);
  if (expert < 0) {
    for (int n = n0 + threadIdx.x; n < n_end; n += kThreads)
      out[r * stride_out + n] = to_out<OutT>(0.0f);
    return;
  }
  const int arow = r / top_k_div;
  const uint4* a_row = reinterpret_cast<const uint4*>(a + arow * stride_a);
  uint32_t av[KBPL][16];
#pragma unroll
  for (int i = 0; i < KBPL; ++i) {
    const int kb = gl + i * LPC;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 v = a_row[kb * 4 + q];
      av[i][4 * q] = v.x; av[i][4 * q + 1] = v.y; av[i][4 * q + 2] = v.z; av[i][4 * q + 3] = v.w;
    }
  }
  const uint8_t* w_e = w + expert * stride_we;
  const uint8_t* ws_e = ws + expert * stride_wse;
  float post = 1.0f;
  if (row_scale) post *= row_scale[arow];
  if (topk_w) post *= topk_w[r];

  for (int n = n0 + wave * kGroups + g; n < n_end; n += kWaves * kGroups) {
    const uint4* w_n = reinterpret_cast<const uint4*>(w_e + n * stride_wn);
    const uint8_t* ws_n = ws_e + n * stride_wsn;
    uint4 wq[KBPL];
    uint32_t sb[KBPL];
#pragma unroll
    for (int i = 0; i < KBPL; ++i) {
      wq[i] = w_n[gl + i * LPC];
      sb[i] = ws_n[gl + i * LPC];
    }
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < KBPL; ++i)
      acc += block_dot(wq[i], av[i]) * (e8m0_to_f32(sb[i]) * 64.0f);  // 2^6: see e2m1x4
#pragma unroll
    for (int off = LPC / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off, kWave);
    if (gl == 0) out[r * stride_out + n] = to_out<OutT>(acc * post);
  }
}

template <int LPC, int KBPL>
void launch(const torch::Tensor& a, const c10::optional<torch::Tensor>& row_scale,
            const torch::Tensor& w, const torch::Tensor& ws,
            const torch::Tensor& topk_ids, const c10::optional<torch::Tensor>& expert_map,
            const c10::optional<torch::Tensor>& topk_w, torch::Tensor& out,
            int64_t top_k_div, int64_t cols_per_wg) {
  const int N = w.size(1);
  const int rows = topk_ids.numel();
  if (rows == 0 || N == 0) return;
  dim3 grid(rows, (N + cols_per_wg - 1) / cols_per_wg);
  auto stream = at::hip::getCurrentHIPStream();
#define R9700_LAUNCH(OUT_T, TORCH_T)                                                    \
  hipLaunchKernelGGL((moe_gemv_mxfp4_kernel<LPC, KBPL, OUT_T>), grid, dim3(kThreads), 0, \
                     stream, reinterpret_cast<const uint16_t*>(a.data_ptr()),           \
                     row_scale ? row_scale->data_ptr<float>() : nullptr,                \
                     w.data_ptr<uint8_t>(), ws.data_ptr<uint8_t>(),                     \
                     topk_ids.data_ptr<int32_t>(),                                      \
                     expert_map ? expert_map->data_ptr<int32_t>() : nullptr,            \
                     topk_w ? topk_w->data_ptr<float>() : nullptr,                      \
                     reinterpret_cast<OUT_T*>(out.data_ptr<TORCH_T>()), N,              \
                     int(top_k_div), int(cols_per_wg), a.stride(0), w.stride(0),        \
                     w.stride(1), ws.stride(0), ws.stride(1), out.stride(0))
  if (out.scalar_type() == at::kBFloat16) {
    R9700_LAUNCH(__hip_bfloat16, at::BFloat16);
  } else {
    R9700_LAUNCH(__half, at::Half);
  }
#undef R9700_LAUNCH
  TORCH_CHECK(hipGetLastError() == hipSuccess, "moe_gemv_mxfp4 launch failed");
}

}  // namespace

void moe_gemv_mxfp4(torch::Tensor a, c10::optional<torch::Tensor> row_scale,
                    torch::Tensor w, torch::Tensor ws, torch::Tensor topk_ids,
                    c10::optional<torch::Tensor> expert_map,
                    c10::optional<torch::Tensor> topk_w, torch::Tensor out,
                    int64_t top_k_div, int64_t cols_per_wg) {
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && a.stride(1) == 1, "a: bf16, row-major");
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 3 && w.stride(2) == 1, "w: uint8 [E,N,K/2]");
  TORCH_CHECK(ws.scalar_type() == at::kByte && ws.dim() == 3 && ws.stride(2) == 1, "ws: uint8 [E,N,K/32]");
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous(), "topk_ids: int32, contiguous");
  const int64_t K = a.size(1);
  TORCH_CHECK(w.size(2) * 2 == K && ws.size(2) * 32 == K, "K mismatch");
  TORCH_CHECK(a.stride(0) % 8 == 0 && w.stride(1) % 16 == 0, "16-byte aligned rows required");
  TORCH_CHECK(out.stride(1) == 1, "out: row-major");
  if (row_scale) TORCH_CHECK(row_scale->scalar_type() == at::kFloat, "row_scale: float32");
  if (topk_w) TORCH_CHECK(topk_w->scalar_type() == at::kFloat, "topk_w: float32");
  if (expert_map) TORCH_CHECK(expert_map->scalar_type() == at::kInt, "expert_map: int32");
  const int64_t kblocks = K / 32;
#define R9700_ARGS a, row_scale, w, ws, topk_ids, expert_map, topk_w, out, top_k_div, cols_per_wg
  switch (kblocks) {
    case 4: launch<4, 1>(R9700_ARGS); break;
    case 8: launch<8, 1>(R9700_ARGS); break;
    case 16: launch<16, 1>(R9700_ARGS); break;
    case 32: launch<32, 1>(R9700_ARGS); break;
    case 64: launch<32, 2>(R9700_ARGS); break;
    case 128: launch<32, 4>(R9700_ARGS); break;
    case 256: launch<32, 8>(R9700_ARGS); break;
    default: TORCH_CHECK(false, "moe_gemv_mxfp4: K must be 128 * 2^i, 128..8192");
  }
#undef R9700_ARGS
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_gemv_mxfp4", &moe_gemv_mxfp4, "RDNA4 MXFP4 MoE GEMV (decode)");
}
