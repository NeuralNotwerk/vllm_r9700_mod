// SPDX-License-Identifier: Apache-2.0
//
// INT4 x INT4 GEMM for RDNA4 (gfx1200/gfx1201) on the native
// V_WMMA_I32_16X16X32_IU4 instruction.
//
//   Y[M, N] = sum_g  As[m, g_a] * Bs[n, g_w] * sum_{k in g} A[m, k] * B[n, k]
//
//   A  : [M, K/2] uint8, two signed int4 per byte (element 2j in the low nibble)
//   B  : [N, K/2] uint8, same packing (compressed-tensors pack-quantized weights
//        after flipping the +8 offset, see int4_w4a4.py)
//   As : [M, K/Ga] float32 activation scales, Bs : [N, K/Gw] float32 weight scales
//
// Integer products are accumulated in int32 over each scale group
// Gs = gcd(Ga, Gw) (a multiple of 32) and folded into an FP32 accumulator
// with both scales at the end of the group.
//
// gfx12 wave32 WMMA register layout (verified on hardware): lane l holds A row
// (and B column) l % 16. The K order inside a fragment only has to match
// between A and B, so each lane loads 8 contiguous bytes (16 int4) at
// k/2 + (l / 16) * 8. The int32 accumulator lane l holds column l % 16, rows
// (l / 16) * 8 + i, i = 0..7.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>

#include <cstdint>

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

namespace {

constexpr int kWaves = 4;    // waves per block
constexpr int kNSub = 4;     // 16-wide N subtiles per wave
constexpr int kBlockN = kWaves * kNSub * 16;  // 256

template <typename T>
__device__ inline float to_f32(T v);
template <>
__device__ inline float to_f32<__hip_bfloat16>(__hip_bfloat16 v) { return __bfloat162float(v); }
template <>
__device__ inline float to_f32<__half>(__half v) { return __half2float(v); }

template <typename T>
__device__ inline T from_f32(float v);
template <>
__device__ inline __hip_bfloat16 from_f32<__hip_bfloat16>(float v) { return __float2bfloat16(v); }
template <>
__device__ inline __half from_f32<__half>(float v) { return __float2half(v); }

template <typename OutT>
__global__ __launch_bounds__(kWaves * 32) void w4a4_int_gemm_kernel(
    const uint8_t* __restrict__ A, const float* __restrict__ As, int as_stride, int Ga,
    const uint8_t* __restrict__ B, const float* __restrict__ Bs, int bs_stride, int Gw,
    const OutT* __restrict__ bias, OutT* __restrict__ Y,
    int M, int N, int K, int Gs) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int r = lane & 15;
  const int half = lane >> 4;
  const int m0 = blockIdx.y * 16;
  const int n0 = blockIdx.x * kBlockN + wave * kNSub * 16;
  const size_t kb = static_cast<size_t>(K) / 2;

  const int am = m0 + r;
  const bool a_ok = am < M;
  const uint8_t* a_row = A + static_cast<size_t>(a_ok ? am : 0) * kb + half * 8;

  int bn[kNSub];
  bool b_ok[kNSub];
  const uint8_t* b_row[kNSub];
#pragma unroll
  for (int s = 0; s < kNSub; ++s) {
    bn[s] = n0 + s * 16 + r;
    b_ok[s] = bn[s] < N;
    b_row[s] = B + static_cast<size_t>(b_ok[s] ? bn[s] : 0) * kb + half * 8;
  }

  float facc[kNSub][8];
#pragma unroll
  for (int s = 0; s < kNSub; ++s)
#pragma unroll
    for (int i = 0; i < 8; ++i) facc[s][i] = 0.f;

  const v2i zero2 = {0, 0};
  for (int k0 = 0; k0 < K; k0 += Gs) {
    v8i iacc[kNSub];
#pragma unroll
    for (int s = 0; s < kNSub; ++s) iacc[s] = v8i{0, 0, 0, 0, 0, 0, 0, 0};

    for (int k = k0; k < k0 + Gs; k += 32) {
      const size_t off = static_cast<size_t>(k) / 2;
      const v2i a = a_ok ? *reinterpret_cast<const v2i*>(a_row + off) : zero2;
#pragma unroll
      for (int s = 0; s < kNSub; ++s) {
        const v2i b = b_ok[s] ? *reinterpret_cast<const v2i*>(b_row[s] + off) : zero2;
        iacc[s] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
            true, a, true, b, iacc[s], false);
      }
    }

    float asc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = m0 + half * 8 + i;
      asc[i] = row < M ? As[static_cast<size_t>(row) * as_stride + k0 / Ga] : 0.f;
    }
#pragma unroll
    for (int s = 0; s < kNSub; ++s) {
      const float bsc = b_ok[s] ? Bs[static_cast<size_t>(bn[s]) * bs_stride + k0 / Gw] : 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        facc[s][i] += static_cast<float>(iacc[s][i]) * asc[i] * bsc;
    }
  }

#pragma unroll
  for (int s = 0; s < kNSub; ++s) {
    if (!b_ok[s]) continue;
    const float bv = bias != nullptr ? to_f32<OutT>(bias[bn[s]]) : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = m0 + half * 8 + i;
      if (row < M) Y[static_cast<size_t>(row) * N + bn[s]] = from_f32<OutT>(facc[s][i] + bv);
    }
  }
}

int gcd_int(int a, int b) {
  while (b) {
    int t = a % b;
    a = b;
    b = t;
  }
  return a;
}

}  // namespace

torch::Tensor w4a4_int_gemm(torch::Tensor a, torch::Tensor a_scale, int64_t a_group,
                            torch::Tensor b, torch::Tensor b_scale, int64_t b_group,
                            c10::optional<torch::Tensor> bias, at::ScalarType out_dtype) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be on the GPU");
  TORCH_CHECK(a.scalar_type() == at::kByte && b.scalar_type() == at::kByte,
              "packed int4 operands must be uint8");
  TORCH_CHECK(a_scale.scalar_type() == at::kFloat && b_scale.scalar_type() == at::kFloat,
              "scales must be float32");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.is_contiguous() && b.is_contiguous(),
              "operands must be contiguous 2D");
  const int M = a.size(0), N = b.size(0), K = a.size(1) * 2;
  TORCH_CHECK(b.size(1) * 2 == K, "K mismatch");
  TORCH_CHECK(K % 32 == 0, "K must be a multiple of 32");
  const int Ga = a_group, Gw = b_group;
  TORCH_CHECK(Ga % 32 == 0 && Gw % 32 == 0 && K % Ga == 0 && K % Gw == 0,
              "group sizes must be multiples of 32 that divide K");
  TORCH_CHECK(a_scale.size(0) == M && a_scale.size(1) == K / Ga && a_scale.is_contiguous(),
              "a_scale must be [M, K/Ga]");
  TORCH_CHECK(b_scale.size(0) == N && b_scale.size(1) == K / Gw && b_scale.is_contiguous(),
              "b_scale must be [N, K/Gw]");
  TORCH_CHECK(out_dtype == at::kBFloat16 || out_dtype == at::kHalf, "out dtype bf16/fp16");

  auto y = torch::empty({M, N}, a.options().dtype(out_dtype));
  if (M == 0 || N == 0) return y;
  const void* bias_ptr = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == out_dtype && bias->numel() == N && bias->is_contiguous(),
                "bias must be contiguous [N] in the output dtype");
    bias_ptr = bias->data_ptr();
  }
  const int Gs = gcd_int(Ga, Gw);
  dim3 grid((N + kBlockN - 1) / kBlockN, (M + 15) / 16);
  dim3 block(kWaves * 32);
  auto stream = at::hip::getCurrentHIPStream();

#define LAUNCH(T)                                                                        \
  w4a4_int_gemm_kernel<T><<<grid, block, 0, stream>>>(                                    \
      a.data_ptr<uint8_t>(), a_scale.data_ptr<float>(), K / Ga, Ga, b.data_ptr<uint8_t>(), \
      b_scale.data_ptr<float>(), K / Gw, Gw, static_cast<const T*>(bias_ptr),             \
      reinterpret_cast<T*>(y.data_ptr()), M, N, K, Gs)
  if (out_dtype == at::kBFloat16)
    LAUNCH(__hip_bfloat16);
  else
    LAUNCH(__half);
#undef LAUNCH
  const hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, "w4a4_int_gemm launch failed: ", hipGetErrorString(err));
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("w4a4_int_gemm", &w4a4_int_gemm, "RDNA4 INT4xINT4 WMMA GEMM");
}
