# SPDX-License-Identifier: Apache-2.0
"""MXFP4 GEMMs for RDNA4 (gfx1200/gfx1201) in Triton: W4A8 (FP8 activations)
and W4A4 (MXFP4 activations).

    Y[M, N] = (x_scale[M] * Xq[M, K]) @ dequant(Wq, Ws)[N, K]^T

Inputs use the OCP MX checkpoint layout that vLLM already loads for both Quark
and compressed-tensors MXFP4, so no weight repack is needed:

    Wq : [N, K/2] uint8   two E2M1 codes per byte, element 2j in the low nibble
    Ws : [N, K/32] uint8  E8M0 block exponents, one per 32 elements along K
    Xq : [M, K]   float8_e4m3fn activations
    x_scale : [M] float32 per-row activation scale (per-token dynamic, or a
              per-tensor static scale broadcast to every row)

RDNA4 has FP8 WMMA but no FP4 matrix instructions. Every E2M1 value is exactly
representable in E4M3, so each weight nibble is widened to an E4M3 bit pattern
in registers, the 32-wide block is reduced with an FP8 dot, and the E8M0 block
scale is applied to that block's partial sum in FP32. The block scale cannot be
folded into the FP8 weight itself because 2^e ranges far beyond E4M3's range.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

MX_BLOCK = 32
FP8_E4M3_MAX = 448.0


@triton.jit
def _e2m1_to_e4m3_bits(nib):
    """Map 4-bit E2M1 codes (uint8 0..15) to E4M3 (bias 7) bit patterns.

    E2M1 magnitudes: code 0 -> 0, 1 -> 0.5 (subnormal), 2..7 -> 2^(e-1)*(1+m/2)
    with e = code >> 1, m = code & 1. In E4M3 that is exponent field e + 6 and
    the single mantissa bit moved to the top of the 3-bit mantissa.
    """
    code = nib & 7
    sign = (nib & 8) << 4
    e = code >> 1
    m = code & 1
    normal = ((e + 6) << 3) | (m << 2)
    sub = tl.where(m == 1, 6 << 3, 0)
    bits = tl.where(e == 0, sub, normal)
    return (bits | sign).to(tl.uint8)


@triton.jit
def _e8m0_to_f32(s):
    """E8M0 exponent byte -> float32 2^(s - 127) by placing it in the exponent field."""
    return (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8),
    ],
    key=["M_BUCKET", "N", "K", "ACT_MX"],
    # Stored in Triton's cache dir; the image points it at the vLLM cache volume.
    cache_results=True,
)
@triton.jit
def _mxfp4_w4a8_gemm_kernel(
    x_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    bias_ptr,
    y_ptr,
    M,
    N,
    K,
    M_BUCKET,
    stride_xm,
    stride_xsm,
    stride_wn,
    stride_wsn,
    stride_ym,
    ACT_MX: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    offs_k32 = tl.arange(0, 32)
    offs_b16 = tl.arange(0, 16)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        for sub in tl.static_range(BLOCK_K // 32):
            kk = k0 + sub * 32
            k_ok = kk < K
            a = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + (kk + offs_k32)[None, :],
                mask=mask_m[:, None] & k_ok,
                other=0.0,
            )
            wb = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + (kk // 2 + offs_b16)[None, :],
                mask=mask_n[:, None] & k_ok,
                other=0,
            )
            lo = _e2m1_to_e4m3_bits(wb & 0xF)
            hi = _e2m1_to_e4m3_bits(wb >> 4)
            w32 = tl.reshape(tl.join(lo, hi), (BLOCK_N, 32))
            wf = w32.to(tl.float8e4nv, bitcast=True)
            part = tl.dot(a, tl.trans(wf), out_dtype=tl.float32)
            s = tl.load(
                ws_ptr + offs_n * stride_wsn + kk // 32, mask=mask_n & k_ok, other=0
            )
            if ACT_MX:
                # W4A4: the activation also carries one E8M0 scale per row per block.
                sa = tl.load(
                    xs_ptr + offs_m * stride_xsm + kk // 32, mask=mask_m & k_ok, other=0
                )
                acc += part * _e8m0_to_f32(sa)[:, None] * _e8m0_to_f32(s)[None, :]
            else:
                acc += part * _e8m0_to_f32(s)[None, :]

    if not ACT_MX:
        xs = tl.load(xs_ptr + offs_m, mask=mask_m, other=0.0)
        acc = acc * xs[:, None]
    if HAS_BIAS:
        b = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc += b[None, :]
    tl.store(
        y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _quant_fp8_per_token_kernel(
    x_ptr, q_ptr, s_ptr, K, stride_x, stride_q, BLOCK: tl.constexpr,
    OUT_BF16: tl.constexpr = False,
):
    row = tl.program_id(0)
    amax = tl.zeros((BLOCK,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK):
        offs = k0 + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + row * stride_x + offs, mask=offs < K, other=0.0)
        amax = tl.maximum(amax, tl.abs(v.to(tl.float32)))
    scale = tl.maximum(tl.max(amax, axis=0), 1e-12) / 448.0
    inv = 1.0 / scale
    for k0 in range(0, K, BLOCK):
        offs = k0 + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + row * stride_x + offs, mask=offs < K, other=0.0)
        q = tl.clamp(v.to(tl.float32) * inv, -448.0, 448.0).to(tl.float8e4nv)
        if OUT_BF16:
            q = q.to(tl.bfloat16)  # exact: every E4M3 value fits bf16
        tl.store(q_ptr + row * stride_q + offs, q, mask=offs < K)
    tl.store(s_ptr + row, scale)


@triton.jit
def _quant_fp8_static_kernel(
    x_ptr, q_ptr, s_ptr, K, stride_x, stride_q, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    inv = 1.0 / tl.load(s_ptr)
    for k0 in range(0, K, BLOCK):
        offs = k0 + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + row * stride_x + offs, mask=offs < K, other=0.0)
        q = tl.clamp(v.to(tl.float32) * inv, -448.0, 448.0)
        tl.store(q_ptr + row * stride_q + offs, q.to(tl.float8e4nv), mask=offs < K)


def quant_fp8_per_token(
    x: torch.Tensor, out_bf16: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic symmetric per-row FP8 E4M3 quantization: x ~= q * s[:, None].
    With out_bf16 the E4M3 values are returned widened (exactly) to bf16."""
    M, K = x.shape
    dt = torch.bfloat16 if out_bf16 else torch.float8_e4m3fn
    q = torch.empty((M, K), dtype=dt, device=x.device)
    s = torch.empty((M,), dtype=torch.float32, device=x.device)
    if M:
        _quant_fp8_per_token_kernel[(M,)](
            x, q, s, K, x.stride(0), q.stride(0), BLOCK=1024, OUT_BF16=out_bf16
        )
    return q, s


def quant_fp8_static(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static per-tensor FP8 E4M3 quantization; returns the scale broadcast per row."""
    M, K = x.shape
    q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    scale = scale.reshape(1).to(torch.float32)
    if M:
        _quant_fp8_static_kernel[(M,)](
            x, q, scale, K, x.stride(0), q.stride(0), BLOCK=1024
        )
    return q, scale.expand(M)


@triton.jit
def _quant_mxfp4_act_kernel(
    x_ptr, q_ptr, s_ptr, M, K, stride_x, stride_q, stride_s, BLOCK_R: tl.constexpr,
    OUT_BF16: tl.constexpr = False,
):
    """Dynamic MXFP4 activation quantization, bit-compatible with AMD Quark's
    `qdq_mxfp4(..., "even")` (the reference vLLM's emulation uses):

    * block amax is rounded to a power of two by adding a quarter ulp of the
      2-bit mantissa window and keeping only sign+exponent (so amax >= 1.75*2^e
      rounds up to 2^(e+1)),
    * scale = 2^(floor(log2(rounded amax)) - 2), clamped to E8M0's range,
    * x / scale is rounded to the E2M1 grid with ties-to-even, saturating at 6.

    Output: E2M1 values stored as E4M3 bytes [M, K] (exact) and E8M0 scales
    [M, K/32].
    """
    pid_r = tl.program_id(0)
    kb = tl.program_id(1)
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < M
    cols = kb * 32 + tl.arange(0, 32)
    v = tl.load(
        x_ptr + rows[:, None] * stride_x + cols[None, :], mask=rmask[:, None], other=0.0
    ).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=1)
    bits = amax.to(tl.int32, bitcast=True)
    bits = (bits + (1 << 21)) & 0x7F800000  # fp32 equivalent of Quark's bf16/fp16 trick
    exp_unbiased = (bits >> 23) - 127  # floor(log2) of the rounded power of two
    e = exp_unbiased - 2 + 127
    e = tl.where(bits == 0, 0, e)
    e = tl.minimum(tl.maximum(e, 0), 254)
    scale = (e << 23).to(tl.float32, bitcast=True)
    scale = tl.where(e == 0, 5.877471754111438e-39, scale)  # 2^-127 (fp32 subnormal)
    a = tl.abs(v) / scale[:, None]
    code = tl.where(
        a <= 0.25, 0,
        tl.where(a < 0.75, 1,
        tl.where(a <= 1.25, 2,
        tl.where(a < 1.75, 3,
        tl.where(a <= 2.5, 4,
        tl.where(a < 3.5, 5,
        tl.where(a <= 5.0, 6, 7)))))))
    neg = (v < 0) & (code != 0)
    q = _e2m1_to_e4m3_bits((code | tl.where(neg, 8, 0)).to(tl.uint8))
    qv = q.to(tl.float8e4nv, bitcast=True)
    if OUT_BF16:
        # value * 2^(e-127): exact in bf16 (same exponent range as fp32)
        qv = (qv.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
    tl.store(
        q_ptr + rows[:, None] * stride_q + cols[None, :],
        qv,
        mask=rmask[:, None],
    )
    tl.store(s_ptr + rows * stride_s + kb, e.to(tl.uint8), mask=rmask)


def quant_mxfp4_act(
    x: torch.Tensor, out_bf16: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic MXFP4 activation quantization. Returns (E2M1 values as
    float8_e4m3fn [M, K], uint8 E8M0 scales [M, K/32]). With out_bf16 the
    values come back already multiplied by their block scale, in bf16 (exact)."""
    M, K = x.shape
    assert K % MX_BLOCK == 0, f"K={K} must be a multiple of {MX_BLOCK}"
    dt = torch.bfloat16 if out_bf16 else torch.float8_e4m3fn
    q = torch.empty((M, K), dtype=dt, device=x.device)
    s = torch.empty((M, K // MX_BLOCK), dtype=torch.uint8, device=x.device)
    if M:
        BLOCK_R = 16
        _quant_mxfp4_act_kernel[(triton.cdiv(M, BLOCK_R), K // MX_BLOCK)](
            x, q, s, M, K, x.stride(0), q.stride(0), s.stride(0), BLOCK_R=BLOCK_R,
            OUT_BF16=out_bf16,
        )
    return q, s


def _m_bucket(M: int) -> int:
    # Autotune per power-of-two M bucket so decode and prefill tune separately
    # without re-tuning for every batch size.
    return 1 << max(0, (M - 1).bit_length())


def mxfp4_w4a8_gemm(
    xq: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """x_scale is float32 [M] (FP8 activations) or uint8 E8M0 [M, K/32]
    (MXFP4 activations from `quant_mxfp4_act`)."""
    M, K = xq.shape
    N = w.shape[0]
    assert K % MX_BLOCK == 0, f"K={K} must be a multiple of {MX_BLOCK}"
    assert w.shape == (N, K // 2) and w_scale.shape == (N, K // MX_BLOCK)
    y = torch.empty((M, N), dtype=out_dtype, device=xq.device)
    if M == 0:
        return y
    x_scale = x_scale.contiguous()
    act_mx = x_scale.dtype == torch.uint8
    if act_mx:
        assert x_scale.shape == (M, K // MX_BLOCK)

    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))

    _mxfp4_w4a8_gemm_kernel[grid](
        xq,
        x_scale,
        w,
        w_scale,
        bias if bias is not None else y,
        y,
        M,
        N,
        K,
        _m_bucket(M),
        xq.stride(0),
        x_scale.stride(0) if act_mx else 0,
        w.stride(0),
        w_scale.stride(0),
        y.stride(0),
        ACT_MX=act_mx,
        HAS_BIAS=bias is not None,
    )
    return y


# Up to this many rows, linear layers run on the HIP GEMV (csrc/
# moe_gemv_mxfp4.hip, as a single "expert"): decode batches are weight-
# bandwidth bound and the WMMA GEMM wastes most of each 16-row tile.
GEMV_MAX_M = 2


def _use_gemv(x: torch.Tensor, w: torch.Tensor) -> bool:
    if x.shape[0] > GEMV_MAX_M or x.shape[0] == 0:
        return False
    if w.stride(1) != 1 or w.stride(0) % 16:
        return False
    from .moe_gemv import available, k_supported

    return k_supported(x.shape[1]) and available()


@functools.cache
def _zero_ids(device) -> torch.Tensor:
    return torch.zeros(GEMV_MAX_M, dtype=torch.int32, device=device)


def _gemv_linear(xv, row_scale, w, w_scale, bias, out_dtype):
    from .moe_gemv import moe_gemv

    M = xv.shape[0]
    y = torch.empty((M, w.shape[0]), dtype=out_dtype, device=xv.device)
    ids = _zero_ids(xv.device)[:M]
    moe_gemv(xv, row_scale, w.unsqueeze(0), w_scale.unsqueeze(0), y, ids, None, 1, None)
    if bias is not None:
        y += bias
    return y


def mxfp4_w4a4_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """x [M, K] bf16/fp16 -> y [M, N]. Quantizes x to MXFP4 (Quark "even"
    semantics) and multiplies with exact products on the FP8 WMMA path."""
    if _use_gemv(x, w):
        xv, _ = quant_mxfp4_act(x, out_bf16=True)
        return _gemv_linear(xv, None, w, w_scale, bias, x.dtype)
    xq, xs = quant_mxfp4_act(x)
    return mxfp4_w4a8_gemm(xq, xs, w, w_scale, bias, x.dtype)


def mxfp4_w4a8_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    static_input_scale: torch.Tensor | None,
) -> torch.Tensor:
    """x [M, K] bf16/fp16 -> y [M, N] in x.dtype. Quantizes x to FP8 itself:
    per-token dynamic, or per-tensor with `static_input_scale`."""
    if static_input_scale is None and _use_gemv(x, w):
        xv, xs = quant_fp8_per_token(x, out_bf16=True)
        return _gemv_linear(xv, xs, w, w_scale, bias, x.dtype)
    if static_input_scale is None:
        xq, xs = quant_fp8_per_token(x)
    else:
        xq, xs = quant_fp8_static(x, static_input_scale)
    return mxfp4_w4a8_gemm(xq, xs, w, w_scale, bias, x.dtype)
