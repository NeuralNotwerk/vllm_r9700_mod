# SPDX-License-Identifier: Apache-2.0
"""Grouped MXFP4 MoE GEMM for RDNA4 (gfx1200/gfx1201) in Triton.

Rows are the routed (token, k) pairs, grouped by expert with vLLM's
`moe_align_block_size` (padded to BLOCK_M per expert). Each program handles one
block of BLOCK_M rows that all go to the same expert, and one BLOCK_N slice of
that expert's output features:

    C[row, n] = sum_k A[a_row(row), k] * dequant(W[e])[n, k]     (* topk_w[row])

with a_row = row // top_k for GEMM1 (rows gather token activations) and
a_row = row for GEMM2 (rows of the intermediate cache). Weights stay in the
checkpoint's OCP MX layout ([E, N, K/2] uint8 E2M1 pairs, [E, N, K/32] uint8
E8M0 scales). Activation modes (ACT_MODE):

  0  BF16/FP16 activations (W4A16): weights widened exactly to 16-bit
  1  FP8 E4M3 with a per-row scale (W4A8)
  2  MXFP4 values stored as E4M3 with per-row, per-32-block E8M0 scales (W4A4)

Modes 1 and 2 run on FP8 WMMA; every E2M1 product is exact.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .mxfp4_w4a8 import _e2m1_to_e4m3_bits, _e8m0_to_f32


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64}, num_warps=4),
        triton.Config({"BLOCK_N": 128}, num_warps=4),
        triton.Config({"BLOCK_N": 128}, num_warps=8),
        triton.Config({"BLOCK_N": 256}, num_warps=8),
    ],
    key=["N", "K", "BLOCK_M", "ACT_MODE", "EM_BUCKET"],
    # Stored in Triton's cache dir; the image points it at the vLLM cache volume.
    cache_results=True,
)
@triton.jit
def _moe_mxfp4_gemm_kernel(
    a_ptr,
    as_ptr,
    w_ptr,
    ws_ptr,
    c_ptr,
    topk_w_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_post_pad_ptr,
    N,
    K,
    num_valid_rows,
    EM_BUCKET,
    stride_am,
    stride_asm,
    stride_we,
    stride_wn,
    stride_wse,
    stride_wsn,
    stride_cm,
    TOP_K_DIV: tl.constexpr,
    MUL_ROUTED: tl.constexpr,
    ACT_MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BLOCK_M >= tl.load(num_post_pad_ptr):
        return

    offs_r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.load(sorted_ids_ptr + offs_r)
    row_ok = rows < num_valid_rows
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < N
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    if expert == -1:
        # Expert lives on another EP rank: this block's rows contribute zero.
        tl.store(
            c_ptr + rows[:, None].to(tl.int64) * stride_cm + offs_n[None, :],
            tl.zeros((BLOCK_M, BLOCK_N), dtype=c_ptr.dtype.element_ty),
            mask=row_ok[:, None] & n_ok[None, :],
        )
        return

    a_rows = (rows // TOP_K_DIV).to(tl.int64)
    w_base = w_ptr + expert * stride_we
    ws_base = ws_ptr + expert * stride_wse
    offs_k32 = tl.arange(0, 32)
    offs_b16 = tl.arange(0, 16)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kk in range(0, K, 32):
        a = tl.load(
            a_ptr + a_rows[:, None] * stride_am + (kk + offs_k32)[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
        wb = tl.load(
            w_base + offs_n[:, None] * stride_wn + (kk // 2 + offs_b16)[None, :],
            mask=n_ok[:, None],
            other=0,
        )
        lo = _e2m1_to_e4m3_bits(wb & 0xF)
        hi = _e2m1_to_e4m3_bits(wb >> 4)
        wf = tl.reshape(tl.join(lo, hi), (BLOCK_N, 32)).to(tl.float8e4nv, bitcast=True)
        if ACT_MODE == 0:
            wf = wf.to(a.dtype)
        part = tl.dot(a, tl.trans(wf), out_dtype=tl.float32)
        s = tl.load(ws_base + offs_n * stride_wsn + kk // 32, mask=n_ok, other=0)
        if ACT_MODE == 2:
            sa = tl.load(as_ptr + a_rows * stride_asm + kk // 32, mask=row_ok, other=0)
            acc += part * _e8m0_to_f32(sa)[:, None] * _e8m0_to_f32(s)[None, :]
        else:
            acc += part * _e8m0_to_f32(s)[None, :]

    if ACT_MODE == 1:
        xs = tl.load(as_ptr + a_rows, mask=row_ok, other=0.0)
        acc = acc * xs[:, None]
    if MUL_ROUTED:
        tw = tl.load(topk_w_ptr + rows, mask=row_ok, other=0.0).to(tl.float32)
        acc = acc * tw[:, None]
    tl.store(
        c_ptr + rows[:, None].to(tl.int64) * stride_cm + offs_n[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=row_ok[:, None] & n_ok[None, :],
    )


@triton.jit
def _moe_mxfp4_decode_kernel(
    a_ptr,
    as_ptr,
    w_ptr,
    ws_ptr,
    c_ptr,
    topk_w_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_post_pad_ptr,
    N,
    K,
    num_valid_rows,
    stride_am,
    stride_asm,
    stride_we,
    stride_wn,
    stride_wse,
    stride_wsn,
    stride_cm,
    TOP_K_DIV: tl.constexpr,
    MUL_ROUTED: tl.constexpr,
    ACT_MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Small-batch variant: few rows per expert, so the kernel is bound by
    weight bandwidth. Weights (E2M1 * 2^e) and activations (FP8 values, or
    MXFP4 values * 2^e) are widened exactly to BF16 and reduced BLOCK_K at a
    time with one BF16 dot, instead of one FP8 dot per 32-wide MX block."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BLOCK_M >= tl.load(num_post_pad_ptr):
        return
    offs_r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.load(sorted_ids_ptr + offs_r)
    row_ok = rows < num_valid_rows
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < N
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if expert == -1:
        tl.store(
            c_ptr + rows[:, None].to(tl.int64) * stride_cm + offs_n[None, :],
            tl.zeros((BLOCK_M, BLOCK_N), dtype=c_ptr.dtype.element_ty),
            mask=row_ok[:, None] & n_ok[None, :],
        )
        return
    a_rows = (rows // TOP_K_DIV).to(tl.int64)
    w_base = w_ptr + expert * stride_we
    ws_base = ws_ptr + expert * stride_wse
    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, BLOCK_K // 2)
    offs_g = tl.arange(0, BLOCK_K // 32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kk in range(0, K, BLOCK_K):
        a = tl.load(
            a_ptr + a_rows[:, None] * stride_am + (kk + offs_k)[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
        if ACT_MODE == 2:
            sa = tl.load(
                as_ptr + a_rows[:, None] * stride_asm + (kk // 32 + offs_g)[None, :],
                mask=row_ok[:, None],
                other=127,
            )
            a3 = tl.reshape(a.to(tl.float32), (BLOCK_M, BLOCK_K // 32, 32))
            a = tl.reshape(a3 * _e8m0_to_f32(sa)[:, :, None], (BLOCK_M, BLOCK_K))
        a = a.to(tl.bfloat16)
        wb = tl.load(
            w_base + offs_n[:, None] * stride_wn + (kk // 2 + offs_kb)[None, :],
            mask=n_ok[:, None],
            other=0,
        )
        lo = _e2m1_to_e4m3_bits(wb & 0xF)
        hi = _e2m1_to_e4m3_bits(wb >> 4)
        wv = tl.reshape(tl.join(lo, hi), (BLOCK_N, BLOCK_K)).to(tl.float8e4nv, bitcast=True)
        sw = tl.load(
            ws_base + offs_n[:, None] * stride_wsn + (kk // 32 + offs_g)[None, :],
            mask=n_ok[:, None],
            other=127,
        )
        w3 = tl.reshape(wv.to(tl.float32), (BLOCK_N, BLOCK_K // 32, 32))
        wf = tl.reshape(w3 * _e8m0_to_f32(sw)[:, :, None], (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
        acc += tl.dot(a, tl.trans(wf), out_dtype=tl.float32)
    if ACT_MODE == 1:
        xs = tl.load(as_ptr + a_rows, mask=row_ok, other=0.0)
        acc = acc * xs[:, None]
    if MUL_ROUTED:
        tw = tl.load(topk_w_ptr + rows, mask=row_ok, other=0.0).to(tl.float32)
        acc = acc * tw[:, None]
    tl.store(
        c_ptr + rows[:, None].to(tl.int64) * stride_cm + offs_n[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=row_ok[:, None] & n_ok[None, :],
    )


# (BLOCK_N, BLOCK_K, num_warps) for the decode kernel; overridable for tuning.
DECODE_CONFIG = {"BLOCK_N": 64, "BLOCK_K": 128, "num_warps": 4}
def _gemv_ok(hidden: torch.Tensor, act: str, inter: int) -> bool:
    # The GEMV stages activations as bf16; fp16 inputs only fit exactly once
    # quantized (FP8/MXFP4 values), so W4A16 with fp16 stays on Triton.
    if hidden.dtype != torch.bfloat16 and act == "bf16":
        return False
    from .moe_gemv import available, k_supported

    return k_supported(hidden.shape[1]) and k_supported(inter) and available()


# Use the decode kernel while rows per local expert stay at or below this.
DECODE_MAX_ROWS_PER_EXPERT = 4.0


def pick_block_m(num_rows: int, num_experts: int) -> int:
    """Rows per expert block: small for decode (most experts get one or two
    rows), larger once experts get many rows each."""
    avg = num_rows / max(1, num_experts)
    if avg <= 16:
        return 16
    if avg <= 48:
        return 32
    return 64


def invoke_moe_mxfp4_gemm(
    a_q: torch.Tensor,
    a_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_post_pad: torch.Tensor,
    num_valid_rows: int,
    top_k_div: int,
    topk_weights: torch.Tensor | None,
    block_m: int,
    decode: bool = False,
) -> None:
    """out[rows, N] (2D view) <- grouped MXFP4 GEMM. `a_scale` is None (16-bit
    activations), float32 [A rows] (FP8) or uint8 [A rows, K/32] (MXFP4)."""
    E, N, k_half = w.shape
    K = 2 * k_half
    assert K % 32 == 0 and w_scale.shape == (E, N, K // 32)
    assert a_q.shape[1] == K and a_q.stride(1) == 1 and out.stride(1) == 1
    if a_scale is None:
        act_mode = 0
    elif a_scale.dtype == torch.uint8:
        act_mode = 2
    else:
        act_mode = 1
    em = sorted_ids.numel()
    if em == 0:
        return

    if decode:
        cfg = DECODE_CONFIG
        assert K % cfg["BLOCK_K"] == 0
        _moe_mxfp4_decode_kernel[(triton.cdiv(em, block_m), triton.cdiv(N, cfg["BLOCK_N"]))](
            a_q,
            a_scale if a_scale is not None else a_q,
            w,
            w_scale,
            out,
            topk_weights if topk_weights is not None else a_q,
            sorted_ids,
            expert_ids,
            num_post_pad,
            N,
            K,
            num_valid_rows,
            a_q.stride(0),
            a_scale.stride(0) if act_mode == 2 else 0,
            w.stride(0),
            w.stride(1),
            w_scale.stride(0),
            w_scale.stride(1),
            out.stride(0),
            TOP_K_DIV=top_k_div,
            MUL_ROUTED=topk_weights is not None,
            ACT_MODE=act_mode,
            BLOCK_M=block_m,
            BLOCK_N=cfg["BLOCK_N"],
            BLOCK_K=cfg["BLOCK_K"],
            num_warps=cfg["num_warps"],
        )
        return

    def grid(meta):
        return (triton.cdiv(em, block_m), triton.cdiv(N, meta["BLOCK_N"]))

    _moe_mxfp4_gemm_kernel[grid](
        a_q,
        a_scale if a_scale is not None else a_q,
        w,
        w_scale,
        out,
        topk_weights if topk_weights is not None else a_q,
        sorted_ids,
        expert_ids,
        num_post_pad,
        N,
        K,
        num_valid_rows,
        1 << max(0, (num_valid_rows - 1).bit_length()),
        a_q.stride(0),
        a_scale.stride(0) if act_mode == 2 else 0,
        w.stride(0),
        w.stride(1),
        w_scale.stride(0),
        w_scale.stride(1),
        out.stride(0),
        TOP_K_DIV=top_k_div,
        MUL_ROUTED=topk_weights is not None,
        ACT_MODE=act_mode,
        BLOCK_M=block_m,
    )


ACT_MODES = ("bf16", "fp8", "mxfp4")


def quantize_activations(x: torch.Tensor, act: str):
    """(values, scale) for `invoke_moe_mxfp4_gemm`."""
    from .mxfp4_w4a8 import quant_fp8_per_token, quant_mxfp4_act

    if act == "bf16":
        return x, None
    if act == "fp8":
        return quant_fp8_per_token(x)
    if act == "mxfp4":
        return quant_mxfp4_act(x)
    raise ValueError(f"unknown activation mode {act!r}")


def fused_moe_mxfp4(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    act_and_mul,
    act: str = "fp8",
    expert_map: torch.Tensor | None = None,
    global_num_experts: int = -1,
    out: torch.Tensor | None = None,
    apply_router_weight: bool = True,
    workspace13: torch.Tensor | None = None,
    workspace2: torch.Tensor | None = None,
    finalize=None,
) -> torch.Tensor:
    """Full routed-expert MoE (no shared experts):

        out[t] = sum_k topk_w[t, k] * W2[e_tk] @ act(W13[e_tk] @ x[t])

    `act_and_mul(dst [R, N13/2], src [R, N13])` applies the gated activation.
    `finalize(cache3 [T, top_k, H], out)` reduces over top_k (default: sum).
    Workspaces, when given, are reused for the intermediate caches."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    T, H = hidden.shape
    top_k = topk_ids.shape[1]
    E_local, N13, _ = w13.shape
    num_rows = T * top_k
    E_glob = E_local if global_num_experts <= 0 else global_num_experts
    block_m = pick_block_m(num_rows, E_local)
    decode = (
        num_rows / max(1, min(E_local, num_rows)) <= DECODE_MAX_ROWS_PER_EXPERT
        and H % DECODE_CONFIG["BLOCK_K"] == 0
        and (w2.shape[2] * 2) % DECODE_CONFIG["BLOCK_K"] == 0
    )
    def buf(ws, n, cols):
        if ws is not None and ws.numel() >= n * cols:
            return ws.view(-1)[: n * cols].view(n, cols)
        return torch.empty((n, cols), dtype=hidden.dtype, device=hidden.device)

    tw = topk_weights.reshape(-1).to(torch.float32) if apply_router_weight else None
    if decode and _gemv_ok(hidden, act, w2.shape[2] * 2):
        # One workgroup per routed row; experts come straight from topk_ids.
        from .moe_gemv import gemv_activations, moe_gemv

        ids = topk_ids.reshape(-1).to(torch.int32).contiguous()
        emap = expert_map.to(torch.int32) if expert_map is not None else None
        xa, xs = gemv_activations(hidden, act)
        cache1 = buf(workspace2, num_rows, N13)
        moe_gemv(xa, xs, w13, w13_scale, cache1, ids, emap, top_k, None)
        cache2 = buf(workspace13, num_rows, w2.shape[2] * 2)
        act_and_mul(cache2, cache1)
        ya, ys = gemv_activations(cache2, act)
        cache3 = buf(workspace2, num_rows, H)
        moe_gemv(ya, ys, w2, w2_scale, cache3, ids, emap, 1, tw)
    else:
        if decode:
            block_m = 16
        sorted_ids, expert_ids, num_post_pad = moe_align_block_size(
            topk_ids, block_m, E_glob, expert_map
        )
        xq, xs = quantize_activations(hidden, act)
        cache1 = buf(workspace2, num_rows, N13)
        invoke_moe_mxfp4_gemm(
            xq, xs, w13, w13_scale, cache1, sorted_ids, expert_ids, num_post_pad,
            num_rows, top_k, None, block_m, decode,
        )
        cache2 = buf(workspace13, num_rows, w2.shape[2] * 2)
        act_and_mul(cache2, cache1)
        q2, s2 = quantize_activations(cache2, act)
        cache3 = buf(workspace2, num_rows, H)
        invoke_moe_mxfp4_gemm(
            q2, s2, w2, w2_scale, cache3, sorted_ids, expert_ids, num_post_pad,
            num_rows, 1, tw, block_m, decode,
        )
    if out is None:
        out = torch.empty((T, H), dtype=hidden.dtype, device=hidden.device)
    if finalize is not None:
        finalize(cache3.view(T, top_k, H), out)
    else:
        torch.sum(cache3.view(T, top_k, H), dim=1, out=out)
    return out
