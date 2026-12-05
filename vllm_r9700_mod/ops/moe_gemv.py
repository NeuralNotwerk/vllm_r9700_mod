# SPDX-License-Identifier: Apache-2.0
"""Grouped MXFP4 MoE GEMV for decode (HIP, csrc/moe_gemv_mxfp4.hip)."""

from __future__ import annotations

import functools

import torch


@functools.cache
def _ext():
    from ._build import build

    return build("vllm_r9700_mod_moe_gemv", "moe_gemv_mxfp4.hip")


@functools.cache
def available() -> bool:
    try:
        _ext()
        return True
    except Exception as e:  # toolchain missing, compile error, ...
        from vllm.logger import init_logger

        init_logger("vllm.plugins.r9700_mod").warning(
            "vllm-r9700-mod: MoE GEMV extension unavailable (%s: %s); "
            "decode uses the Triton kernel", type(e).__name__, e)
        return False


def k_supported(K: int) -> bool:
    return 128 <= K <= 8192 and (K & (K - 1)) == 0


# Output features per workgroup (multiple of 8 waves).
COLS_PER_WG = 64


def gemv_activations(x: torch.Tensor, act: str):
    """(bf16 values exactly representable, per-row post scale or None)."""
    from .mxfp4_w4a8 import quant_fp8_per_token, quant_mxfp4_act

    if act == "bf16":
        return x.contiguous(), None
    if act == "fp8":
        return quant_fp8_per_token(x, out_bf16=True)
    v, _ = quant_mxfp4_act(x, out_bf16=True)
    return v, None


def moe_gemv(a_bf16, row_scale, w, w_scale, out, topk_ids, expert_map,
             top_k_div, topk_weights):
    """out[r] = post[r] * (W[e_r] @ a[r // top_k_div]) for every routed row r,
    e_r = expert_map[topk_ids[r]] (or topk_ids[r]); post = row_scale * topk_w."""
    _ext().moe_gemv_mxfp4(
        a_bf16, row_scale, w, w_scale, topk_ids, expert_map, topk_weights, out,
        top_k_div, COLS_PER_WG,
    )
