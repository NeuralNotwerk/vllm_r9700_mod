# SPDX-License-Identifier: Apache-2.0
"""INT4 weights x INT4 activations (W4A4 integer) on RDNA4's native
V_WMMA_I32_16X16X32_IU4 instruction.

The GEMM is a small HIP extension (csrc/w4a4_int.hip), JIT-built with
torch.utils.cpp_extension on first use and cached; the Docker image builds it
at image build time. Activation quantization is a Triton kernel.

Conventions (compressed-tensors, symmetric int4):
* weights: pack-quantized int32 words, eight int4 per word, element 8j+i in
  bits 4i..4i+3, stored with a +8 offset (uint4b8). Viewed as bytes, element
  2j sits in the low nibble, the same order the kernel uses; the +8 offset is
  removed once at load time by XOR-ing every nibble with 0x8.
* activations: dynamic symmetric per token or per group,
  scale = amax / 7.5, q = clamp(round_half_even(x / scale), -8, 7).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

_CSRC = Path(__file__).resolve().parent.parent / "csrc" / "w4a4_int.hip"


def _staged_source() -> str:
    """Copy the kernel source to a writable cache dir: torch's ROCm build
    hipifies sources in place, which must not touch the installed package."""
    import hashlib
    import shutil

    src = _CSRC.read_bytes()
    root = Path(
        os.environ.get("VLLM_R9700_MOD_CACHE")
        or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vllm_r9700_mod"
    )
    dst = root / "src" / hashlib.sha256(src).hexdigest()[:16] / _CSRC.name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(f".tmp{os.getpid()}")
        shutil.copyfile(_CSRC, tmp)
        os.replace(tmp, dst)
    return str(dst)


@functools.cache
def _ext():
    from torch.utils.cpp_extension import load

    # Build only for RDNA4: torch otherwise targets its whole default arch list,
    # and the IU4 WMMA builtin does not exist before gfx12.
    archs = os.environ.get("VLLM_R9700_MOD_ARCHS", "gfx1201;gfx1200")
    saved = os.environ.get("PYTORCH_ROCM_ARCH")
    os.environ["PYTORCH_ROCM_ARCH"] = archs
    try:
        return load(
            name="vllm_r9700_mod_w4a4_int",
            sources=[_staged_source()],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=bool(os.environ.get("VLLM_R9700_MOD_VERBOSE_BUILD")),
        )
    finally:
        if saved is None:
            os.environ.pop("PYTORCH_ROCM_ARCH", None)
        else:
            os.environ["PYTORCH_ROCM_ARCH"] = saved


def extension_available() -> tuple[bool, str | None]:
    try:
        _ext()
        return True, None
    except Exception as e:  # toolchain missing, compile error, ...
        return False, f"INT4 WMMA extension unavailable: {type(e).__name__}: {e}"


@triton.jit
def _rne(v):
    """Round half to even (torch.round semantics) for float32."""
    r = tl.floor(v + 0.5)
    tie = (r - v) == 0.5
    odd = (r - 2.0 * tl.floor(r * 0.5)) != 0.0
    return tl.where(tie & odd, r - 1.0, r)


@triton.jit
def _quant_int4_act_kernel(
    x_ptr, q_ptr, s_ptr, M, K, G, stride_x, stride_q, stride_s, BLOCK_G: tl.constexpr
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    offs = tl.arange(0, BLOCK_G)
    k = g * G + offs
    mask = offs < G
    v = tl.load(x_ptr + row * stride_x + k, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), axis=0)
    scale = tl.math.div_rn(amax, 7.5)
    # Correctly rounded division (Triton's `/` is approximate on AMD) so
    # near-tie values round the same way as the reference quantizer.
    q = _rne(tl.math.div_rn(v, tl.where(scale > 0, scale, 1.0)))
    q = tl.minimum(tl.maximum(q, -8.0), 7.0).to(tl.int32)
    # pack pairs (even k low nibble): reshape to [BLOCK_G/2, 2]
    q2 = tl.reshape(q & 0xF, (BLOCK_G // 2, 2))
    lo, hi = tl.split(q2)
    packed = (lo | (hi << 4)).to(tl.uint8)
    offs2 = tl.arange(0, BLOCK_G // 2)
    tl.store(q_ptr + row * stride_q + g * (G // 2) + offs2, packed, mask=offs2 < G // 2)
    tl.store(s_ptr + row * stride_s + g, scale)


def quant_int4_act(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x [M, K] -> (packed int4 [M, K/2] uint8, float32 scales [M, K/group_size])."""
    M, K = x.shape
    G = K if group_size <= 0 else group_size
    assert K % G == 0 and G % 32 == 0, f"group size {G} must be a multiple of 32 dividing K={K}"
    q = torch.empty((M, K // 2), dtype=torch.uint8, device=x.device)
    s = torch.empty((M, K // G), dtype=torch.float32, device=x.device)
    if M:
        _quant_int4_act_kernel[(M, K // G)](
            x, q, s, M, K, G, x.stride(0), q.stride(0), s.stride(0),
            BLOCK_G=triton.next_power_of_2(G),
        )
    return q, s


def weight_offset_to_signed_(w_packed_int32: torch.Tensor) -> torch.Tensor:
    """In place: uint4b8 (value + 8) nibbles -> two's-complement int4 nibbles.
    Returns the same storage viewed as uint8 [N, K/2]."""
    w_packed_int32.bitwise_xor_(torch.tensor(-2004318072, dtype=torch.int32))  # 0x88888888
    return w_packed_int32.view(torch.uint8)


def int4_w4a4_gemm(
    a_q: torch.Tensor,
    a_scale: torch.Tensor,
    a_group: int,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    w_group: int,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    K = a_q.shape[1] * 2
    return _ext().w4a4_int_gemm(
        a_q, a_scale, K if a_group <= 0 else a_group,
        w_q, w_scale, K if w_group <= 0 else w_group,
        bias, out_dtype,
    )


def int4_w4a4_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    w_group: int,
    a_group: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    a_q, a_s = quant_int4_act(x, a_group)
    return int4_w4a4_gemm(a_q, a_s, a_group, w_q, w_scale, w_group, bias, x.dtype)
