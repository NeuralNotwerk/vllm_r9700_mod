# SPDX-License-Identifier: Apache-2.0
"""Numerical checks of the W4A8 MXFP4 kernels against vLLM's reference
dequantization. Run on an RDNA4 GPU: python -m pytest tests/test_ops.py"""

import pytest
import torch
import torch.nn.functional as F

from vllm_r9700_mod.ops.mxfp4_w4a8 import (
    mxfp4_w4a8_gemm,
    mxfp4_w4a8_linear,
    quant_fp8_per_token,
    quant_fp8_static,
)

DEV = "cuda"


def _rand_mxfp4(N, K, gen):
    w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=DEV, generator=gen)
    # Realistic E8M0 exponents around 2^-8 .. 2^-2
    ws = torch.randint(119, 126, (N, K // 32), dtype=torch.uint8, device=DEV, generator=gen)
    return w, ws


_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_E2M1 = _E2M1 + [-v for v in _E2M1]


def _ref_dequant(w, ws, dtype=torch.float32):
    """Plain OCP MX reference: element 2j in the low nibble, scale 2^(e-127)."""
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=w.device)
    vals = torch.stack([lut[(w & 0xF).long()], lut[(w >> 4).long()]], dim=-1)
    vals = vals.reshape(w.shape[0], -1)
    scale = torch.exp2(ws.float() - 127.0).repeat_interleave(32, dim=1)
    return (vals * scale).to(dtype)


def test_reference_matches_vllm_dequant():
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4

    gen = torch.Generator(device=DEV).manual_seed(0)
    w, ws = _rand_mxfp4(64, 256, gen)
    torch.testing.assert_close(
        _ref_dequant(w, ws, torch.bfloat16),
        dequant_mxfp4(w, ws, torch.bfloat16),
        rtol=0,
        atol=0,
    )


def test_e2m1_table_all_codes():
    # One row, K=32: weights are the 16 codes twice; scale 2^0. X = identity-ish rows.
    codes = torch.arange(16, dtype=torch.uint8, device=DEV)
    packed = (codes[0::2] | (codes[1::2] << 4)).repeat(2).reshape(1, 16)
    ws = torch.full((1, 1), 127, dtype=torch.uint8, device=DEV)
    ref = _ref_dequant(packed, ws)[0]  # [32]
    assert ref.abs().max() == 6.0
    # Probe each column k with a one-hot activation row.
    xq = torch.eye(32, device=DEV).to(torch.float8_e4m3fn)
    xs = torch.ones(32, device=DEV)
    y = mxfp4_w4a8_gemm(xq, xs, packed, ws, None, torch.float32)[:, 0]
    torch.testing.assert_close(y, ref, rtol=0, atol=0)


@pytest.mark.parametrize("M", [1, 3, 16, 77, 256])
@pytest.mark.parametrize("N,K", [(256, 2048), (2048, 512), (4352, 2048), (130, 96)])
def test_gemm_matches_reference_on_quantized_inputs(M, N, K):
    gen = torch.Generator(device=DEV).manual_seed(M * 7919 + N + K)
    w, ws = _rand_mxfp4(N, K, gen)
    x = torch.randn(M, K, device=DEV, dtype=torch.bfloat16, generator=gen)
    xq, xs = quant_fp8_per_token(x)
    y = mxfp4_w4a8_gemm(xq, xs, w, ws, None, torch.float32)
    ref = (xq.to(torch.float32) * xs[:, None]) @ _ref_dequant(w, ws).T
    # Same inputs, only accumulation order differs.
    torch.testing.assert_close(y, ref, rtol=1e-4, atol=1e-3 * ref.abs().max().item())


def test_bias_and_bf16_out():
    gen = torch.Generator(device=DEV).manual_seed(1)
    w, ws = _rand_mxfp4(512, 1024, gen)
    x = torch.randn(9, 1024, device=DEV, dtype=torch.bfloat16, generator=gen)
    b = torch.randn(512, device=DEV, dtype=torch.bfloat16, generator=gen)
    y = mxfp4_w4a8_linear(x, w, ws, b, None)
    assert y.dtype == torch.bfloat16
    xq, xs = quant_fp8_per_token(x)
    ref = (xq.float() * xs[:, None]) @ _ref_dequant(w, ws).T + b.float()
    torch.testing.assert_close(y.float(), ref, rtol=2e-2, atol=2e-2 * ref.abs().max().item())


def test_static_scale_path():
    gen = torch.Generator(device=DEV).manual_seed(2)
    w, ws = _rand_mxfp4(384, 2048, gen)
    x = torch.randn(33, 2048, device=DEV, dtype=torch.bfloat16, generator=gen)
    s = (x.abs().max().float() / 448.0).reshape(1)
    y = mxfp4_w4a8_linear(x, w, ws, None, s)
    xq, xs = quant_fp8_static(x, s)
    ref = (xq.float() * s) @ _ref_dequant(w, ws).T
    torch.testing.assert_close(y.float(), ref, rtol=2e-2, atol=2e-2 * ref.abs().max().item())


def test_end_to_end_error_vs_bf16_is_fp8_sized():
    """Against the unquantized-activation product, error must be FP8-sized."""
    gen = torch.Generator(device=DEV).manual_seed(3)
    w, ws = _rand_mxfp4(1024, 2048, gen)
    x = torch.randn(64, 2048, device=DEV, dtype=torch.bfloat16, generator=gen)
    y = mxfp4_w4a8_linear(x, w, ws, None, None).float()
    ref = F.linear(x.float(), _ref_dequant(w, ws))
    rel = (y - ref).norm() / ref.norm()
    assert rel < 0.05, rel


def test_empty_batch():
    w, ws = _rand_mxfp4(64, 64, torch.Generator(device=DEV).manual_seed(4))
    x = torch.empty(0, 64, device=DEV, dtype=torch.bfloat16)
    assert mxfp4_w4a8_linear(x, w, ws, None, None).shape == (0, 64)
