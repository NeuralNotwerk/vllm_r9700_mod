# SPDX-License-Identifier: Apache-2.0
"""INT4 W4A4 (native IU4 WMMA) against exact integer references. Weights are
packed with compressed-tensors' own pack_to_int32, so the layout and the +8
offset handling are checked against the real checkpoint format."""

import pytest
import torch

from vllm_r9700_mod.ops.int4_w4a4 import (
    int4_w4a4_gemm,
    int4_w4a4_linear,
    quant_int4_act,
    weight_offset_to_signed_,
)

DEV = "cuda"


def _ct_pack(wi8: torch.Tensor) -> torch.Tensor:
    from compressed_tensors.compressors import pack_to_int32

    return pack_to_int32(wi8.cpu(), 4).to(DEV)


def _rand_int4_weight(N, K, G, gen, dtype=torch.bfloat16):
    wi = torch.randint(-8, 8, (N, K), dtype=torch.int8, device=DEV, generator=gen)
    G = K if G <= 0 else G
    ws = (torch.rand(N, K // G, device=DEV, generator=gen) * 0.02 + 0.001).to(dtype)
    packed = _ct_pack(wi)
    assert packed.shape == (N, K // 8) and packed.dtype == torch.int32
    w_q = weight_offset_to_signed_(packed)
    return wi, ws, w_q


def _ref_act_quant(x, G):
    M, K = x.shape
    G = K if G <= 0 else G
    xg = x.float().reshape(M, K // G, G)
    # Tensor divisor, as compressed-tensors does (bit_range is a tensor): true
    # division rather than PyTorch's scalar reciprocal-multiply.
    s = xg.abs().amax(-1) / torch.tensor(7.5, device=x.device)
    q = torch.round(xg / torch.where(s > 0, s, 1)[..., None]).clamp(-8, 7)
    return q.reshape(M, K), s


def _unpack_act(q, K):
    lo = (q & 0xF).to(torch.int16)
    hi = (q >> 4).to(torch.int16)
    v = torch.stack([lo, hi], -1).reshape(q.shape[0], K)
    return torch.where(v >= 8, v - 16, v)


@pytest.mark.parametrize("G", [0, 32, 128])
def test_act_quant_matches_reference(G):
    gen = torch.Generator(device=DEV).manual_seed(G + 1)
    x = torch.randn(37, 1024, device=DEV, generator=gen).to(torch.bfloat16)
    x[0, :64] = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, 7.5] * 10 + [0, 0, 0, 7.5], device=DEV)
    x[3] = 0  # zero row
    q, s = quant_int4_act(x, G)
    ref_q, ref_s = _ref_act_quant(x, G)
    torch.testing.assert_close(s, ref_s, rtol=0, atol=0)
    torch.testing.assert_close(_unpack_act(q, 1024).float(), ref_q, rtol=0, atol=0)


@pytest.mark.parametrize("M", [1, 5, 16, 33, 200])
@pytest.mark.parametrize(
    "N,K,Gw,Ga",
    [(256, 2048, 128, 0), (130, 512, 128, 128), (512, 1024, 0, 32), (300, 4096, 128, 0)],
)
def test_gemm_exact_vs_integer_reference(M, N, K, Gw, Ga):
    gen = torch.Generator(device=DEV).manual_seed(M * 31 + N + K + Gw + Ga)
    wi, ws, w_q = _rand_int4_weight(N, K, Gw, gen)
    x = torch.randn(M, K, device=DEV, generator=gen).to(torch.bfloat16)
    a_q, a_s = quant_int4_act(x, Ga)
    ws32 = ws.float().contiguous()
    y = int4_w4a4_gemm(a_q, a_s, Ga, w_q, ws32, Gw, None, torch.bfloat16)

    qa = _unpack_act(a_q, K).float()
    Gwe = K if Gw <= 0 else Gw
    Gae = K if Ga <= 0 else Ga
    w_deq = wi.float() * ws32.repeat_interleave(Gwe, dim=1)
    a_deq = qa * a_s.repeat_interleave(Gae, dim=1)
    ref = a_deq @ w_deq.T
    torch.testing.assert_close(y.float(), ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item())


def test_bias_fp16_and_empty():
    gen = torch.Generator(device=DEV).manual_seed(9)
    wi, ws, w_q = _rand_int4_weight(192, 512, 128, gen, torch.float16)
    x = torch.randn(7, 512, device=DEV, generator=gen).to(torch.float16)
    b = torch.randn(192, device=DEV, generator=gen).to(torch.float16)
    y = int4_w4a4_linear(x, w_q, ws.float().contiguous(), 128, 0, b)
    assert y.dtype == torch.float16 and y.shape == (7, 192)
    a_q, a_s = quant_int4_act(x, 0)
    ref = (_unpack_act(a_q, 512).float() * a_s) @ (
        wi.float() * ws.float().repeat_interleave(128, dim=1)
    ).T + b.float()
    torch.testing.assert_close(y.float(), ref, rtol=1e-2, atol=1e-2 * ref.abs().max().item())
    e = int4_w4a4_linear(x[:0], w_q, ws.float().contiguous(), 128, 0, None)
    assert e.shape == (0, 192)
