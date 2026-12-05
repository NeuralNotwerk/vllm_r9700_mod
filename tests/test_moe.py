# SPDX-License-Identifier: Apache-2.0
"""Grouped MXFP4 MoE kernel against a per-token reference that uses the same
activation quantization and dequantized weights."""

import pytest
import torch
import torch.nn.functional as F

from vllm_r9700_mod.ops.mxfp4_moe import fused_moe_mxfp4
from vllm_r9700_mod.ops.mxfp4_w4a8 import quant_fp8_per_token, quant_mxfp4_act

DEV = "cuda"
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_E2M1 = _E2M1 + [-v for v in _E2M1]


def _deq(w, ws):
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=w.device)
    vals = torch.stack([lut[(w & 0xF).long()], lut[(w >> 4).long()]], -1)
    vals = vals.reshape(*w.shape[:-1], -1)
    return vals * torch.exp2(ws.float() - 127.0).repeat_interleave(32, dim=-1)


def _qdq(x, act):
    if act == "bf16":
        return x.float()
    if act == "mxfp4":
        q, s = quant_mxfp4_act(x)
        return q.float() * torch.exp2(s.float() - 127.0).repeat_interleave(32, dim=1)
    q, s = quant_fp8_per_token(x)
    return q.float() * s[:, None]


def silu_and_mul(dst, src):
    i = src.shape[-1] // 2
    dst.copy_(F.silu(src[:, :i].float()) * src[:, i:].float())


def _rand_experts(E, N, K, gen):
    w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=DEV, generator=gen)
    # E8M0 exponents such that dequantized weights are O(0.05)
    ws = torch.randint(118, 122, (E, N, K // 32), dtype=torch.uint8, device=DEV, generator=gen)
    return w, ws


def _reference(x, w13, s13, w2, s2, topk_w, topk_ids, act, expert_map=None):
    T, H = x.shape
    top_k = topk_ids.shape[1]
    xq = _qdq(x, act)
    W13 = _deq(w13, s13)
    W2 = _deq(w2, s2)
    rows = []
    for t in range(T):
        for k in range(top_k):
            e = int(topk_ids[t, k])
            if expert_map is not None:
                e = int(expert_map[e])
            if e < 0:
                rows.append(None)
                continue
            rows.append((t, k, e))
    I = W13.shape[1] // 2
    c1 = torch.zeros(T * top_k, 2 * I, device=DEV)
    for idx, r in enumerate(rows):
        if r is not None:
            c1[idx] = W13[r[2]] @ xq[r[0]]
    c1 = c1.to(x.dtype)
    c2 = torch.empty(T * top_k, I, device=DEV, dtype=x.dtype)
    silu_and_mul(c2, c1)
    c2q = _qdq(c2, act)
    out = torch.zeros(T, H, device=DEV)
    for idx, r in enumerate(rows):
        if r is not None:
            t, k, e = r
            out[t] += float(topk_w[t, k]) * (W2[e] @ c2q[idx])
    return out


TOL = {"bf16": 0.01, "fp8": 0.02, "mxfp4": 0.05}


@pytest.mark.parametrize("act", ["bf16", "fp8", "mxfp4"])
@pytest.mark.parametrize(
    "T,E,H,I,top_k",
    [(1, 16, 512, 256, 4), (5, 16, 512, 256, 4), (64, 8, 256, 128, 2), (300, 32, 512, 256, 4),
     (2, 256, 2048, 512, 8)],
)
def test_fused_moe_matches_reference(T, E, H, I, top_k, act):
    gen = torch.Generator(device=DEV).manual_seed(T * 7 + E + H + I + top_k + len(act))
    w13, s13 = _rand_experts(E, 2 * I, H, gen)
    w2, s2 = _rand_experts(E, H, I, gen)
    x = torch.randn(T, H, device=DEV, generator=gen).to(torch.bfloat16)
    logits = torch.randn(T, E, device=DEV, generator=gen)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), top_k, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    y = fused_moe_mxfp4(x, w13, s13, w2, s2, topk_w, topk_ids, silu_and_mul, act=act)
    ref = _reference(x, w13, s13, w2, s2, topk_w, topk_ids, act)
    rel = (y.float() - ref).norm() / ref.norm()
    # Differences: bf16 rounding of the two intermediate caches, which then
    # flips a few FP8/MXFP4 activation roundings.
    assert rel < TOL[act], rel


def test_expert_parallel_map_skips_remote_experts():
    gen = torch.Generator(device=DEV).manual_seed(77)
    E_glob, E_loc, H, I, top_k, T = 16, 8, 256, 128, 4, 21
    w13, s13 = _rand_experts(E_loc, 2 * I, H, gen)
    w2, s2 = _rand_experts(E_loc, H, I, gen)
    expert_map = torch.full((E_glob,), -1, dtype=torch.int32, device=DEV)
    expert_map[4:12] = torch.arange(E_loc, dtype=torch.int32, device=DEV)
    x = torch.randn(T, H, device=DEV, generator=gen).to(torch.bfloat16)
    topk_w, topk_ids = torch.topk(torch.rand(T, E_glob, device=DEV, generator=gen), top_k, -1)
    topk_ids = topk_ids.to(torch.int32)
    y = fused_moe_mxfp4(
        x, w13, s13, w2, s2, topk_w, topk_ids, silu_and_mul,
        expert_map=expert_map, global_num_experts=E_glob,
    )
    ref = _reference(x, w13, s13, w2, s2, topk_w, topk_ids, "fp8", expert_map)
    rel = (y.float() - ref).norm() / ref.norm()
    assert rel < 0.02, rel


def test_empty_batch():
    gen = torch.Generator(device=DEV).manual_seed(3)
    w13, s13 = _rand_experts(8, 256, 256, gen)
    w2, s2 = _rand_experts(8, 256, 128, gen)
    x = torch.empty(0, 256, device=DEV, dtype=torch.bfloat16)
    ids = torch.empty(0, 2, device=DEV, dtype=torch.int32)
    w = torch.empty(0, 2, device=DEV)
    y = fused_moe_mxfp4(x, w13, s13, w2, s2, w, ids, silu_and_mul)
    assert y.shape == (0, 256)
