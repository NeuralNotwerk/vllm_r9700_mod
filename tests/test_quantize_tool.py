# SPDX-License-Identifier: Apache-2.0
"""tools/quantize_mxfp4.py: E2M1 rounding and layout against vLLM's decoder."""

import importlib.util
import os

import torch

_spec = importlib.util.spec_from_file_location(
    "quantize_mxfp4",
    os.path.join(os.path.dirname(__file__), "..", "tools", "quantize_mxfp4.py"),
)
qt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qt)

GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _brute(v: float) -> int:
    a = min(abs(v), 6.0)
    d = [abs(a - g) for g in GRID]
    best = min(d)
    cands = [i for i, x in enumerate(d) if x == best]
    i = next((c for c in cands if c % 2 == 0), cands[0]) if len(cands) > 1 else cands[0]
    return i | (8 if v < 0 and i > 0 else 0)


def test_e2m1_rounding_matches_brute_force():
    vals = torch.tensor(
        [x / 8 for x in range(-60, 61)] + [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -5.0]
    )
    codes = qt._encode_e2m1(vals)
    want = torch.tensor([_brute(float(v)) for v in vals], dtype=torch.uint8)
    assert torch.equal(codes, want)


def test_layout_matches_vllm_dequant():
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4

    torch.manual_seed(0)
    w = torch.randn(64, 256, device="cuda") * torch.rand(64, 1, device="cuda")
    q, s = qt.quantize_mxfp4(w)
    assert q.shape == (64, 128) and s.shape == (64, 8)
    ours = (qt._E2M1.cuda()[(torch.stack([q & 15, q >> 4], -1).reshape(64, 256) & 7).long()]
            * torch.where(torch.stack([q & 15, q >> 4], -1).reshape(64, 256) >= 8, -1.0, 1.0)
            * torch.exp2(s.float() - 127).repeat_interleave(32, 1))
    ref = dequant_mxfp4(q, s, torch.bfloat16).float()
    torch.testing.assert_close(ref, ours.bfloat16().float(), rtol=0, atol=0)
    # Quantization error of MXFP4 RTN with scale search stays small.
    rel = (ref - w).norm() / w.norm()
    assert rel < 0.12, rel


def test_scale_search_never_worse_than_ocp_rule():
    torch.manual_seed(1)
    w = torch.randn(32, 512) * 3
    q, s = qt.quantize_mxfp4(w)
    x = w.reshape(32, -1, 32)
    e0 = torch.floor(torch.log2(x.abs().amax(-1))) - 2
    assert ((s.float() - 127) - e0).abs().max() <= 1
