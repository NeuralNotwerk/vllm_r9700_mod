# SPDX-License-Identifier: Apache-2.0
"""MoE hook: experts selection and agreement with vLLM's emulation experts.

Needs a vLLM whose HIP extensions include RDNA4 code (moe_align_block_size,
moe_sum): the image built from this repo's Dockerfile."""

import types

import pytest
import torch

DEV = "cuda"


def _moe_config(E, top_k, H, I):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    return FusedMoEConfig(
        num_experts=E,
        experts_per_token=top_k,
        hidden_dim=H,
        intermediate_size=I,
        num_local_experts=E,
        num_logical_experts=E,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device=DEV,
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=512,
    )


def _run(experts, x, w13, w2, topk_w, topk_ids, E):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    M, K = x.shape
    N = w13.shape[1]
    top_k = topk_ids.shape[1]
    ws1, ws2, out_shape = experts.workspace_shapes(
        M, N, K, top_k, E, E, None, MoEActivation.SILU
    )
    ws13 = torch.empty(ws1, device=DEV, dtype=x.dtype)
    ws2t = torch.empty(ws2, device=DEV, dtype=x.dtype)
    out = torch.empty(out_shape, device=DEV, dtype=x.dtype)
    experts.apply(
        out, x, w13, w2, topk_w, topk_ids, MoEActivation.SILU, E, None,
        None, None, ws13, ws2t, None, False,
    )
    return out


@pytest.mark.parametrize("T", [1, 7, 130])
def test_w4a16_experts_match_upstream_emulation(plugins_loaded, T):
    from vllm.model_executor.layers.fused_moe.config import mxfp4_w4a16_moe_quant_config
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
        OCP_MXQuantizationEmulationTritonExperts as Emulation,
    )
    from vllm_r9700_mod.moe import _experts_cls

    E, top_k, H, I = 32, 4, 512, 256
    g = torch.Generator(device=DEV).manual_seed(T)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=DEV, generator=g)
    s13 = torch.randint(118, 122, (E, 2 * I, H // 32), dtype=torch.uint8, device=DEV, generator=g)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=DEV, generator=g)
    s2 = torch.randint(118, 122, (E, H, I // 32), dtype=torch.uint8, device=DEV, generator=g)
    x = torch.randn(T, H, device=DEV, generator=g).bfloat16()
    topk_w, topk_ids = torch.topk(
        torch.softmax(torch.randn(T, E, device=DEV, generator=g), -1), top_k, -1
    )
    topk_ids = topk_ids.to(torch.int32)

    cfg = _moe_config(E, top_k, H, I)
    ref = _run(Emulation(cfg, mxfp4_w4a16_moe_quant_config(w1_scale=s13, w2_scale=s2)),
               x, w13, w2, topk_w, topk_ids, E)
    ours = _run(_experts_cls("bf16")(cfg, mxfp4_w4a16_moe_quant_config(w1_scale=s13, w2_scale=s2)),
                x, w13, w2, topk_w, topk_ids, E)
    rel = (ours.float() - ref.float()).norm() / ref.float().norm()
    assert rel < 1e-2, rel


def test_ct_fp8_key_selects_w4a8_experts(plugins_loaded):
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
        OCP_MXQuantizationEmulationTritonExperts as Emulation,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from compressed_tensors.quantization import QuantizationArgs
    from vllm_r9700_mod.moe import _maybe_swap

    key = CompressedTensorsConfig._fp8_dynamic_input_key(
        QuantizationArgs(num_bits=8, type="float", symmetric=True, strategy="token", dynamic=True)
    )
    m = types.SimpleNamespace(
        mxfp4_backend=Mxfp4MoeBackend.EMULATION, experts_cls=Emulation, activation_key=key
    )
    _maybe_swap(m)
    assert m.experts_cls.act_mode == "fp8"

    m = types.SimpleNamespace(
        mxfp4_backend=Mxfp4MoeBackend.EMULATION, experts_cls=Emulation, activation_key=None
    )
    _maybe_swap(m)
    assert m.experts_cls.act_mode == "bf16"


def test_mxfp4_moe_method_is_patched(plugins_loaded):
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    assert getattr(Mxfp4MoEMethod, "_r9700_patched", False)
