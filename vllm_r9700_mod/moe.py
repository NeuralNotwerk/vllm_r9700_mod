# SPDX-License-Identifier: Apache-2.0
"""MXFP4 MoE experts for RDNA4, wired into vLLM's `Mxfp4MoEMethod`.

On gfx1200/gfx1201 vLLM's MXFP4 MoE oracle finds no native backend and picks
EMULATION (dequantize every routed expert to BF16, then the generic Triton MoE).
For compressed-tensors W4A8 checkpoints the method also passes no activation
key, so the FP8 activations the checkpoint declares are dropped and the experts
run as W4A16.

The hook below keeps the EMULATION backend (so weights stay in the plain OCP MX
layout: [E, N, K/2] uint8 E2M1 pairs, [E, N, K/32] uint8 E8M0 scales) and only
replaces the experts class with one that runs the grouped RDNA4 kernel. The
activation format follows the method's `activation_key`:

    FP8 dynamic per-token  -> W4A8 (FP8 WMMA)
    MXFP4 dynamic          -> W4A4 (FP8 WMMA, exact MXFP4 values)
    none                   -> W4A16 (BF16/FP16 WMMA)

Configurations the kernel does not cover (LoRA, expert biases, other
activation formats, non-MXFP4 OCP MX schemes) are handed back to upstream's
emulation path unchanged.
"""

from __future__ import annotations

import functools

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.plugins.r9700_mod")


def _act_mode_for_key(activation_key) -> str | None:
    """Map a vLLM QuantKey to the kernel's activation mode, or None."""
    if activation_key is None:
        return "bf16"
    from vllm.model_executor.layers.quantization.utils import quant_utils as qu

    if activation_key == getattr(qu, "kFp8DynamicTokenSym", object()):
        return "fp8"
    if activation_key == getattr(qu, "kMxfp4Dynamic", object()):
        return "mxfp4"
    return None


@functools.cache
def _experts_cls(act: str):
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
        OCP_MXQuantizationEmulationTritonExperts as Emulation,
    )

    class R9700Mxfp4Experts(Emulation):
        """Grouped MXFP4 experts on RDNA4 WMMA (activation mode fixed per class)."""

        act_mode = act

        def __init__(self, moe_config, quant_config):
            super().__init__(moe_config, quant_config)
            logger.info_once(
                "vllm-r9700-mod: MXFP4 MoE experts on RDNA4 kernel (activations: %s)",
                act,
            )

        def _native_ok(self, w1, expert_map) -> bool:
            return (
                self._lora_context is None
                and self.quant_config.w1_bias is None
                and self.quant_config.w2_bias is None
                and w1.dtype == torch.uint8
                and (self.ocp_mx_scheme or "").startswith("w_mxfp4")
            )

        def apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        ):
            if not self._native_ok(w1, expert_map) or a1q_scale is not None:
                return super().apply(
                    output, hidden_states, w1, w2, topk_weights, topk_ids,
                    activation, global_num_experts, expert_map, a1q_scale,
                    a2_scale, workspace13, workspace2, expert_tokens_meta,
                    apply_router_weight_on_input,
                )
            from .ops.mxfp4_moe import fused_moe_mxfp4

            def act_and_mul(dst, src):
                self.activation(activation, dst, src)

            def finalize(cache3, out):
                self._finalize_expert_output(cache3, out, topk_ids, expert_map)

            fused_moe_mxfp4(
                hidden_states,
                w1,
                self.w1_scale_val,
                w2,
                self.w2_scale_val,
                topk_weights,
                topk_ids,
                act_and_mul,
                act=act,
                expert_map=expert_map,
                global_num_experts=global_num_experts,
                out=output,
                apply_router_weight=self._apply_router_weight_in_gemm2(
                    apply_router_weight_on_input
                ),
                workspace13=workspace13,
                workspace2=workspace2,
                finalize=finalize,
            )

    R9700Mxfp4Experts.__name__ = R9700Mxfp4Experts.__qualname__ = (
        f"R9700Mxfp4Experts_{act}"
    )
    return R9700Mxfp4Experts


def _maybe_swap(method) -> None:
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
        OCP_MXQuantizationEmulationTritonExperts as Emulation,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend

    if getattr(method, "mxfp4_backend", None) != Mxfp4MoeBackend.EMULATION:
        return
    cls = getattr(method, "experts_cls", None)
    if cls is not Emulation:
        return
    act = _act_mode_for_key(getattr(method, "activation_key", None))
    if act is None:
        logger.info_once(
            "vllm-r9700-mod: MXFP4 MoE activation key %s not supported; "
            "keeping upstream emulation",
            method.activation_key,
        )
        return
    method.experts_cls = _experts_cls(act)


def patch_mxfp4_moe_method() -> None:
    """Wrap `Mxfp4MoEMethod.__init__` (and so every subclass, e.g.
    compressed-tensors W4A8/W4A4 MXFP4) to use the RDNA4 experts."""
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    if getattr(Mxfp4MoEMethod, "_r9700_patched", False):
        return
    orig_init = Mxfp4MoEMethod.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _maybe_swap(self)

    Mxfp4MoEMethod.__init__ = __init__
    Mxfp4MoEMethod._r9700_patched = True
