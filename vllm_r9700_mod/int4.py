# SPDX-License-Identifier: Apache-2.0
"""vLLM integration of the RDNA4 INT4 W4A4 kernel (native IU4 WMMA).

compressed-tensors checkpoints with INT4 weights and dynamic INT4 activations
load as `CompressedTensorsWNA4Int`. Upstream picks a weight-only mixed-precision
kernel on ROCm, and only the CUDA Humming backend reads the INT4 activation
config, so on RDNA4 those layers silently run as W4A16. We wrap
`create_weights` so that for symmetric INT4 weights with symmetric dynamic
INT4 activations the scheme gets `R9700W4A4IntLinearKernel` instead.
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearKernel,
    MPLinearLayerConfig,
)
from vllm.model_executor.utils import replace_parameter
from vllm.scalar_type import scalar_types
from vllm.utils.torch_utils import direct_register_custom_op

from ._platform import rdna4_supported

logger = init_logger("vllm.plugins.r9700_mod")

_OP_NAME = "r9700_int4_w4a4_linear"


def _op_impl(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    w_group: int,
    a_group: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    from .ops.int4_w4a4 import int4_w4a4_linear

    return int4_w4a4_linear(x_2d, w_q, w_scale, w_group, a_group, bias)


def _op_fake(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    w_group: int,
    a_group: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return torch.empty((x_2d.shape[0], w_q.shape[0]), dtype=x_2d.dtype, device=x_2d.device)


def register_op() -> None:
    if not hasattr(torch.ops.vllm, _OP_NAME):
        direct_register_custom_op(
            op_name=_OP_NAME, op_func=_op_impl, mutates_args=[], fake_impl=_op_fake
        )


class R9700W4A4IntLinearKernel(MPLinearKernel):
    """Symmetric INT4 weights (compressed-tensors pack-quantized, per-group or
    per-channel scales) x dynamic symmetric INT4 activations (per token or per
    group) on RDNA4's V_WMMA_I32_16X16X32_IU4."""

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        ok, reason = rdna4_supported()
        if not ok:
            return ok, reason
        from .ops.int4_w4a4 import extension_available

        return extension_available()

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if c.weight_type != scalar_types.uint4b8:
            return False, f"needs symmetric int4 weights (uint4b8), got {c.weight_type}"
        if c.zero_points:
            return False, "asymmetric (zero-point) weights are not supported"
        if c.act_type not in (torch.bfloat16, torch.float16):
            return False, f"activations must be bf16/fp16, got {c.act_type}"
        k = c.partition_weight_shape[0]
        if k % 32:
            return False, f"K={k} must be a multiple of 32"
        g = c.group_size
        if g != -1 and (g % 32 or k % g):
            return False, f"weight group size {g} must be a multiple of 32 dividing K={k}"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from .ops.int4_w4a4 import weight_offset_to_signed_

        cfg = getattr(layer, "_humming_input_quant_config", None)
        if not cfg or cfg.get("num_bits") != 4:
            raise ValueError(
                "R9700W4A4IntLinearKernel needs the layer's int4 activation config"
            )
        k = self.config.partition_weight_shape[0]
        self.a_group = int(cfg.get("group_size") or 0) if cfg["strategy"] == "group" else 0
        if self.a_group and (self.a_group % 32 or k % self.a_group):
            raise ValueError(
                f"activation group size {self.a_group} must be a multiple of 32 "
                f"dividing K={k}"
            )
        self.w_group = 0 if self.config.group_size == -1 else self.config.group_size

        w_q, w_s, _ = self._get_weight_params(layer)
        if w_q.dtype != torch.int32 or tuple(w_q.shape) != (w_q.shape[0], k // 8):
            raise ValueError(
                f"expected pack-quantized int32 weights [N, K/8], got {w_q.dtype} "
                f"{tuple(w_q.shape)}"
            )
        packed = weight_offset_to_signed_(w_q.data.contiguous())
        replace_parameter(
            layer, self.w_q_name, torch.nn.Parameter(packed.contiguous(), requires_grad=False)
        )
        n_groups = 1 if self.w_group == 0 else k // self.w_group
        scale = w_s.data.to(torch.float32).reshape(w_s.shape[0], -1)
        if scale.shape[1] != n_groups:
            raise ValueError(f"weight scale shape {tuple(w_s.shape)} != [N, {n_groups}]")
        replace_parameter(
            layer, self.w_s_name, torch.nn.Parameter(scale.contiguous(), requires_grad=False)
        )
        self._retire_unused_zp(layer)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        out = getattr(torch.ops.vllm, _OP_NAME)(
            x_2d,
            getattr(layer, self.w_q_name),
            getattr(layer, self.w_s_name),
            self.w_group,
            self.a_group,
            bias,
        )
        return out.reshape(*x.shape[:-1], out.shape[-1])


def _wants_int4_w4a4(scheme) -> bool:
    iq = scheme.input_quant
    if iq is None or scheme.num_bits != 4 or not scheme.symmetric:
        return False
    t = iq.type.value if hasattr(iq.type, "value") else iq.type
    strategy = iq.strategy.value if hasattr(iq.strategy, "value") else iq.strategy
    if not (iq.num_bits == 4 and t == "int" and iq.symmetric and iq.dynamic):
        return False
    if strategy == "group" and (not iq.group_size or iq.group_size % 32):
        return False
    return strategy in ("token", "group")


def patch_wna4_int() -> None:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_wNa4 as mod,
    )

    cls = mod.CompressedTensorsWNA4Int
    if getattr(cls, "_r9700_patched", False):
        return
    orig_create = cls.create_weights

    def create_weights(self, layer, *args, **kwargs):
        if not (_wants_int4_w4a4(self) and R9700W4A4IntLinearKernel.is_supported()[0]):
            return orig_create(self, layer, *args, **kwargs)
        orig_choose = mod.choose_mp_linear_kernel

        def choose(c, *a, **k):
            ok, reason = R9700W4A4IntLinearKernel.can_implement(c)
            if ok:
                logger.info_once(
                    "[vllm-r9700-mod] CompressedTensorsWNA4Int uses the RDNA4 "
                    "INT4 WMMA W4A4 kernel."
                )
                return R9700W4A4IntLinearKernel
            logger.info_once("[vllm-r9700-mod] INT4 W4A4 not used: %s", reason)
            return orig_choose(c, *a, **k)

        mod.choose_mp_linear_kernel = choose
        try:
            return orig_create(self, layer, *args, **kwargs)
        finally:
            mod.choose_mp_linear_kernel = orig_choose

    cls.create_weights = create_weights
    cls._r9700_patched = True
