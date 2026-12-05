# SPDX-License-Identifier: Apache-2.0
"""vLLM integration of the RDNA4 MXFP4 linear kernels (W4A8 and W4A4).

Entry points in vLLM that reach MXFP4 dense layers:

* The MXFP4 linear-kernel registry (`init_mxfp4_linear_kernel`), used by
  compressed-tensors W4A8 (dynamic per-token FP8 activations), compressed-tensors
  W4A4 MXFP4 and Quark `w_mxfp4_a_mxfp4` (`QuarkOCP_MX`, dynamic MXFP4
  activations). We put `R9700MxFp4LinearKernel` at the front of the ROCm list.
* Quark `w_mxfp4_a_fp8` checkpoints use `QuarkW4A8_MXFP4_FP8`, which hard-codes
  "AITER kernel, else emulation" and never consults the registry. We wrap its
  `apply_weights` so that on gfx12 the emulation branch runs our kernel instead.
"""

from __future__ import annotations

import torch
from torch.nn.parameter import Parameter

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp4.base import (
    MxFp4LinearKernel,
    MxFp4LinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8DynamicTokenSym,
    kFp8StaticTensorSym,
    kMxfp4Dynamic,
    kMxfp4Static,
)
from vllm.utils.torch_utils import direct_register_custom_op

from ._platform import rdna4_supported

logger = init_logger("vllm.plugins.r9700_mod")

_SUPPORTED_ACT_KEYS = (kFp8DynamicTokenSym, kFp8StaticTensorSym, kMxfp4Dynamic)
_OP_NAME = "r9700_mxfp4_w4a8_linear"
_OP_NAME_W4A4 = "r9700_mxfp4_w4a4_linear"


def _op_impl(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    input_scale: torch.Tensor | None,
) -> torch.Tensor:
    from .ops.mxfp4_w4a8 import mxfp4_w4a8_linear

    return mxfp4_w4a8_linear(x_2d, weight, weight_scale, bias, input_scale)


def _op_fake(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    input_scale: torch.Tensor | None,
) -> torch.Tensor:
    return torch.empty(
        (x_2d.shape[0], weight.shape[0]), dtype=x_2d.dtype, device=x_2d.device
    )


def _op_w4a4_impl(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    from .ops.mxfp4_w4a8 import mxfp4_w4a4_linear

    return mxfp4_w4a4_linear(x_2d, weight, weight_scale, bias)


def _op_w4a4_fake(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return _op_fake(x_2d, weight, weight_scale, bias, None)


def register_op() -> None:
    """Register the GEMMs as opaque torch ops so torch.compile does not trace
    into Triton launch code. Idempotent."""
    for name, impl, fake in (
        (_OP_NAME, _op_impl, _op_fake),
        (_OP_NAME_W4A4, _op_w4a4_impl, _op_w4a4_fake),
    ):
        if not hasattr(torch.ops.vllm, name):
            direct_register_custom_op(
                op_name=name, op_func=impl, mutates_args=[], fake_impl=fake
            )


def _2d(x):
    x_2d = x.reshape(-1, x.shape[-1])
    return x_2d if x_2d.is_contiguous() else x_2d.contiguous()


def _apply(layer, x, bias, input_scale):
    out = getattr(torch.ops.vllm, _OP_NAME)(
        _2d(x), layer.weight, layer.weight_scale, bias, input_scale
    )
    return out.reshape(*x.shape[:-1], out.shape[-1])


def _apply_w4a4(layer, x, bias):
    out = getattr(torch.ops.vllm, _OP_NAME_W4A4)(
        _2d(x), layer.weight, layer.weight_scale, bias
    )
    return out.reshape(*x.shape[:-1], out.shape[-1])


def _check_layout(name: str, weight: torch.Tensor, weight_scale: torch.Tensor):
    if weight.dtype != torch.uint8 or weight_scale.dtype != torch.uint8:
        raise ValueError(
            f"{name} expects uint8 packed weights and uint8 E8M0 scales, got "
            f"{weight.dtype} and {weight_scale.dtype}"
        )
    n, k_half = weight.shape
    k = 2 * k_half
    if k % 32 or tuple(weight_scale.shape) != (n, k // 32):
        raise ValueError(
            f"{name} expects weight [N, K/2] and weight_scale [N, K/32] with "
            f"K % 32 == 0, got {tuple(weight.shape)} and {tuple(weight_scale.shape)}"
        )


class R9700MxFp4LinearKernel(MxFp4LinearKernel):
    """MXFP4 weights on RDNA4 (gfx1200/gfx1201) with either

    * FP8 E4M3 activations (W4A8): per-token dynamic or per-tensor static, or
    * MXFP4 activations (W4A4): dynamic per-32 E8M0 scales, quantized with
      the same rounding as AMD Quark / vLLM's emulation.

    Weights stay in the checkpoint layout. Both run on FP8 WMMA with exact
    E2M1 products (RDNA4 has no FP4 matrix instructions)."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return rdna4_supported()

    @classmethod
    def _supports_quant_scheme(
        cls, weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kMxfp4Static and activation_key in _SUPPORTED_ACT_KEYS

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        if config.activation_quant_key not in _SUPPORTED_ACT_KEYS:
            return False, (
                "only FP8 per-token dynamic / per-tensor static or MXFP4 dynamic "
                "activations, got "
                f"{config.activation_quant_key}"
            )
        return True, None

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # Per-token activation scales and a per-row reduction: each output row
        # depends only on its own input row.
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _check_layout(type(self).__name__, layer.weight.data, layer.weight_scale.data)
        layer.weight = Parameter(layer.weight.data.contiguous(), requires_grad=False)
        layer.weight_scale = Parameter(
            layer.weight_scale.data.contiguous(), requires_grad=False
        )
        self._static_scale = self.config.activation_quant_key == kFp8StaticTensorSym
        self._w4a4 = self.config.activation_quant_key == kMxfp4Dynamic

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._w4a4:
            return _apply_w4a4(layer, x, bias)
        input_scale = layer.input_scale if self._static_scale else None
        return _apply(layer, x, bias, input_scale)


def install_linear_kernel() -> None:
    """Put our kernel first in the ROCm MXFP4 list. `register_linear_kernel`
    appends, which would leave it behind EmulationMxfp4LinearKernel (always
    usable), so we insert at the front instead."""
    from vllm.model_executor.kernels.linear import _POSSIBLE_MXFP4_KERNELS
    from vllm.platforms import PlatformEnum

    kernels = _POSSIBLE_MXFP4_KERNELS.setdefault(PlatformEnum.ROCM, [])
    if R9700MxFp4LinearKernel not in kernels:
        kernels.insert(0, R9700MxFp4LinearKernel)


def patch_quark_w4a8() -> None:
    """Route QuarkW4A8_MXFP4_FP8's emulation branch to our kernel on RDNA4."""
    from vllm.model_executor.layers.quantization.quark.schemes import (
        quark_w4a8_mxfp4_fp8 as mod,
    )

    cls = mod.QuarkW4A8_MXFP4_FP8
    if getattr(cls, "_r9700_patched", False):
        return
    orig_apply = cls.apply_weights
    orig_pwal = cls.process_weights_after_loading

    def process_weights_after_loading(self, layer):
        orig_pwal(self, layer)
        if not self.use_aiter_kernel:
            _check_layout(cls.__name__, layer.weight.data, layer.weight_scale.data)
            logger.info_once(
                "[vllm-r9700-mod] QuarkW4A8_MXFP4_FP8 uses the RDNA4 Triton "
                "W4A8 kernel instead of emulation."
            )

    def apply_weights(self, layer, x, bias=None):
        if self.use_aiter_kernel:
            return orig_apply(self, layer, x, bias)
        return _apply(layer, x, bias, layer.input_scale)

    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply_weights = apply_weights
    cls._r9700_patched = True
