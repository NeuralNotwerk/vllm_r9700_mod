# SPDX-License-Identifier: Apache-2.0
"""Plugin wiring: vLLM discovers it, selects the kernel, and the patched Quark
scheme agrees with vLLM's emulation. Needs the package installed (pip install .)."""

import pytest
import torch
from torch.nn import Module, Parameter

DEV = "cuda"


@pytest.fixture(scope="module", autouse=True)
def plugins_loaded():
    from vllm.plugins import load_general_plugins

    load_general_plugins()


def _layer(N, K, gen, input_scale=None):
    layer = Module()
    layer.weight = Parameter(
        torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=DEV, generator=gen),
        requires_grad=False,
    )
    layer.weight_scale = Parameter(
        torch.randint(119, 126, (N, K // 32), dtype=torch.uint8, device=DEV, generator=gen),
        requires_grad=False,
    )
    if input_scale is not None:
        layer.input_scale = Parameter(input_scale, requires_grad=False)
    return layer


def test_entry_point_registered_kernel_first():
    from vllm.model_executor.kernels.linear import _POSSIBLE_MXFP4_KERNELS
    from vllm.platforms import PlatformEnum

    assert _POSSIBLE_MXFP4_KERNELS[PlatformEnum.ROCM][0].__name__ == (
        "R9700W4A8MxFp4LinearKernel"
    )


def test_compressed_tensors_key_selects_our_kernel():
    from vllm.model_executor.kernels.linear import init_mxfp4_linear_kernel
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
        create_fp8_quant_key,
    )

    # Exactly the key compressed-tensors builds for a token-strategy dynamic FP8 input.
    key = create_fp8_quant_key(static=False, group_shape=GroupShape.PER_TOKEN)
    kernel = init_mxfp4_linear_kernel(activation_quant_key=key)
    assert type(kernel).__name__ == "R9700W4A8MxFp4LinearKernel"


def test_compressed_tensors_kernel_runs():
    from vllm.model_executor.kernels.linear import init_mxfp4_linear_kernel
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4

    gen = torch.Generator(device=DEV).manual_seed(0)
    layer = _layer(1024, 2048, gen)
    kernel = init_mxfp4_linear_kernel(activation_quant_key=kFp8DynamicTokenSym)
    kernel.process_weights_after_loading(layer)
    x = torch.randn(2, 5, 2048, device=DEV, dtype=torch.bfloat16, generator=gen)
    y = kernel.apply_weights(layer, x)
    assert y.shape == (2, 5, 1024)
    ref = x.float() @ dequant_mxfp4(layer.weight, layer.weight_scale, torch.bfloat16).float().T
    rel = (y.float() - ref).norm() / ref.norm()
    assert rel < 0.05, rel


def test_quark_w4a8_patched_matches_emulation():
    from vllm.model_executor.layers.quantization.quark.schemes.quark_w4a8_mxfp4_fp8 import (
        QuarkW4A8_MXFP4_FP8,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticTensorSym,
    )

    assert QuarkW4A8_MXFP4_FP8._r9700_patched
    gen = torch.Generator(device=DEV).manual_seed(1)
    x = torch.randn(37, 2048, device=DEV, dtype=torch.bfloat16, generator=gen)
    scale = (x.abs().max().float() / 448.0).reshape(1)
    layer = _layer(768, 2048, gen, input_scale=scale.clone())
    scheme = QuarkW4A8_MXFP4_FP8(kFp8StaticTensorSym)
    assert not scheme.use_aiter_kernel
    scheme.process_weights_after_loading(layer)
    y = scheme.apply_weights(layer, x)
    y_emu = scheme._apply_emulation(layer, x)
    # Identical FP8 activations and weights; differences are accumulation order
    # plus the emulation path's bf16 GEMM.
    rel = (y.float() - y_emu.float()).norm() / y_emu.float().norm()
    assert rel < 1e-2, rel


def test_disabled_by_env(monkeypatch):
    from vllm_r9700_mod import _platform

    _platform.rdna4_supported.cache_clear()
    monkeypatch.setenv("VLLM_R9700_MOD", "0")
    try:
        assert _platform.rdna4_supported()[0] is False
    finally:
        _platform.rdna4_supported.cache_clear()
