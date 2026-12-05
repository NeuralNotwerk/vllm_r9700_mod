# SPDX-License-Identifier: Apache-2.0
"""Plugin wiring: vLLM discovers it, selects the kernel, and the patched Quark
scheme agrees with vLLM's emulation. Needs the package installed (pip install .)."""

import pytest
import torch
from torch.nn import Module, Parameter

DEV = "cuda"


pytestmark = pytest.mark.usefixtures("plugins_loaded")


@pytest.fixture(scope="module")
def single_rank_tp(tmp_path_factory):
    """A one-process tensor-parallel group, needed to create vLLM parameters."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    init_file = tmp_path_factory.mktemp("dist") / "init"
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{init_file}",
            local_rank=0,
            backend="gloo",
        )
        initialize_model_parallel(1, 1)
        yield
    cleanup_dist_env_and_memory()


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
        "R9700MxFp4LinearKernel"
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
    assert type(kernel).__name__ == "R9700MxFp4LinearKernel"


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


def test_compressed_tensors_w4a8_no_longer_downgraded():
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a8_mxfp4 import (  # noqa: E501
        CompressedTensorsW4A8Mxfp4,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )

    scheme = CompressedTensorsW4A8Mxfp4(activation_quant_key=kFp8DynamicTokenSym)
    assert type(scheme.kernel).__name__ == "R9700MxFp4LinearKernel"
    assert scheme.kernel.config.activation_quant_key == kFp8DynamicTokenSym


def test_w4a4_mxfp4_selects_our_kernel_and_matches_emulation():
    """W4A4 MXFP4 (compressed-tensors W4A4 MXFP4, Quark w_mxfp4_a_mxfp4): our
    kernel is chosen and agrees with the upstream emulation kernel it replaces."""
    from vllm.model_executor.kernels.linear import init_mxfp4_linear_kernel
    from vllm.model_executor.kernels.linear.mxfp4.base import MxFp4LinearLayerConfig
    from vllm.model_executor.kernels.linear.mxfp4.emulation import (
        EmulationMxfp4LinearKernel,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_mxfp4 import (  # noqa: E501
        CompressedTensorsW4A4Mxfp4,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic

    assert type(CompressedTensorsW4A4Mxfp4().kernel).__name__ == "R9700MxFp4LinearKernel"
    kernel = init_mxfp4_linear_kernel(activation_quant_key=kMxfp4Dynamic)
    assert type(kernel).__name__ == "R9700MxFp4LinearKernel"

    gen = torch.Generator(device=DEV).manual_seed(5)
    layer = _layer(1024, 2048, gen)
    kernel.process_weights_after_loading(layer)
    emu = EmulationMxfp4LinearKernel(MxFp4LinearLayerConfig(kMxfp4Dynamic))
    x = torch.randn(3, 41, 2048, device=DEV, dtype=torch.bfloat16, generator=gen)
    b = torch.randn(1024, device=DEV, dtype=torch.bfloat16, generator=gen)
    y = kernel.apply_weights(layer, x, b)
    y_emu = emu.apply_weights(layer, x, b)
    assert y.shape == y_emu.shape == (3, 41, 1024)
    rel = (y.float() - y_emu.float()).norm() / y_emu.float().norm()
    assert rel < 1e-2, rel


def test_int4_w4a4_scheme_uses_native_kernel(single_rank_tp):
    """A compressed-tensors INT4-weight / dynamic-INT4-activation layer, built
    through the real scheme, picks our kernel and matches an integer reference."""
    from compressed_tensors.compressors import pack_to_int32
    from compressed_tensors.quantization import QuantizationArgs
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa4 import (  # noqa: E501
        CompressedTensorsWNA4Int,
    )

    N, K, G = 384, 1024, 128
    iq = QuantizationArgs(num_bits=4, type="int", strategy="token", symmetric=True, dynamic=True)
    scheme = CompressedTensorsWNA4Int(
        num_bits=4, strategy="group", group_size=G, symmetric=True, input_quant=iq
    )
    layer = Module()
    with torch.device(DEV):
        scheme.create_weights(
            layer, N, K, [N], K, torch.bfloat16, weight_loader=lambda *a, **k: None
        )
    assert type(scheme.kernel).__name__ == "R9700W4A4IntLinearKernel"

    gen = torch.Generator(device=DEV).manual_seed(3)
    wi = torch.randint(-8, 8, (N, K), dtype=torch.int8, device=DEV, generator=gen)
    ws = (torch.rand(N, K // G, device=DEV, generator=gen) * 0.02 + 1e-3).to(torch.bfloat16)
    layer.weight_packed.data.copy_(pack_to_int32(wi.cpu(), 4).to(DEV))
    layer.weight_scale.data.copy_(ws)
    scheme.process_weights_after_loading(layer)

    x = torch.randn(2, 9, K, device=DEV, generator=gen).to(torch.bfloat16)
    y = scheme.apply_weights(layer, x, None)
    assert y.shape == (2, 9, N)
    x2 = x.reshape(-1, K).float()
    s = x2.abs().amax(-1, keepdim=True) / torch.tensor(7.5, device=DEV)
    qa = torch.round(x2 / s).clamp(-8, 7)
    ref = (qa * s) @ (wi.float() * ws.float().repeat_interleave(G, dim=1)).T
    rel = (y.reshape(-1, N).float() - ref).norm() / ref.norm()
    assert rel < 1e-2, rel


def test_int4_weight_only_untouched(single_rank_tp):
    """Without INT4 activation quantization the upstream kernel choice stands."""
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa4 import (  # noqa: E501
        CompressedTensorsWNA4Int,
    )

    scheme = CompressedTensorsWNA4Int(num_bits=4, strategy="group", group_size=128)
    layer = Module()
    with torch.device(DEV):
        scheme.create_weights(
            layer, 256, 512, [256], 512, torch.bfloat16, weight_loader=lambda *a, **k: None
        )
    assert type(scheme.kernel).__name__ != "R9700W4A4IntLinearKernel"


def test_plugin_state_is_part_of_compile_cache_key():
    import vllm.envs as envs

    import vllm_r9700_mod

    assert envs.compile_factors()["VLLM_R9700_MOD"] == "on-" + vllm_r9700_mod.__version__
