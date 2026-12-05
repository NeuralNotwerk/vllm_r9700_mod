# SPDX-License-Identifier: Apache-2.0
"""vllm-r9700-mod: RDNA4 (Radeon AI PRO R9700 / RX 9070, gfx1201) kernels for 4-bit
quantized formats that upstream vLLM only accelerates on CDNA.

Loaded by vLLM through the `vllm.general_plugins` entry point in every process
(API server and GPU workers). On any platform other than ROCm gfx12 it does
nothing. Set VLLM_R9700_MOD=0 to disable.
"""

from __future__ import annotations

__version__ = "0.3.0"

_done = False


def _register_cache_key(state: str) -> None:
    """Make the plugin's state part of vLLM's torch.compile cache key.

    vLLM hashes every entry of `vllm.envs.environment_variables` into the key.
    Without this, graphs compiled with the plugin active (which call its custom
    ops) are reused after VLLM_R9700_MOD=0 or an upgrade, and fail to load."""
    try:
        import vllm.envs as envs

        envs.environment_variables["VLLM_R9700_MOD"] = lambda: state
    except Exception:  # pragma: no cover - older/newer vLLM without the table
        pass


def register() -> None:
    global _done
    if _done:
        return
    _done = True

    from ._platform import rdna4_supported

    ok, reason = rdna4_supported()
    _register_cache_key("on-" + __version__ if ok else "off")
    from vllm.logger import init_logger

    logger = init_logger("vllm.plugins.r9700_mod")
    if not ok:
        logger.debug("vllm-r9700-mod inactive: %s", reason)
        return

    from . import _runtime_env

    for name, old, new, why in _runtime_env.apply():
        logger.info("vllm-r9700-mod: set %s=%s (was %s): %s", name, new, old, why)

    from . import int4, linear, moe

    linear.register_op()
    linear.install_linear_kernel()
    linear.patch_quark_w4a8()
    int4.register_op()
    int4.patch_wna4_int()
    moe.patch_mxfp4_moe_method()
    from . import warmup

    warmup.install()
    logger.info(
        "vllm-r9700-mod %s active: MXFP4 W4A8/W4A4 linear (compressed-tensors, "
        "Quark), INT4 W4A4 linear (compressed-tensors), MXFP4 MoE experts "
        "(W4A16/W4A8/W4A4)",
        __version__,
    )
