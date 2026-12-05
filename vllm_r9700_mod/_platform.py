# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import functools
import os


def disabled_by_env() -> bool:
    return os.environ.get("VLLM_R9700_MOD", "1").strip().lower() in ("0", "false", "off")


@functools.cache
def rdna4_supported() -> tuple[bool, str | None]:
    """Whether this process runs on ROCm with an RDNA4 (gfx12) GPU and Triton."""
    if disabled_by_env():
        return False, "disabled by VLLM_R9700_MOD=0"
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return False, "only targets ROCm"
    from vllm.platforms import rocm

    if not rocm.on_gfx12x() or rocm.on_gfx1250():
        return False, "requires RDNA4 (gfx1200/gfx1201)"
    try:
        import triton  # noqa: F401
    except ImportError:
        return False, "triton is not installed"
    return True, None
