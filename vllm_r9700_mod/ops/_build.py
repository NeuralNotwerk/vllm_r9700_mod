# SPDX-License-Identifier: Apache-2.0
"""Build helper for the plugin's HIP extensions (torch.utils.cpp_extension)."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

CSRC = Path(__file__).resolve().parent.parent / "csrc"


def staged_source(name: str) -> str:
    """Copy csrc/<name> to a writable cache dir: torch's ROCm build hipifies
    sources in place, which must not touch the installed package."""
    path = CSRC / name
    src = path.read_bytes()
    root = Path(
        os.environ.get("VLLM_R9700_MOD_CACHE")
        or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vllm_r9700_mod"
    )
    dst = root / "src" / hashlib.sha256(src).hexdigest()[:16] / name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(f".tmp{os.getpid()}")
        shutil.copyfile(path, tmp)
        os.replace(tmp, dst)
    return str(dst)


def build(module_name: str, source: str):
    """JIT-build (or load the cached build of) one extension for RDNA4 only."""
    from torch.utils.cpp_extension import load

    archs = os.environ.get("VLLM_R9700_MOD_ARCHS", "gfx1201;gfx1200")
    saved = os.environ.get("PYTORCH_ROCM_ARCH")
    os.environ["PYTORCH_ROCM_ARCH"] = archs
    try:
        return load(
            name=module_name,
            sources=[staged_source(source)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=bool(os.environ.get("VLLM_R9700_MOD_VERBOSE_BUILD")),
        )
    finally:
        if saved is None:
            os.environ.pop("PYTORCH_ROCM_ARCH", None)
        else:
            os.environ["PYTORCH_ROCM_ARCH"] = saved
