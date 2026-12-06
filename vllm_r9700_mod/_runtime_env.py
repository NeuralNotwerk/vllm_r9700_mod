# SPDX-License-Identifier: Apache-2.0
"""HIP/HSA runtime settings that RDNA4 serving needs, applied at plugin load.

vLLM loads general plugins while parsing arguments, before it spawns the engine
core and GPU workers, and spawned processes inherit this environment. So setting
the variables here reaches every process that runs kernels, whether one card or
several are in use: both settings are correct for either case.

Only the known-bad values the ROCm vLLM images ship with are replaced (or the
variable is filled in when unset); any other explicit value is left alone.
Set VLLM_R9700_MOD_RUNTIME_ENV=0 to leave the environment untouched.
"""

from __future__ import annotations

import os

# variable: (value to set, values replaced, reason)
SETTINGS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "DEBUG_CLR_DEVICE_ORDERING_EDGE": (
        "0",
        ("2",),
        "with 2, a HIP graph that forks to a side stream more than a few times "
        "(vLLM does so in every layer) runs each kernel at ~20-48 us instead of "
        "~2-3 us, capping decode near 15 tok/s per stream",
    ),
    "GPU_MAX_HW_QUEUES": (
        "1",
        ("2", "3", "4"),
        "with more than one HIP hardware queue, captured graphs on RDNA4 run every "
        "kernel at ~20 us (~14 tok/s per stream); which batch sizes are hit changes "
        "per launch, and rocprofiler queue interception (on whenever torch is "
        "imported) only partly hides it. One queue makes every graph fast on TP1 and "
        "TP2, at a 5-10% cost versus a lucky multi-queue launch",
    ),
    "HSA_ENABLE_IPC_MODE_LEGACY": (
        "0",
        ("1",),
        "with 1, RCCL's hipIpcGetMemHandle fails between RDNA4 cards and tensor "
        "parallelism cannot start",
    ),
}


def disabled() -> bool:
    return os.environ.get("VLLM_R9700_MOD_RUNTIME_ENV", "1").strip().lower() in (
        "0",
        "false",
        "off",
    )


def apply(environ: dict[str, str] | None = None) -> list[tuple[str, str | None, str, str]]:
    """Set the variables in SETTINGS; return (name, old, new, reason) per change."""
    env = os.environ if environ is None else environ
    if disabled() and environ is None:
        return []
    changed = []
    for name, (good, bad, reason) in SETTINGS.items():
        old = env.get(name)
        if old is None or old.strip() in bad:
            env[name] = good
            changed.append((name, old, good, reason))
    return changed
