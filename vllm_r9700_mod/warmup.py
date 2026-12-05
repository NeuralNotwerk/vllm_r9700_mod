# SPDX-License-Identifier: Apache-2.0
"""Tune the plugin's Triton kernels before serving instead of on live requests.

The dense W4A8/W4A4 GEMM autotunes per power-of-two M bucket and the grouped
MoE GEMM per (padded-rows bucket, rows-per-expert block). Untuned, the first
request that brings a new bucket pays the tuning inline: ~0.7 s per dense
shape and ~3 s per MoE shape, which made a 1k-token prompt take 3-10 s.

vLLM's worker calls `kernel_warmup()` after the profile run and before graph
capture. The wrapper below adds dummy forwards at every token count that can
reach a new bucket (powers of two and 1.5x each, up to the prefill chunk size),
so all tuning happens there. With `cache_results` on the autotuners, Triton
also stores the results in its cache directory, so later starts only re-read
them. Set VLLM_R9700_MOD_WARMUP=0 to skip.
"""

from __future__ import annotations

import os
import time

from vllm.logger import init_logger

logger = init_logger("vllm.plugins.r9700_mod")

_patched = False


def enabled() -> bool:
    return os.environ.get("VLLM_R9700_MOD_WARMUP", "1").strip().lower() not in ("0", "false", "off")


def token_counts(max_tokens: int) -> list[int]:
    """1, 2, 3, 4, 6, 8, 12, ... up to and including max_tokens, plus n - 1 for
    each n > 16: Triton compiles separate variants for integer arguments that
    are and are not divisible by 16, and real prompt lengths hit both."""
    sizes = {max_tokens}
    p = 1
    while p <= max_tokens:
        sizes.add(p)
        if p * 3 // 2 <= max_tokens:
            sizes.add(p * 3 // 2)
        p *= 2
    sizes |= {n - 1 for n in sizes if n > 16}
    return sorted(s for s in sizes if s > 0)


def warm_up(worker) -> None:
    max_tokens = int(worker.scheduler_config.max_num_batched_tokens)
    sizes = token_counts(max_tokens)
    start = time.perf_counter()
    for n in reversed(sizes):
        worker.model_runner._dummy_run(n, skip_eplb=True)
    logger.info(
        "vllm-r9700-mod: tuned kernels at %d token counts (1..%d) in %.1fs",
        len(sizes), max_tokens, time.perf_counter() - start,
    )


def install() -> None:
    """Wrap the worker's kernel_warmup (imported by name into gpu_worker)."""
    global _patched
    if _patched or not enabled():
        return
    try:
        from vllm.v1.worker import gpu_worker
    except Exception as e:  # pragma: no cover - layout changed
        logger.warning("vllm-r9700-mod: kernel warmup not installed (%s)", e)
        return
    original = getattr(gpu_worker, "kernel_warmup", None)
    if original is None:
        logger.warning("vllm-r9700-mod: gpu_worker.kernel_warmup not found; kernels tune on first use")
        return

    def kernel_warmup(worker, *args, **kwargs):
        warm_up(worker)
        return original(worker, *args, **kwargs)

    gpu_worker.kernel_warmup = kernel_warmup
    _patched = True
