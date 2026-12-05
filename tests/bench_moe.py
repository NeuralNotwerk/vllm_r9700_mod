# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark of one MoE layer with Qwen4-35B-A3B's routed-expert shapes
(256 experts, top-8, hidden 2048, expert intermediate 512): the RDNA4 grouped
kernel in its three activation modes against vLLM's MXFP4 emulation experts.

    python tests/bench_moe.py
"""

import torch
import triton.testing

from test_moe_plugin import _moe_config, _run  # noqa: E402

DEV = "cuda"
E, TOP_K, H, I = 256, 8, 2048, 512
TOKENS = [1, 8, 32, 128, 512, 2048, 8192]


def _graph_us(fn, iters=50):
    """GPU time per call with the call captured in a HIP graph, as vLLM
    serves decode (no per-kernel launch overhead from Python)."""
    fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters * 1e3


def main():
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from vllm.model_executor.layers.fused_moe.config import mxfp4_w4a16_moe_quant_config
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
        OCP_MXQuantizationEmulationTritonExperts as Emulation,
    )
    from vllm_r9700_mod.moe import _experts_cls

    torch.manual_seed(0)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=DEV)
    s13 = torch.randint(118, 122, (E, 2 * I, H // 32), dtype=torch.uint8, device=DEV)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=DEV)
    s2 = torch.randint(118, 122, (E, H, I // 32), dtype=torch.uint8, device=DEV)
    cfg = _moe_config(E, TOP_K, H, I)

    def make(cls):
        return cls(cfg, mxfp4_w4a16_moe_quant_config(w1_scale=s13, w2_scale=s2))

    impls = {
        "w4a16": make(_experts_cls("bf16")),
        "w4a8": make(_experts_cls("fp8")),
        "w4a4": make(_experts_cls("mxfp4")),
        "emul": make(Emulation),
    }
    print(torch.cuda.get_device_name(0))
    print(f"MoE layer E={E} top_k={TOP_K} H={H} I={I}; HIP-graph replay, microseconds\n")
    print(f"{'tokens':>6} | " + " ".join(f"{k:>8}" for k in impls) + " | w4a8 speedup")
    for T in TOKENS:
        x = torch.randn(T, H, device=DEV).bfloat16()
        tw, ti = torch.topk(torch.softmax(torch.randn(T, E, device=DEV), -1), TOP_K, -1)
        ti = ti.to(torch.int32)
        t = {k: _graph_us(lambda e=e: _run(e, x, w13, w2, tw, ti, E)) for k, e in impls.items()}
        print(f"{T:>6} | " + " ".join(f"{t[k]:>8.1f}" for k in impls)
              + f" | {t['emul'] / t['w4a8']:>5.1f}x")


if __name__ == "__main__":
    main()
