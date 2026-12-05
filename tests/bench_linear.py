# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark of the RDNA4 linear kernels against vLLM's MXFP4 emulation
fallback and a plain BF16 GEMM, on Qwen4-35B-A3B-sized dense projections.

    python tests/bench_linear.py
"""

import torch
import torch.nn.functional as F
import triton.testing

from vllm_r9700_mod.ops.int4_w4a4 import int4_w4a4_linear
from vllm_r9700_mod.ops.mxfp4_w4a8 import mxfp4_w4a4_linear, mxfp4_w4a8_linear

DEV = "cuda"
SHAPES = [(4096, 2048), (2048, 4096), (1024, 2048), (2048, 512)]  # (N, K)
MS = [1, 8, 64, 512, 4096]


def emulation(x, w, ws, scale):
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4

    wd = dequant_mxfp4(w, ws, x.dtype)
    xq = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return F.linear((xq.to(x.dtype) * scale).to(x.dtype), wd)


def main():
    torch.manual_seed(0)
    print(torch.cuda.get_device_name(0))
    print("times in microseconds; speedups vs the MXFP4 emulation fallback\n")
    hdr = (f"{'N':>5} {'K':>5} {'M':>5} | {'mx w4a8':>8} {'mx w4a4':>8} {'int w4a4':>8} "
           f"{'emul':>8} {'bf16':>8} | {'w4a8':>5} {'mxa4':>5} {'inta4':>5}")
    print(hdr)
    for N, K in SHAPES:
        w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=DEV)
        ws = torch.randint(119, 126, (N, K // 32), dtype=torch.uint8, device=DEV)
        wi = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=DEV)
        wis = torch.rand(N, K // 128, device=DEV) * 0.01
        wbf = torch.randn(N, K, device=DEV, dtype=torch.bfloat16)
        for M in MS:
            x = torch.randn(M, K, device=DEV, dtype=torch.bfloat16)
            s = (x.abs().max().float() / 448).reshape(1)
            t = {
                "w4a8": triton.testing.do_bench(lambda: mxfp4_w4a8_linear(x, w, ws, None, None)),
                "mxa4": triton.testing.do_bench(lambda: mxfp4_w4a4_linear(x, w, ws, None)),
                "inta4": triton.testing.do_bench(lambda: int4_w4a4_linear(x, wi, wis, 128, 0, None)),
                "emul": triton.testing.do_bench(lambda: emulation(x, w, ws, s)),
                "bf16": triton.testing.do_bench(lambda: F.linear(x, wbf)),
            }
            us = {k: v * 1e3 for k, v in t.items()}
            print(f"{N:>5} {K:>5} {M:>5} | {us['w4a8']:>8.1f} {us['mxa4']:>8.1f} "
                  f"{us['inta4']:>8.1f} {us['emul']:>8.1f} {us['bf16']:>8.1f} | "
                  f"{t['emul']/t['w4a8']:>4.1f}x {t['emul']/t['mxa4']:>4.1f}x "
                  f"{t['emul']/t['inta4']:>4.1f}x")


if __name__ == "__main__":
    main()
