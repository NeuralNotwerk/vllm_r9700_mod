# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark: RDNA4 W4A8 MXFP4 kernel vs vLLM's emulation fallback and a
plain BF16 GEMM, on Qwen4-35B-A3B-sized dense projections (hidden 2048).

    python tests/bench_linear.py
"""

import torch
import torch.nn.functional as F
import triton.testing

from vllm_r9700_mod.ops.mxfp4_w4a8 import mxfp4_w4a8_linear

DEV = "cuda"
SHAPES = [  # (N, K)
    (4096, 2048),
    (2048, 4096),
    (1024, 2048),
    (2048, 512),
]
MS = [1, 8, 64, 512, 4096]


def emulation(x, w, ws, scale):
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4

    wd = dequant_mxfp4(w, ws, x.dtype)
    xq = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return F.linear((xq.to(x.dtype) * scale).to(x.dtype), wd)


def main():
    torch.manual_seed(0)
    print(f"{torch.cuda.get_device_name(0)}")
    print(f"{'N':>5} {'K':>5} {'M':>5} | {'w4a8 us':>9} {'emul us':>9} {'bf16 us':>9} | "
          f"{'vs emul':>7} {'vs bf16':>7} | {'w4a8 TFLOPS':>11}")
    for N, K in SHAPES:
        w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=DEV)
        ws = torch.randint(119, 126, (N, K // 32), dtype=torch.uint8, device=DEV)
        wbf = torch.randn(N, K, device=DEV, dtype=torch.bfloat16)
        for M in MS:
            x = torch.randn(M, K, device=DEV, dtype=torch.bfloat16)
            s = (x.abs().max().float() / 448).reshape(1)
            t_ours = triton.testing.do_bench(lambda: mxfp4_w4a8_linear(x, w, ws, None, None))
            t_emu = triton.testing.do_bench(lambda: emulation(x, w, ws, s))
            t_bf = triton.testing.do_bench(lambda: F.linear(x, wbf))
            tflops = 2 * M * N * K / (t_ours * 1e-3) / 1e12
            print(f"{N:>5} {K:>5} {M:>5} | {t_ours*1e3:>9.1f} {t_emu*1e3:>9.1f} {t_bf*1e3:>9.1f} | "
                  f"{t_emu/t_ours:>6.1f}x {t_bf/t_ours:>6.2f}x | {tflops:>11.1f}")


if __name__ == "__main__":
    main()
