# vllm_r9700_mod

A [vLLM](https://github.com/vllm-project/vllm) plugin that adds RDNA4 kernels
(AMD Radeon AI PRO R9700 / Radeon RX 9070 family, `gfx1200`/`gfx1201`) for
quantized formats that upstream vLLM currently only accelerates on CDNA
(MI300/MI350) hardware.

It installs on top of the **official** vLLM ROCm image or a plain
`pip install vllm` ROCm build. Upstream files are not modified: the package
registers itself through vLLM's `vllm.general_plugins` entry point and is
inactive on any other GPU.

> **Status: early (v0.1).** Dense W4A8 MXFP4 layers are covered and tested.
> MoE experts are not yet (see [Roadmap](#roadmap)). Numbers below are
> microbenchmarks, not end-to-end serving results.

## Why

vLLM can load MXFP4-weight / FP8-activation ("W4A8 MXFP4") checkpoints in both
the AMD Quark (`w_mxfp4_a_fp8`) and compressed-tensors formats. On RDNA4,
however:

| Path | Upstream behaviour on gfx1201 |
|---|---|
| Quark `QuarkW4A8_MXFP4_FP8` (dense) | AITER kernel requires `supports_mx()` (gfx95x/gfx1250 only) → **emulation** (dequantize to BF16 every call) |
| compressed-tensors W4A8 MXFP4 (dense) | No MXFP4 linear kernel accepts FP8 activations → **silently downgraded to W4A4 emulation** |
| MXFP4 MoE (`AITER_MXFP4_*`) | gfx950/gfx1250 only → **emulation** |

RDNA4 has FP8 WMMA but no FP4 matrix instructions. Every E2M1 (FP4) value is
exactly representable in E4M3 (FP8), so the kernels here widen weight nibbles to
FP8 in registers, run FP8 dot products per 32-element MX block, and apply the
E8M0 block scale to each block's partial sum in FP32.

## What it does today

* `R9700W4A8MxFp4LinearKernel`, inserted at the front of vLLM's ROCm MXFP4
  linear-kernel list. Handles MXFP4 weights with FP8 E4M3 activations, either
  **per-token dynamic** (compressed-tensors) or **per-tensor static** (Quark).
* A wrapper on `QuarkW4A8_MXFP4_FP8.apply_weights` so that Quark checkpoints
  take the same kernel instead of emulation (the AITER branch is left untouched).
* Weights are used in the checkpoint layout (`[N, K/2]` uint8 E2M1 pairs,
  `[N, K/32]` uint8 E8M0 scales); there is no repack and no extra memory.
* The kernel is written in Triton and JIT-compiled for the local GPU. No
  separate build step is needed.

Set `VLLM_R9700_MOD=0` to turn everything off without uninstalling.

## Install

### Docker (recommended)

```bash
docker build -t vllm-r9700-mod .
docker run --rm -it \
  --device /dev/kfd --device /dev/dri --group-add video \
  --security-opt seccomp=unconfined --ipc host \
  -v "$HF_HOME:/root/.cache/huggingface" -p 8000:8000 \
  vllm-r9700-mod <model> [vllm serve args...]
```

The `Dockerfile` pins the base image by digest because the plugin hooks vLLM
internals; override with `--build-arg BASE_IMAGE=...` at your own risk and run
the tests afterwards.

### pip (into an existing ROCm vLLM environment)

```bash
pip install --no-deps --no-build-isolation .
```

`--no-deps` keeps pip from touching your ROCm builds of torch/vllm/triton.

On startup with an RDNA4 GPU you should see:

```
vllm-r9700-mod 0.1.0 active: W4A8 MXFP4 linear (compressed-tensors, Quark)
```

## Tested with

* vLLM `0.35.0.dev0+g683f0b06219e` (`vllm/vllm-openai-rocm:qwen4`, digest in `Dockerfile`)
* torch 2.14 (ROCm), Triton 3.8, Python 3.14
* AMD Radeon AI PRO R9700 (gfx1201, 32 GB), power-capped at 210 W

## Tests

Run on an RDNA4 GPU (tests skip themselves elsewhere):

```bash
docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  --security-opt seccomp=unconfined --entrypoint bash vllm-r9700-mod \
  -c 'pip install -q pytest && cd /opt/vllm-r9700-mod && python3 -m pytest -q tests'
```

* `tests/test_ops.py`: the kernel against a plain-PyTorch OCP MX reference,
  itself cross-checked against vLLM's `dequant_mxfp4`. Includes a bit-exact
  check of all 16 E2M1 codes, ragged shapes, bias, static and dynamic scales,
  and empty batches.
* `tests/test_plugin.py`: the plugin is discovered through the entry point,
  vLLM's kernel selection picks it for the exact activation key
  compressed-tensors builds, and the patched Quark scheme agrees with vLLM's
  own emulation path.

## Performance (microbenchmark, v0.1)

`python tests/bench_linear.py` on one R9700 (210 W cap). Times are in µs.
"emul" is vLLM's fallback path (dequantize + BF16 GEMM); "bf16" is a dense BF16
GEMM on unquantized weights, shown for reference only.

| N × K | M | W4A8 (this) | emul | bf16 |
|---|---:|---:|---:|---:|
| 4096 × 2048 | 1 | 48 | 116 | 83 |
| 4096 × 2048 | 64 | 58 | 123 | 83 |
| 4096 × 2048 | 512 | 171 | 268 | 115 |
| 4096 × 2048 | 4096 | 1270 | 984 | 605 |
| 2048 × 4096 | 1 | 50 | 120 | 70 |
| 2048 × 4096 | 64 | 60 | 282 | 114 |
| 2048 × 4096 | 4096 | 1341 | 1679 | 629 |
| 1024 × 2048 | 8 | 31 | 69 | 27 |
| 2048 × 512 | 8 | 21 | 57 | 20 |

What this shows:

* **Decode / small batches (M ≤ 64):** 2–5× faster than emulation, and about
  as fast as or faster than BF16 while reading a quarter of the weight bytes.
* **Large prefill batches (M ≥ 512):** this v0.1 kernel reaches ~50 TFLOPS and
  is slower than a tuned BF16 GEMM. At M = 4096 it can be slower than emulation
  too. Prefill tiling is the next piece of work.

## Roadmap

1. Prefill: larger tiles, software pipelining, and an M-based dispatch so large
   batches never lose to the dequantize-then-BF16 path.
2. **MoE:** a grouped W4A8 MXFP4 expert kernel and a backend for vLLM's
   `Mxfp4MoeBackend` oracle. This needs dynamic FP8 activation scales, which
   upstream's Quark OCP-MX MoE path currently rejects.
3. Fused activation quantization (currently a separate Triton pass).
4. Upstream the kernels to vLLM so this plugin becomes unnecessary.

## Design notes

* **Why a plugin rather than a patched image?** It survives image upgrades
  (when an internal moves, the plugin fails loudly at startup instead of
  silently mis-patching). It also works with pip installs, and the kernel
  classes are already shaped for an upstream PR.
* **Selection order:** vLLM's public `register_linear_kernel()` appends, which
  would leave the kernel behind `EmulationMxfp4LinearKernel` (always usable),
  so the plugin inserts at the front of the ROCm list instead.
* **Independently written.** No code from other RDNA4 kernel projects is
  included. [libr4d](https://codeberg.org/StillDeadcode/libr4d) is notable
  prior work on hand-written gfx1201 kernels.

## License

Apache-2.0. See [LICENSE](LICENSE). Portions of the plugin follow interfaces
defined by vLLM, which is also Apache-2.0.
