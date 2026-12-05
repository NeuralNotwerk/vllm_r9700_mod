# vllm_r9700_mod

A [vLLM](https://github.com/vllm-project/vllm) plugin that adds RDNA4 kernels
(AMD Radeon AI PRO R9700 / Radeon RX 9070 family, `gfx1200`/`gfx1201`) for
4-bit quantized formats that upstream vLLM currently only accelerates on CDNA
(MI300/MI350) or NVIDIA hardware.

It installs on top of the **official** vLLM ROCm image or a plain
`pip install vllm` ROCm build. Upstream files are not modified: the package
registers itself through vLLM's `vllm.general_plugins` entry point and is
inactive on any other GPU.

> **Status: early (v0.2).** Dense (linear) layers are covered and tested for
> MXFP4 W4A8, MXFP4 W4A4 and INT4 W4A4. MoE experts are not yet (see
> [Roadmap](#roadmap)). Numbers below are microbenchmarks, not end-to-end
> serving results.

## Why

What RDNA4's matrix units can do (each instruction was compiled for gfx1201 to
check):

| WMMA instruction | gfx1201 (RDNA4) | gfx950 (MI350) | gfx1250 |
|---|---|---|---|
| FP8 × FP8 | ✅ | ✅ | ✅ |
| INT8 × INT8 | ✅ | ✅ | ✅ |
| **INT4 × INT4** (`16x16x16`, `16x16x32`) | ✅ | — | — |
| FP4/FP6/FP8 mixed (`wmma_*_f8f6f4`) | ❌ | ❌ | ✅ |
| MX-scaled FP4 (`mfma_scale_*_f8f6f4`) | ❌ | ✅ | ❌ |

What upstream vLLM does with 4-bit checkpoints on RDNA4 today:

| Checkpoint | Upstream on gfx1201 | With this plugin |
|---|---|---|
| Quark `w_mxfp4_a_fp8` (MXFP4 W4A8) | AITER needs `supports_mx()` → **emulation** | FP8 WMMA kernel |
| compressed-tensors MXFP4 W4A8 | no kernel takes FP8 activations → **silently downgraded to W4A4 emulation** | FP8 WMMA kernel, stays W4A8 |
| Quark `w_mxfp4_a_mxfp4` / compressed-tensors MXFP4 W4A4 | **emulation** | FP8 WMMA kernel, exact W4A4 numerics |
| compressed-tensors INT4 weights + dynamic INT4 activations (`WNA4Int`) | activation config only read by CUDA's Humming → **silently runs as W4A16** | **native INT4 WMMA** kernel |
| MXFP4 MoE (`AITER_MXFP4_*`) | gfx950/gfx1250 only → **emulation** | not yet |

## How it works

* **MXFP4 (W4A8 and W4A4).** Every E2M1 (FP4) value is exactly representable
  in E4M3 (FP8), so weight nibbles (and, for W4A4, activation values) are widened
  to FP8 in registers, each 32-element MX block is reduced with an FP8 dot, and
  the E8M0 block scales are applied to that block's partial sum in FP32.
  Products are exact; only accumulation order differs from the reference.
  * W4A8 activations: FP8 E4M3, per-token dynamic (compressed-tensors) or
    per-tensor static (Quark).
  * W4A4 activations: dynamic MXFP4, quantized **bit-exactly** like AMD Quark's
    `qdq_mxfp4(..., "even")`, which is what vLLM's emulation uses (tested on
    tie points and block-max rounding edges, bf16 and fp16).
  * Written in Triton, JIT-compiled for the local GPU.
* **INT4 W4A4.** A HIP kernel on `V_WMMA_I32_16X16X32_IU4`: int32 accumulation
  within each scale group, then FP32 with per-row activation and per-column
  weight scales. Weights are used in the compressed-tensors pack-quantized
  layout; the `+8` storage offset is removed once at load with a nibble XOR.
  Activations are quantized per token or per group with compressed-tensors'
  symmetric convention (`scale = amax / 7.5`, round-half-even, clamp to
  [-8, 7]).
  * gfx12 WMMA register layout (measured on hardware): lane `l` holds A row
    (B column) `l % 16`. The int32 accumulator lane `l` holds column `l % 16`,
    rows `(l / 16) * 8 + i`. The K order inside a fragment only has to agree
    between A and B, so each lane loads 8 contiguous bytes straight from the
    packed rows.
  * Built with `torch.utils.cpp_extension` for gfx1200/gfx1201 only. The Docker
    image builds it at image build time; elsewhere it is built on first use and
    cached (set `VLLM_R9700_MOD_ARCHS` to change targets).

Selection hooks:

* `R9700MxFp4LinearKernel` is inserted at the front of vLLM's ROCm MXFP4
  linear-kernel list. vLLM's `register_linear_kernel()` appends, which would
  leave it behind the always-usable emulation kernel.
* `QuarkW4A8_MXFP4_FP8` hard-codes "AITER, else emulation", so its emulation
  branch is redirected to the same kernel.
* `CompressedTensorsWNA4Int.create_weights` is wrapped to pick
  `R9700W4A4IntLinearKernel` when weights are symmetric INT4 and activations
  are symmetric dynamic INT4. INT4 weight-only layers keep upstream's choice.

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

`--no-deps` keeps pip from touching your ROCm builds of torch/vllm/triton. The
INT4 kernel needs `hipcc` and `ninja` at first use; without them the INT4 W4A4
path stays disabled and the rest still works.

On startup with an RDNA4 GPU you should see:

```
vllm-r9700-mod 0.2.0 active: MXFP4 W4A8/W4A4 linear (compressed-tensors, Quark), INT4 W4A4 linear (compressed-tensors)
```

## Tested with

* vLLM `0.35.0.dev0+g683f0b06219e` (`vllm/vllm-openai-rocm:qwen4`, digest in `Dockerfile`)
* torch 2.14 (ROCm 7.x), Triton 3.8, Python 3.14
* AMD Radeon AI PRO R9700 (gfx1201, 32 GB), power-capped at 210 W

## Tests

Run on an RDNA4 GPU (tests skip themselves elsewhere):

```bash
docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  --security-opt seccomp=unconfined --entrypoint bash vllm-r9700-mod \
  -c 'pip install -q pytest && cd /opt/vllm-r9700-mod && python3 -m pytest -q tests'
```

* `tests/test_ops.py`: MXFP4 kernels against a plain-PyTorch OCP MX reference
  (cross-checked against vLLM's `dequant_mxfp4`). Includes a bit-exact check of
  all 16 E2M1 codes and the bit-exact MXFP4 activation quantizer against Quark.
* `tests/test_int4.py`: the INT4 kernel against exact integer references, with
  weights packed by compressed-tensors' own `pack_to_int32`. Covers per-token
  and per-group activations, per-group and per-channel weights, ragged shapes,
  bias, fp16 and empty batches.
* `tests/test_plugin.py`: entry-point discovery and kernel selection through
  vLLM's real schemes. Checks that compressed-tensors W4A8 is no longer
  downgraded, W4A4 MXFP4 agrees with upstream emulation, and an INT4 W4A4 layer
  built through `CompressedTensorsWNA4Int` uses the native kernel.

## Performance (microbenchmark, v0.2)

`python tests/bench_linear.py` on one R9700 (210 W cap). Times are in µs.
"emul" is vLLM's MXFP4 fallback (dequantize + BF16 GEMM); "bf16" is a dense
BF16 GEMM on unquantized weights, shown for reference only.

| N × K | M | MXFP4 W4A8 | MXFP4 W4A4 | INT4 W4A4 | emul | bf16 |
|---|---:|---:|---:|---:|---:|---:|
| 4096 × 2048 | 1 | 48 | 48 | 60 | 112 | 89 |
| 4096 × 2048 | 64 | 58 | 69 | 65 | 123 | 88 |
| 4096 × 2048 | 512 | 179 | 243 | 209 | 267 | 115 |
| 4096 × 2048 | 4096 | 1351 | 2222 | 1781 | 1009 | 605 |
| 2048 × 4096 | 1 | 50 | 49 | 76 | 118 | 70 |
| 2048 × 4096 | 64 | 60 | 103 | 89 | 283 | 121 |
| 2048 × 4096 | 512 | 184 | 251 | 144 | 302 | 151 |
| 1024 × 2048 | 512 | 92 | 107 | 78 | 172 | 39 |
| 2048 × 512 | 512 | 74 | 84 | 57 | 166 | 32 |

What this shows:

* **Decode / small batches (M ≤ 64):** all three paths are 1.5–4.7× faster
  than emulation and match or beat BF16 while reading a quarter of the weight
  bytes. MXFP4 W4A8 is the fastest here.
* **Mid batches (M = 512):** the INT4 kernel is the fastest of the three on
  most shapes.
* **Large prefill batches (M ≥ 4096):** these first versions are slower than a
  tuned BF16 GEMM and can lose to emulation. Prefill tiling (LDS staging,
  larger tiles, pipelining) is the next piece of work.
* W4A4 adds an activation-quantization pass, so for these sizes it is not
  faster than W4A8 yet. W4A4's advantage (the 2× INT4 rate, half the
  activation bytes) shows up once the GEMM itself is compute-bound and well
  tiled.

## Roadmap

1. Prefill: LDS-staged larger tiles and pipelining for all three kernels, plus
   an M-based dispatch so large batches never lose to dequantize-then-BF16.
2. **MoE:** grouped expert kernels (MXFP4 W4A8/W4A4, INT4 W4A4) and a backend
   for vLLM's MoE oracle. MXFP4 W4A8 MoE needs dynamic FP8 activation scales,
   which upstream's Quark OCP-MX MoE path currently rejects.
3. Fuse activation quantization into the GEMM prologue.
4. Upstream the kernels to vLLM so this plugin becomes unnecessary.

## Design notes

* **Why a plugin rather than a patched image?** It survives image upgrades
  (when an internal moves, the plugin fails loudly at startup instead of
  silently mis-patching). It also works with pip installs, and the kernel
  classes are already shaped for an upstream PR.
* **Independently written.** No code from other RDNA4 kernel projects is
  included. [libr4d](https://codeberg.org/StillDeadcode/libr4d) is notable
  prior work on hand-written gfx1201 kernels.

## License

Apache-2.0. See [LICENSE](LICENSE). Portions of the plugin follow interfaces
defined by vLLM, which is also Apache-2.0.
