# vllm_r9700_mod

A [vLLM](https://github.com/vllm-project/vllm) plugin that adds RDNA4 kernels
(AMD Radeon AI PRO R9700 / Radeon RX 9070 family, `gfx1200`/`gfx1201`) for
4-bit quantized formats that upstream vLLM currently only accelerates on CDNA
(MI300/MI350) or NVIDIA hardware.

It installs on top of the **official** vLLM ROCm image or a plain
`pip install vllm` ROCm build. Upstream files are not modified: the package
registers itself through vLLM's `vllm.general_plugins` entry point and is
inactive on any other GPU.

> **Status: v0.3.** Dense (linear) layers: MXFP4 W4A8, MXFP4 W4A4, INT4 W4A4.
> MoE experts: MXFP4 W4A16/W4A8/W4A4. End-to-end serving numbers for
> Qwen4-35B-A3B on two R9700s are [below](#serving-results-v03). The plugin
> also fixes two ROCm runtime defaults that otherwise cripple RDNA4 serving
> ([Runtime settings](#runtime-settings-read-this-first)).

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
| MXFP4 MoE (`AITER_MXFP4_*`) | gfx950/gfx1250 only → **emulation** (W4A8 checkpoints also lose their FP8 activations and run as W4A16) | grouped Triton kernel (prefill) + HIP GEMV (decode), keeps W4A8 |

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

* **MXFP4 MoE experts.** vLLM keeps its EMULATION backend selected (so the
  weights stay in the plain OCP MX layout) and the plugin swaps in an experts
  class that runs RDNA4 kernels, with the activation format taken from the
  method's activation key (FP8 per-token → W4A8, MXFP4 → W4A4, none → W4A16):
  * prefill / large batches: a grouped Triton GEMM over `moe_align_block_size`
    blocks, FP8 WMMA for W4A8/W4A4, exact products;
  * decode (few rows per expert): a HIP GEMV (`csrc/moe_gemv_mxfp4.hip`) that
    reads the expert straight from `topk_ids` (no sort/align pass), honours
    `expert_map` under expert parallelism, streams each 32-value MX block with
    one 16-byte load and reduces with wave shuffles. The same GEMV also serves
    dense MXFP4 layers at M ≤ 2.
  * LoRA, expert biases and other OCP MX schemes go back to upstream unchanged.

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

## Runtime settings (read this first)

Three HIP/HSA runtime defaults break RDNA4 serving. The
plugin replaces those exact values at load (before vLLM spawns the engine and
workers, which inherit them) and logs what it changed; any other explicit value
is left alone. `VLLM_R9700_MOD_RUNTIME_ENV=0` disables this.

| Variable | Image default | Effect on R9700 | Set to |
|---|---|---|---|
| `DEBUG_CLR_DEVICE_ORDERING_EDGE` | `2` | A HIP graph that forks to a side stream more than a few times (vLLM does in every layer) runs **every** kernel at ~20–48 µs instead of 2–3 µs. Decode is pinned near 15 tok/s per stream at any batch size. Repro: 20 forks × 25 tiny adds = 24 ms vs 1.5 ms. | `0` |
| `GPU_MAX_HW_QUEUES` | `4` (HIP default) | With more than one hardware queue, some captured decode graphs run **every** kernel at ~20 µs, so the batch sizes that use them decode at ~14 tok/s per stream. Which batch sizes are hit changes per launch. PyTorch turns on rocprofiler queue interception whenever it is imported, and that partly hides the problem; with interception off (`ROCPROFILER_REGISTER_ENABLED=0`) every graph is slow. One queue is the only setting that made every graph fast on both TP1 and TP2 (16 was clean on TP1 but not TP2). Costs ~5–10% against a lucky multi-queue launch. Values 2–4 are replaced. | `1` |
| `HSA_ENABLE_IPC_MODE_LEGACY` | `1` | RCCL's `hipIpcGetMemHandle` fails between R9700s, so tensor parallelism cannot start. With `0`, RCCL runs P2P card-to-card (tested through a PCIe switch). | `0` |

The Docker image also bakes these values in.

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

The image's entrypoint is `vllm serve`. When more than one GPU is visible to
the container and you pass no `-tp`/`-pp`/`-dp`, it appends
`--tensor-parallel-size N`; with one GPU the arguments are unchanged.
`VLLM_R9700_AUTO_TP=0` turns this off. Plain tensor parallelism is the
default because it beat TP + expert parallel at every concurrency measured on
two R9700s; add `--enable-expert-parallel` yourself to compare.

Mount a volume at `/root/.cache/vllm`: besides vLLM's compile cache it holds
Triton's cache (`TRITON_CACHE_DIR`), including the plugin's autotune results.
The plugin tunes its kernels during vLLM's startup warm-up (dummy forwards at
every token-count bucket up to the prefill chunk size) rather than on the
first live requests; with the volume, later starts reuse the results.
`VLLM_R9700_MOD_WARMUP=0` skips the warm-up.

The `Dockerfile` rebuilds mainline vLLM at a pinned commit for gfx1200/gfx1201
on top of a pinned vLLM ROCm nightly (the nightly's compiled ops only carry
CDNA code), then installs the plugin. The plugin hooks vLLM internals, so move
both pins together and rerun the tests.

### pip (into an existing ROCm vLLM environment)

```bash
pip install --no-deps --no-build-isolation .
```

`--no-deps` keeps pip from touching your ROCm builds of torch/vllm/triton. The
INT4 kernel needs `hipcc` and `ninja` at first use; without them the INT4 W4A4
path stays disabled and the rest still works.

On startup with an RDNA4 GPU you should see:

```
vllm-r9700-mod 0.3.0 active: MXFP4 W4A8/W4A4 linear (compressed-tensors, Quark), INT4 W4A4 linear (compressed-tensors), MXFP4 MoE experts (W4A16/W4A8/W4A4)
```

## Tested with

* mainline vLLM `d4d53138` rebuilt for gfx1200/gfx1201 on `vllm/vllm-openai-rocm:nightly-9bf39207` (pins in `Dockerfile`)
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

* `tests/test_moe.py`, `tests/test_moe_plugin.py`: grouped MoE kernel and
  decode GEMV against a per-token reference (W4A16/W4A8/W4A4, expert maps),
  and selection through vLLM's real `Mxfp4MoEMethod`.
* `tests/test_quantize_tool.py`: the checkpoint converter's MXFP4 encoding.
* `tests/test_runtime_env.py`: the runtime-settings logic (runs without a GPU).

## Making a checkpoint

`tools/quantize_mxfp4.py` converts a BF16 Hugging Face checkpoint to
compressed-tensors MXFP4 (`mxfp4-pack-quantized`) with dynamic per-token FP8
activations (W4A8), or weight-only with `--weight-only`. No calibration data:
round-to-nearest E2M1, and per 32-block the E8M0 exponent is the OCP rule or
one step above it, whichever has lower squared error. Fused Qwen3.5/Qwen4
expert tensors are split per expert. Defaults target Qwen4-35B-A3B; the
patterns are command-line options.

```bash
python tools/quantize_mxfp4.py SRC_DIR DST_DIR [--device cuda] [--weight-only] [--fp8-dense]
```

`--fp8-dense` (recommended) keeps the routed experts MXFP4 but stores the dense
linears (attention `q/k/v/o_proj`, Gated DeltaNet `in_proj_qkv/z` and `out_proj`,
shared expert) as FP8 E4M3 with per-output-channel scales and dynamic per-token
FP8 activations, as a second compressed-tensors config group. vLLM serves those
with its own FP8 kernel. On Qwen4-35B-A3B-Uncensored-Heretic-v2 it costs 0.6 GiB
and scored 76.0% vs 74.1% on MMLU (all 14,042 questions, paired z = 6.1);
HumanEval and refusals were unchanged within noise. It did not fit a KV cache on
one 32 GB R9700 at `--gpu-memory-utilization 0.92`; use two cards.

Example outputs:
[NeuralNotwerk/Qwen4-35B-A3B-Uncensored-Heretic-v2-MXFP4-W4A8-FP8dense-R9700](https://huggingface.co/NeuralNotwerk/Qwen4-35B-A3B-Uncensored-Heretic-v2-MXFP4-W4A8-FP8dense-R9700)
(`--fp8-dense`),
[NeuralNotwerk/Qwen4-35B-A3B-Uncensored-Heretic-v2-MXFP4-W4A8-R9700](https://huggingface.co/NeuralNotwerk/Qwen4-35B-A3B-Uncensored-Heretic-v2-MXFP4-W4A8-R9700)
and [NeuralNotwerk/Qwen4-35B-A3B-Uncensored-MXFP4-W4A8](https://huggingface.co/NeuralNotwerk/Qwen4-35B-A3B-Uncensored-MXFP4-W4A8).

## Serving results (v0.3)

Qwen4-35B-A3B (uncensored variant) converted with the tool above: MXFP4
weights, dynamic FP8 activations. R9700s power-capped at 210 W. vLLM default
CUDA/HIP graph capture sizes, `--max-num-seqs 16`, no speculative decoding.
"Requests" are real concurrent client requests of 200 output tokens each;
values are aggregate output tok/s.

Decode, aggregate output tok/s by concurrent requests:

| Setup | Context | 1 | 2 | 4 | 8 | 9 | 12 | 16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **2× R9700, TP2, `GPU_MAX_HW_QUEUES=1` (default)** | 1M | 86 | 169 | 268 | 446 | 444 | 547 | **684** |
| **1× R9700, `GPU_MAX_HW_QUEUES=1` (default)** | 64k | 82 | 151 | 227 | 372 | 343 | 420 | 504 |
| 2× R9700, TP2, 4 queues, best launch | 1M (1.36M-token KV pool) | 94 | 163 | 294 | 496 | 490 | 599 | **762** |
| 2× R9700, TP2 + expert parallel, 4 queues | 1M | 89 | 165 | 283 | 113 | 454 | 576 | 688 |
| 1× R9700, 4 queues | 64k | 82 | 146 | 243 | 114 | 352 | 425 | 500 |
| 2× R9700, TP2 + EP, image env defaults (`ORDERING_EDGE=2`) | 64k | 15 | – | 55–62 | 107–126 | – | – | 179–246 |

Prefill, single request, tok/s (prompt of random text, so no prefix-cache hits):

| Setup | 1k | 10k | 30k | 100k | 250k |
|---|---:|---:|---:|---:|---:|
| 2× R9700, TP2, 1M context | 5.1–5.3k | 5.2–5.4k | 5.2k | 5.0k | 4.7–4.9k |
| 1× R9700, 64k context | – | 3.4k | 3.2–3.4k | – | – |

The 1k figure is the first request after startup: the plugin tunes its Triton
kernels during vLLM's warm-up (see Install). Before that change, the first
request at each new size paid the tuning inline (a 1k prompt took 10.8 s).

The 4-queue rows show the multi-queue problem (see Runtime settings): the 113
and 114 at 8 requests are slow graphs, and the TP2 row is the one launch where
batch 8 happened to be fast. One queue gives up that lucky headroom for every
level being fast on every launch. Multi-token prediction (MTP, 1 draft token) was slower end to
end here (single stream 92 → 27 tok/s), so it is off.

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
2. Find and fix the batch-8 decode-graph slowdown (see Serving results).
3. INT4 W4A4 MoE experts.
4. Fuse activation quantization into the GEMM prologue.
5. Upstream the kernels to vLLM so this plugin becomes unnecessary.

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
