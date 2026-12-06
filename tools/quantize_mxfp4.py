# SPDX-License-Identifier: Apache-2.0
"""Convert a BF16 Hugging Face checkpoint to compressed-tensors MXFP4
(`mxfp4-pack-quantized`) with dynamic per-token FP8 activations (W4A8), or
weight-only (W4A16) with --weight-only. No calibration data is needed: weights
are rounded to nearest (OCP MX E2M1, round-half-even, saturating at 6), and
activation scales are computed at run time.

Per 32-element block the shared E8M0 exponent is chosen between the OCP rule,
floor(log2(amax)) - 2, and one step above it, whichever gives the lower squared
error. Both are valid MXFP4 encodings; the second avoids clipping blocks whose
largest values would otherwise saturate.

Linear weights are matched by regex (--quantize). Fused 3D expert tensors
`<prefix>.experts.gate_up_proj` [E, 2I, H] and `<prefix>.experts.down_proj`
[E, H, I] (Qwen3.5/Qwen4 layout, [out, in] per expert) are split into
per-expert `experts.{e}.{gate,up,down}_proj` tensors. Everything else is copied
unchanged.

With --fp8-dense, the dense --quantize linears (attention, Gated DeltaNet
projections, shared expert) are stored as FP8 E4M3 with one scale per output
channel instead (compressed-tensors "float-quantized", W8A8 with dynamic
per-token FP8 activations) and only the routed experts are MXFP4. This mirrors
where unsloth's UD GGUFs keep 8 bits; on Qwen4-35B-A3B it added 0.6 GiB and
1.9 MMLU points.

    python tools/quantize_mxfp4.py SRC_DIR DST_DIR [--device cuda] [--weight-only] [--fp8-dense]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Defaults for Qwen4-35B-A3B (qwen4_moe). Only names matching QUANTIZE are
# converted; IGNORE must list every vLLM Linear module that stays 16-bit,
# because the config targets "Linear" (vLLM matches it to every Linear class).
QUANTIZE = [
    r"\.self_attn\.(q|k|v|o)_proj\.weight$",
    r"\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$",
    r"\.mlp\.shared_expert\.(gate|up|down)_proj\.weight$",
]
SKIP_PREFIXES = ("mtp.", "model.visual.")
IGNORE = [
    "lm_head",
    "re:.*visual.*",
    "re:.*mtp.*",
    "re:.*embed_tokens$",
    r"re:.*mlp\.gate$",
    r"re:.*shared_expert_gate$",
    r"re:.*linear_attn\.(in_proj_a|in_proj_b|in_proj_ba|conv1d)$",
    r"re:.*\.indexer\..*",
    r"re:.*hyper_connection.*",
    r"re:.*\.ple\..*",
]
FUSED_EXPERTS = re.compile(r"^(?P<p>.*\.mlp\.experts)\.(?P<w>gate_up_proj|down_proj)$")

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _encode_e2m1(v: torch.Tensor) -> torch.Tensor:
    """float32 values already divided by the block scale -> 4-bit codes
    (round to nearest, ties to even code, saturate at 6)."""
    grid = _E2M1.to(v.device)
    a = v.abs().clamp(max=6.0)
    # Midpoints between neighbours; ties go to the even code (lower index for
    # odd->even pairs is handled by comparing with <= / <).
    mids = (grid[1:] + grid[:-1]) / 2
    idx = torch.bucketize(a, mids, right=False)  # a <= mid -> lower code
    # bucketize(right=False) puts exact midpoints on the lower code; move them
    # up when the upper code is even.
    at_mid = (idx < 7) & (a == mids[idx.clamp(max=6)])
    up_even = at_mid & ((idx + 1) % 2 == 0)
    idx = idx + up_even.to(idx.dtype)
    sign = (v < 0) & (idx > 0)
    return (idx | (sign.to(idx.dtype) << 3)).to(torch.uint8)


def quantize_mxfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[..., K] -> (packed uint8 [..., K/2], E8M0 uint8 [..., K/32])."""
    assert w.shape[-1] % 32 == 0, w.shape
    x = w.float().reshape(*w.shape[:-1], -1, 32)
    amax = x.abs().amax(-1, keepdim=True)
    e0 = torch.floor(torch.log2(amax.clamp(min=2.0**-127))) - 2
    best_err = None
    best = None
    for e in (e0, e0 + 1):
        e = e.clamp(-127, 127)
        codes = _encode_e2m1(x / torch.exp2(e))
        deq = _E2M1.to(x.device)[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0)
        err = ((deq * torch.exp2(e) - x) ** 2).sum(-1, keepdim=True)
        if best is None:
            best_err, best = err, (codes, e)
        else:
            take = err < best_err
            best = (torch.where(take, codes, best[0]), torch.where(take, e, best[1]))
            best_err = torch.minimum(err, best_err)
    codes, e = best
    codes = codes.reshape(*w.shape[:-1], -1)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    scale = (e.squeeze(-1) + 127).to(torch.uint8).contiguous()
    return packed, scale


def quantize_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] -> (float8_e4m3fn [N, K], float32 per-output-channel scale [N, 1])."""
    x = w.float()
    scale = (x.abs().amax(-1, keepdim=True) / 448.0).clamp(min=1e-12)
    q = (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def _fp8_group(targets: list[str], weight_only: bool) -> dict:
    return {
        "targets": targets,
        "weights": {
            "num_bits": 8, "type": "float", "symmetric": True, "strategy": "channel",
            "group_size": None, "dynamic": False, "actorder": None, "block_structure": None,
            "observer": None, "observer_kwargs": {}, "scale_dtype": None, "zp_dtype": None,
        },
        "input_activations": None if weight_only else {
            "num_bits": 8, "type": "float", "symmetric": True, "strategy": "token",
            "dynamic": True, "group_size": None, "actorder": None, "block_structure": None,
            "observer": None, "observer_kwargs": {}, "scale_dtype": None, "zp_dtype": None,
        },
        "output_activations": None,
        "format": "float-quantized",
    }


def build_config(src_cfg: dict, weight_only: bool, fp8_targets: list[str] | None = None) -> dict:
    weights = {
        "num_bits": 4, "type": "float", "symmetric": True, "strategy": "group",
        "group_size": 32, "dynamic": False, "scale_dtype": "torch.uint8",
        "actorder": None, "block_structure": None, "observer": None,
        "observer_kwargs": {}, "zp_dtype": None,
    }
    acts = None if weight_only else {
        "num_bits": 8, "type": "float", "symmetric": True, "strategy": "token",
        "dynamic": True, "group_size": None, "actorder": None,
        "block_structure": None, "observer": None, "observer_kwargs": {},
        "scale_dtype": None, "zp_dtype": None,
    }
    cfg = dict(src_cfg)
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "mxfp4-pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": weights,
                "input_activations": acts,
                "output_activations": None,
                "format": "mxfp4-pack-quantized",
            }
        },
        "ignore": IGNORE,
        "kv_cache_scheme": None,
    }
    if fp8_targets:
        # Regex targets on the unfused checkpoint names; vLLM matches names (and fused
        # layers through their components) before the "Linear" class target of group_0.
        cfg["quantization_config"]["config_groups"]["group_1"] = _fp8_group(fp8_targets, weight_only)
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--weight-only", action="store_true")
    ap.add_argument("--shard-bytes", type=int, default=4 << 30)
    ap.add_argument("--fp8-dense", action="store_true",
                    help="store the dense --quantize linears (attention, DeltaNet, shared expert) as "
                         "FP8 E4M3 per-channel instead of MXFP4; routed experts stay MXFP4")
    args = ap.parse_args()
    quant_re = [re.compile(p) for p in QUANTIZE]

    os.makedirs(args.dst, exist_ok=True)
    index = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))
    files = sorted(set(index["weight_map"].values()))
    out_map: dict[str, str] = {}
    buf: dict[str, torch.Tensor] = {}
    buf_bytes = 0
    n_out = 0
    stats = {"quantized": 0, "experts": 0, "copied": 0}

    def flush():
        nonlocal buf, buf_bytes, n_out
        if not buf:
            return
        n_out += 1
        name = f"model-{n_out:05d}.safetensors"
        save_file(buf, os.path.join(args.dst, name), metadata={"format": "pt"})
        for k in buf:
            out_map[k] = name
        print(f"wrote {name}: {len(buf)} tensors, {buf_bytes / 2**30:.2f} GiB", flush=True)
        buf, buf_bytes = {}, 0

    def put(k, t):
        nonlocal buf_bytes
        buf[k] = t.contiguous().cpu()
        buf_bytes += t.numel() * t.element_size()
        if buf_bytes >= args.shard_bytes:
            flush()

    for f in files:
        with safe_open(os.path.join(args.src, f), "pt", device="cpu") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                m = FUSED_EXPERTS.match(k)
                if m and not k.startswith(SKIP_PREFIXES):
                    p, which = m["p"], m["w"]
                    tq = t.to(args.device)
                    for e in range(tq.shape[0]):
                        if which == "gate_up_proj":
                            g, u = tq[e].chunk(2, dim=0)
                            parts = (("gate_proj", g), ("up_proj", u))
                        else:
                            parts = (("down_proj", tq[e]),)
                        for nm, w in parts:
                            q, s = quantize_mxfp4(w)
                            put(f"{p}.{e}.{nm}.weight_packed", q)
                            put(f"{p}.{e}.{nm}.weight_scale", s)
                    stats["experts"] += 1
                elif not k.startswith(SKIP_PREFIXES) and any(r.search(k) for r in quant_re):
                    base = k[: -len(".weight")]
                    if args.fp8_dense:
                        q, s = quantize_fp8(t.to(args.device))
                        put(f"{base}.weight", q)
                    else:
                        q, s = quantize_mxfp4(t.to(args.device))
                        put(f"{base}.weight_packed", q)
                    put(f"{base}.weight_scale", s)
                    stats["quantized"] += 1
                else:
                    put(k, t)
                    stats["copied"] += 1
        print(f"done {f} {stats}", flush=True)
    flush()

    total = sum(os.path.getsize(os.path.join(args.dst, v)) for v in set(out_map.values()))
    json.dump(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(out_map.items()))},
        open(os.path.join(args.dst, "model.safetensors.index.json"), "w"),
        indent=2,
    )
    cfg = json.load(open(os.path.join(args.src, "config.json")))
    fp8_targets = ["re:.*" + p.replace(r"\.weight$", "$") for p in QUANTIZE] if args.fp8_dense else None
    json.dump(build_config(cfg, args.weight_only, fp8_targets),
              open(os.path.join(args.dst, "config.json"), "w"), indent=2)
    for fn in os.listdir(args.src):
        if fn.endswith(".safetensors") or fn in ("config.json", "model.safetensors.index.json"):
            continue
        src = os.path.join(args.src, fn)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(args.dst, fn))
    print("finished", stats, f"{total / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
