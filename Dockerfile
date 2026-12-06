# Mainline vLLM (ROCm) compiled for RDNA4 + vllm-r9700-mod.
#
# Why two stages: vLLM's published ROCm nightlies compile their HIP extensions
# (_C, _moe_C, _rocm_C, ...) for the CI architectures only (gfx90a/gfx942/
# gfx950). On gfx1200/gfx1201 every compiled vLLM op then fails with "device
# kernel image is invalid" (some, like moe_align_block_size, fail silently and
# return garbage). Stage 1 rebuilds mainline vLLM at a pinned commit for RDNA4
# on top of the nightly's ROCm stack (torch, triton, aiter); stage 2 installs it
# into that same image and adds the plugin.
#
# Both pins move together: bump them only after re-running the tests.
ARG BASE_IMAGE=vllm/vllm-openai-rocm@sha256:bb3c4f055eafb95b1b181e93f4b7ffed69cf572b2c4720fe3d8be21d246befa7
# ^ vllm/vllm-openai-rocm:nightly-9bf3920799299413edbed2e23ad1f216dc5e0e91 (torch 2.14, triton 3.8)
ARG VLLM_REPO=https://github.com/vllm-project/vllm.git
ARG VLLM_COMMIT=d4d5313884d22fa94973c61919dcda97b8a75084
ARG R9700_ARCHS="gfx1201;gfx1200"

FROM ${BASE_IMAGE} AS vllm-build
ARG VLLM_REPO
ARG VLLM_COMMIT
ARG R9700_ARCHS
ARG MAX_JOBS=24
# vLLM's Rust frontend is device independent but needs a toolchain to build.
RUN curl -fsSL --retry 3 https://sh.rustup.rs -o /tmp/rustup.sh \
 && sh /tmp/rustup.sh -y --profile minimal --default-toolchain stable \
 && rm /tmp/rustup.sh
ENV PATH=/root/.cargo/bin:${PATH}
RUN git clone --filter=blob:none "${VLLM_REPO}" /src/vllm \
 && git -C /src/vllm checkout --detach "${VLLM_COMMIT}"
WORKDIR /src/vllm
RUN --mount=type=cache,id=vllm-r9700-ccache,target=/root/.cache/ccache \
    PYTORCH_ROCM_ARCH="${R9700_ARCHS}" VLLM_TARGET_DEVICE=rocm MAX_JOBS="${MAX_JOBS}" \
    CCACHE_DIR=/root/.cache/ccache PYTHONDONTWRITEBYTECODE=1 \
    pip wheel --no-deps --no-build-isolation -v -w /dist . 2>&1 | tail -n 40 \
 && ls /dist/vllm-*.whl

FROM ${BASE_IMAGE}
ARG R9700_ARCHS
# --no-deps: keep the nightly's ROCm builds of torch/triton/aiter.
RUN --mount=type=bind,from=vllm-build,src=/dist,target=/dist \
    pip install --no-cache-dir --no-deps --force-reinstall /dist/vllm-*.whl
# Fail the build if the HIP extensions do not carry RDNA4 code.
RUN python3 - "${R9700_ARCHS}" <<'EOF'
import os, re, sys, vllm
d = os.path.dirname(vllm.__file__)
want = sys.argv[1].split(";")
for so in ("_C.abi3.so", "_moe_C_stable_libtorch.abi3.so", "_C_stable_libtorch.abi3.so"):
    p = os.path.join(d, so)
    if not os.path.exists(p):
        continue
    found = set(re.findall(rb"amdgcn-amd-amdhsa--(gfx[0-9a-f]+)", open(p, "rb").read()))
    missing = [a for a in want if a.encode() not in found]
    assert not missing, f"{so} lacks {missing}"
print("vLLM extensions carry", want)
EOF

COPY . /opt/vllm-r9700-mod
RUN pip install --no-cache-dir --no-deps --no-build-isolation /opt/vllm-r9700-mod \
 && python3 -c "from importlib.metadata import entry_points as e; \
assert any(p.value == 'vllm_r9700_mod:register' for p in e(group='vllm.general_plugins'))"

# Pre-build the HIP extensions (no GPU needed) so serving does not compile
# them on first use.
RUN VLLM_R9700_MOD_ARCHS="${R9700_ARCHS}" python3 -c \
    "from vllm_r9700_mod.ops import int4_w4a4, moe_gemv; int4_w4a4._ext(); moe_gemv._ext(); print('HIP extensions built')"

# Runtime defaults for RDNA4 serving.
# - The base image sets DEBUG_CLR_DEVICE_ORDERING_EDGE=2. With it, a HIP graph
#   that forks to a side stream more than a few times (vLLM does so in every
#   layer) runs each kernel at ~20-48 us instead of ~2-3 us, capping decode
#   near 15 tok/s per stream. 0 restores normal graph dispatch.
# - HSA_ENABLE_IPC_MODE_LEGACY=1 (base image) makes RCCL's hipIpcGetMemHandle
#   fail between R9700s, so tensor parallelism cannot start.
# - GPU_MAX_HW_QUEUES=1: with more than one hardware queue, captured graphs
#   run every kernel at ~20 us at batch sizes that change per launch.
# - TRITON_CACHE_DIR under /root/.cache/vllm: mount that directory as a volume
#   and compiled kernels plus the plugin's autotune results survive restarts.
ENV DEBUG_CLR_DEVICE_ORDERING_EDGE=0 \
    GPU_MAX_HW_QUEUES=1 \
    HSA_ENABLE_IPC_MODE_LEGACY=0 \
    TRITON_CACHE_DIR=/root/.cache/vllm/triton

# Entrypoint: `vllm serve "$@"`, adding --tensor-parallel-size N
# when N > 1 GPUs are visible and no parallelism was
# given (VLLM_R9700_AUTO_TP=0 disables). The plugin itself also applies the two
# runtime settings above at load, for images not built from this file.
COPY docker/entrypoint.sh /usr/local/bin/vllm-r9700-entrypoint
ENTRYPOINT ["/usr/local/bin/vllm-r9700-entrypoint"]
