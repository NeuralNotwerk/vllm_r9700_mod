# vLLM (ROCm) + vllm-r9700-mod.
#
# The base is pinned by digest: the plugin wires into vLLM internals that move
# between releases, so bump BASE_IMAGE only after re-running the tests on it.
# Upstream tag at the time of pinning: vllm/vllm-openai-rocm:qwen4 (vLLM
# 0.35.0.dev0+g683f0b06219e, ROCm 7.x, torch 2.14, triton 3.8).
ARG BASE_IMAGE=vllm/vllm-openai-rocm@sha256:f0b1907a237ba8c7b62e537297ed8944944cb94c97496500107182318c57ad5a
FROM ${BASE_IMAGE}

COPY . /opt/vllm-r9700-mod
# --no-deps: never let pip replace the image's ROCm builds of torch/vllm/triton.
RUN pip install --no-cache-dir --no-deps --no-build-isolation /opt/vllm-r9700-mod \
 && python3 -c "from importlib.metadata import entry_points as e; \
assert any(p.value == 'vllm_r9700_mod:register' for p in e(group='vllm.general_plugins'))"

# Entrypoint and CMD are inherited: the container runs `vllm serve "$@"`.
