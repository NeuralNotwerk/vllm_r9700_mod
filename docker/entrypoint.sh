#!/bin/bash
# Image entrypoint: `vllm serve "$@"`, with tensor + expert parallelism chosen
# from the number of GPUs the container can see when the caller did not choose.
#
#   1 GPU  -> arguments unchanged
#   N GPUs -> --tensor-parallel-size N appended
#
# Plain tensor parallelism: on 2x R9700 it beat TP + expert parallel at every
# concurrency measured (e.g. 722 vs 688 tok/s at 16 requests). Pass
# --enable-expert-parallel yourself to use EP.
#
# A GPU counts when its render node is present in the container (docker
# --device) and, if HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES /
# CUDA_VISIBLE_DEVICES is set, when it is listed there.
# Set VLLM_R9700_AUTO_TP=0 to pass the arguments through untouched.
# VLLM_R9700_ENTRYPOINT_DRY_RUN=1 prints the command instead of running it.
set -euo pipefail

auto=1
case "${VLLM_R9700_AUTO_TP:-1}" in 0|false|off) auto=0 ;; esac
for a in "$@"; do
    case "$a" in
        -tp|-tp=*|--tensor-parallel-size|--tensor-parallel-size=*|-pp|-pp=*|--pipeline-parallel-size|--pipeline-parallel-size=*|-dp|-dp=*|--data-parallel-size|--data-parallel-size=*|--help|--help=*|-h)
            auto=0 ;;
    esac
done

if [ "$auto" = 1 ]; then
    n=0
    for r in /dev/dri/renderD*; do
        [ -e "$r" ] || continue
        drv=$(basename "$(readlink -f "/sys/class/drm/$(basename "$r")/device/driver" 2>/dev/null)" 2>/dev/null || true)
        [ "$drv" = amdgpu ] && n=$((n + 1))
    done
    for v in HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES; do
        if [ -n "${!v:-}" ]; then
            m=$(tr ',' '\n' <<<"${!v}" | grep -c .)
            [ "$m" -lt "$n" ] && n=$m
        fi
    done
    if [ "$n" -gt 1 ]; then
        echo "vllm-r9700-mod entrypoint: $n GPUs visible -> --tensor-parallel-size $n" >&2
        set -- "$@" --tensor-parallel-size "$n"
    else
        echo "vllm-r9700-mod entrypoint: ${n} GPU visible, single-card serving" >&2
    fi
fi

if [ "${VLLM_R9700_ENTRYPOINT_DRY_RUN:-0}" = 1 ]; then
    echo "vllm serve $*"
    exit 0
fi
exec vllm serve "$@"
