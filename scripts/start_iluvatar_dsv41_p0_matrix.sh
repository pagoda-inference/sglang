#!/usr/bin/env bash
set -euo pipefail

mode=${1:?Usage: start_iluvatar_dsv41_p0_matrix.sh A|B|C|D}
mem_fraction_static=${MEM_FRACTION_STATIC:-0.89}
p0_log_tag=${P0_LOG_TAG:-}

common_env=(
    ENABLE_DSPARK=0
    MEM_FRACTION_STATIC="$mem_fraction_static"
    MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-2}"
    CONTEXT_LENGTH="${CONTEXT_LENGTH:-200000}"
    SGLANG_DP_USE_GATHERV="${SGLANG_DP_USE_GATHERV:-0}"
)

case "$mode" in
    A)
        env_settings=(
            "${common_env[@]}"
            ENABLE_DECODE_CUDA_GRAPH="${ENABLE_DECODE_CUDA_GRAPH:-0}"
            OFFLOAD_GROUP_SIZE="${OFFLOAD_GROUP_SIZE:-32}"
            SGLANG_OFFLOAD_CACHE_DEVICE_TENSORS="${SGLANG_OFFLOAD_CACHE_DEVICE_TENSORS:-1}"
        )
        ;;
    B)
        env_settings=(
            "${common_env[@]}"
            ENABLE_DECODE_CUDA_GRAPH=1
            OFFLOAD_GROUP_SIZE=0
            SGLANG_OFFLOAD_CACHE_DEVICE_TENSORS=0
        )
        ;;
    C)
        env_settings=(
            "${common_env[@]}"
            ENABLE_DECODE_CUDA_GRAPH=1
            OFFLOAD_GROUP_SIZE=32
            SGLANG_OFFLOAD_CACHE_DEVICE_TENSORS=1
        )
        ;;
    D)
        env_settings=(
            ENABLE_DSPARK=1
            MEM_FRACTION_STATIC="$mem_fraction_static"
            MAX_RUNNING_REQUESTS=2
            CONTEXT_LENGTH=200000
            ENABLE_DECODE_CUDA_GRAPH=1
            OFFLOAD_GROUP_SIZE=32
            SGLANG_OFFLOAD_CACHE_DEVICE_TENSORS=1
        )
        ;;
    *)
        echo "Unknown mode: $mode" >&2
        exit 2
        ;;
esac

repo_root=$(cd "$(dirname "$0")/.." && pwd)
log_path="/ssd/logs/p0_${mode}${p0_log_tag:+_$p0_log_tag}_decode_graph_ctx200k.log"

exec env "${env_settings[@]}" \
    bash "$repo_root/scripts/start_iluvatar_dsv41_dspark_offload.sh" \
    >"$log_path" 2>&1
