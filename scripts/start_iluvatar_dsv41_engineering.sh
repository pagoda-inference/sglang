#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
log_tag=${LOG_TAG:-engineering-breakable}

exec env \
    ENABLE_DSPARK=0 \
    MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.91}" \
    MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-128}" \
    CONTEXT_LENGTH="${CONTEXT_LENGTH:-200000}" \
    SGLANG_DP_USE_GATHERV=0 \
    ENABLE_DECODE_CUDA_GRAPH=1 \
    CUDA_GRAPH_DECODE_BACKEND=breakable \
    CUDA_GRAPH_BS_LIST="${CUDA_GRAPH_BS_LIST:-1 2 4 8}" \
    CUDA_GRAPH_MAX_BS_DECODE="${CUDA_GRAPH_MAX_BS_DECODE:-8}" \
    DISABLE_OVERLAP_SCHEDULE=1 \
    SGLANG_BCG_TRACE_REPLAY=0 \
    SGLANG_BCG_SYNC_REPLAY=0 \
    OFFLOAD_GROUP_SIZE=0 \
    SGLANG_OFFLOAD_CACHE_DEVICE_TENSORS=0 \
    bash "$repo_root/scripts/start_iluvatar_dsv41_dspark_offload.sh" \
    >"/ssd/logs/${LOG_PATH:-dsv41_${log_tag}.log}" 2>&1
