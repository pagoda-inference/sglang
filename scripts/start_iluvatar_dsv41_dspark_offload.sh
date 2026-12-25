#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
model_path=${MODEL_PATH:-/ssd/models/DeepSeek-V4.1-Flash-1017-W4A8}
tp_size=${TP_SIZE:-16}
ep_size=${EP_SIZE:-8}
attn_dp_size=${ATTN_DP_SIZE:-16}
moe_dp_size=${MOE_DP_SIZE:-1}
port=${PORT:-30000}
offload_group_size=${OFFLOAD_GROUP_SIZE:-32}
offload_prefetch_step=${OFFLOAD_PREFETCH_STEP:-1}
mem_fraction_static=${MEM_FRACTION_STATIC:-0.89}
max_running_requests=${MAX_RUNNING_REQUESTS:-32}
context_length=${CONTEXT_LENGTH:-200000}
max_total_tokens=${MAX_TOTAL_TOKENS:-}
load_balance_method=${LOAD_BALANCE_METHOD:-total_tokens}
max_prefill_tokens=${MAX_PREFILL_TOKENS:-16384}
schedule_policy=${SCHEDULE_POLICY:-fcfs}
chunked_prefill_size=${CHUNKED_PREFILL_SIZE:-4096}
swa_prefix_tails=${SWA_PREFIX_TAILS:-}
enable_decode_cuda_graph=${ENABLE_DECODE_CUDA_GRAPH:-0}
cuda_graph_decode_backend=${CUDA_GRAPH_DECODE_BACKEND:-full}
enable_dp_lm_head=${ENABLE_DP_LM_HEAD:-1}
mhc_fusion=${MHC_FUSION:-1}
multi_stream_overlap=${MULTI_STREAM_OVERLAP:-1}
cuda_graph_bs_list=${CUDA_GRAPH_BS_LIST:-"1 2"}
cuda_graph_max_bs_decode=${CUDA_GRAPH_MAX_BS_DECODE:-2}
enable_profile_cuda_graph=${ENABLE_PROFILE_CUDA_GRAPH:-0}
disable_overlap_schedule=${DISABLE_OVERLAP_SCHEDULE:-0}

kernel_shim=${SGL_KERNEL_SHIM_PATH:-/ssd/sgl_kernel-iluvatar-shim}
if [ -d "$kernel_shim/sgl_kernel" ]; then
    export PYTHONPATH="$kernel_shim:$repo_root/python${PYTHONPATH:+:$PYTHONPATH}"
else
    export PYTHONPATH="$repo_root/python${PYTHONPATH:+:$PYTHONPATH}"
fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
export SGLANG_FL_OOT_ENABLED=0
export USE_FLAGGEMS=0
export SGLANG_PLUGINS=__none__
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=${SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT:-shared}
export SGLANG_OPT_FUSE_WQA_WKV=1
export SGLANG_ENABLE_JIT_DEEPGEMM=0
export SGLANG_IS_FLASHINFER_AVAILABLE=false
export SGLANG_OFFLOAD_CACHE_DEVICE_TENSORS=${SGLANG_OFFLOAD_CACHE_DEVICE_TENSORS:-1}
export SGLANG_OPT_FUSE_MHC_POST_PRE="$mhc_fusion"
export SGLANG_OPT_USE_TILELANG_MHC_PRE="$mhc_fusion"
export SGLANG_OPT_USE_TILELANG_MHC_POST="$mhc_fusion"
export SGLANG_OPT_USE_MULTI_STREAM_OVERLAP="$multi_stream_overlap"
export SGLANG_DP_USE_GATHERV=${SGLANG_DP_USE_GATHERV:-1}

speculative_args=()
if [ "${ENABLE_DSPARK:-0}" = "1" ]; then
    speculative_args+=(
        --speculative-algorithm DSPARK
        --speculative-num-draft-tokens 6
        --speculative-num-steps 1
    )
fi

overlap_args=()
if [ "$disable_overlap_schedule" = "1" ]; then
    overlap_args+=(--disable-overlap-schedule)
fi

max_total_tokens_args=()
if [ -n "$max_total_tokens" ]; then
    max_total_tokens_args+=(--max-total-tokens $max_total_tokens)
fi

swa_args=()
if [ -n "$swa_prefix_tails" ]; then
    swa_args+=(--swa-prefix-tails "$swa_prefix_tails")
fi

cuda_graph_args=()
if [ "$enable_decode_cuda_graph" = "1" ]; then
    export SGLANG_ILUVATAR_ENABLE_CUDA_GRAPH=1
    cuda_graph_args+=(
        --cuda-graph-backend-decode "$cuda_graph_decode_backend"
        --cuda-graph-bs-decode ${cuda_graph_bs_list}
        --cuda-graph-max-bs-decode "$cuda_graph_max_bs_decode"
        --disable-prefill-cuda-graph
    )
    if [ "$enable_profile_cuda_graph" = "1" ]; then
        cuda_graph_args+=(--enable-profile-cuda-graph)
    fi
else
    cuda_graph_args+=(--disable-cuda-graph)
fi

dp_lm_head_args=()
if [ "$enable_dp_lm_head" = "1" ]; then
    dp_lm_head_args+=(--enable-dp-lm-head)
fi

exec python3 -m sglang.launch_server \
    --model-path "$model_path" \
    --served-model-name "$model_path" \
    --tp-size "$tp_size" \
    --ep-size "$ep_size" \
    --attention-data-parallel-size "$attn_dp_size" \
    --load-balance-method "$load_balance_method" \
    --moe-data-parallel-size "$moe_dp_size" \
    --attention-backend dsv4 \
    --dsv4-attn-backend flashmla \
    --kv-cache-dtype bfloat16 \
    --trust-remote-code \
    --dtype bfloat16 \
    --context-length $context_length \
    ${max_total_tokens_args[@]} \
    --mem-fraction-static "$mem_fraction_static" \
    "${cuda_graph_args[@]}" \
    --max-running-requests "$max_running_requests" \
    --max-prefill-tokens "$max_prefill_tokens" \
    --schedule-policy "$schedule_policy" \
    --chunked-prefill-size "$chunked_prefill_size" \
    --schedule-conservativeness 0.3 \
    "${speculative_args[@]}" \
    "${overlap_args[@]}" \
    "${swa_args[@]}" \
    "${dp_lm_head_args[@]}" \
    --offload-mode cpu \
    --offload-group-size "$offload_group_size" \
    --offload-num-in-group 1 \
    --offload-prefetch-step "$offload_prefetch_step" \
    --host 0.0.0.0 \
    --port "$port" \
    --skip-server-warmup
