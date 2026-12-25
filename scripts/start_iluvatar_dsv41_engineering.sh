#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
log_path=${LOG_PATH:-/ssd/logs/dsv41_engineering-breakable.log}

kernel_shim=${SGL_KERNEL_SHIM_PATH:-/ssd/sgl_kernel-iluvatar-shim}
if [ -d "$kernel_shim/sgl_kernel" ]; then
    export PYTHONPATH="$kernel_shim:$repo_root/python${PYTHONPATH:+:$PYTHONPATH}"
else
    export PYTHONPATH="$repo_root/python${PYTHONPATH:+:$PYTHONPATH}"
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export SGLANG_FL_OOT_ENABLED=0
export USE_FLAGGEMS=0
export SGLANG_PLUGINS=__none__
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared
export SGLANG_OPT_FUSE_WQA_WKV=1
export SGLANG_ENABLE_JIT_DEEPGEMM=0
export SGLANG_IS_FLASHINFER_AVAILABLE=false
export SGLANG_OFFLOAD_CACHE_DEVICE_TENSORS=1
export SGLANG_OPT_FUSE_MHC_POST_PRE=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=1
export SGLANG_OPT_USE_TILELANG_MHC_POST=1
export SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=1
export SGLANG_DP_USE_GATHERV=0
export SGLANG_DP_USE_REDUCE_SCATTER=1
export SGLANG_ILUVATAR_ENABLE_CUDA_GRAPH=1
export SGLANG_BCG_TRACE_REPLAY=0
export SGLANG_BCG_SYNC_REPLAY=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec python3 -m sglang.launch_server \
    --model-path /ssd/models/DeepSeek-V4.1-Flash-1017-W4A8 \
    --served-model-name /ssd/models/DeepSeek-V4.1-Flash-1017-W4A8 \
    --tp-size 16 \
    --ep-size 8 \
    --attention-data-parallel-size 16 \
    --load-balance-method total_tokens \
    --moe-data-parallel-size 1 \
    --attention-backend dsv4 \
    --dsv4-attn-backend flashmla \
    --kv-cache-dtype bfloat16 \
    --trust-remote-code \
    --dtype bfloat16 \
    --context-length 200000 \
    --max-total-tokens 220000 \
    --mem-fraction-static 0.91 \
    --cuda-graph-backend-decode breakable \
    --cuda-graph-bs-decode 1 2 \
    --cuda-graph-max-bs-decode 2 \
    --disable-prefill-cuda-graph \
    --max-running-requests 32 \
    --max-prefill-tokens 8192 \
    --schedule-policy lpm \
    --chunked-prefill-size 16384 \
    --schedule-conservativeness 0.3 \
    --disable-overlap-schedule \
    --swa-prefix-tails 1 \
    --enable-dp-lm-head \
    --offload-mode cpu \
    --offload-group-size 0 \
    --offload-num-in-group 1 \
    --offload-prefetch-step 1 \
    --host 0.0.0.0 \
    --port 30000 \
    --skip-server-warmup \
    >"$log_path" 2>&1
