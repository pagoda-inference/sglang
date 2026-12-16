#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
model_path=${MODEL_PATH:-/ssd/models/DeepSeek-V4.1-Flash-1017-W4A8}
tp_size=${TP_SIZE:-16}
ep_size=${EP_SIZE:-8}
attn_dp_size=${ATTN_DP_SIZE:-2}
moe_dp_size=${MOE_DP_SIZE:-1}
port=${PORT:-30000}

kernel_shim=${SGL_KERNEL_SHIM_PATH:-/ssd/sgl_kernel-iluvatar-shim}
if [ -d "$kernel_shim/sgl_kernel" ]; then
    export PYTHONPATH="$kernel_shim:$repo_root/python${PYTHONPATH:+:$PYTHONPATH}"
else
    export PYTHONPATH="$repo_root/python${PYTHONPATH:+:$PYTHONPATH}"
fi
export SGLANG_FL_OOT_ENABLED=0
export USE_FLAGGEMS=0
export SGLANG_PLUGINS=__none__
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared
export PYTHONFAULTHANDLER=${PYTHONFAULTHANDLER:-1}
export MALLOC_CHECK_=${MALLOC_CHECK_:-3}
if [ -f "$repo_root/native_backtrace.so" ]; then
    export LD_PRELOAD="$repo_root/native_backtrace.so${LD_PRELOAD:+:$LD_PRELOAD}"
fi

exec python3 -m sglang.launch_server \
    --model-path "$model_path" \
    --tp-size "$tp_size" \
    --ep-size "$ep_size" \
    --attention-data-parallel-size "$attn_dp_size" \
    --moe-data-parallel-size "$moe_dp_size" \
    --trust-remote-code \
    --dtype bfloat16 \
    --mem-fraction-static 0.80 \
    --cuda-graph-max-bs-decode 2 \
    --disable-cuda-graph \
    --disable-custom-all-reduce \
    --max-running-requests 2 \
    --context-length 65536 \
    --host 0.0.0.0 \
    --port "$port" \
    --disable-overlap-schedule --skip-server-warmup
