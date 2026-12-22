#!/usr/bin/env bash
set -euo pipefail

repo_root=$(dirname $0)/..
model_path=${MODEL_PATH:-/ssd/models/DeepSeek-V4.1-Flash-1017-W4A8}
host=${HOST:-127.0.0.1}
port=${PORT:-30000}
batch=${BATCH:-1}
gsp_num_groups=${GSP_NUM_GROUPS:-1}
num_prompts=${NUM_PROMPTS:-$((batch * 3))}
gsp_prompts_per_group=${GSP_PROMPTS_PER_GROUP:-$((num_prompts / gsp_num_groups))}
input_tokens=${INPUT_TOKENS:-4096}
output_tokens=${OUTPUT_TOKENS:-64}
gsp_system_tokens=${GSP_SYSTEM_TOKENS:-$((input_tokens * 90 / 100))}
gsp_question_tokens=${GSP_QUESTION_TOKENS:-$((input_tokens - gsp_system_tokens))}
flush_cache=${FLUSH_CACHE:-0}
tag=${TAG:-tp16}
log_path=${LOG_PATH:-/ssd/logs/bench_${tag}_b${batch}_in${input_tokens}_out${output_tokens}.log}
flush_cache_args=()
if [ $flush_cache = 1 ]; then
    flush_cache_args+=(--flush-cache)
fi
export PYTHONPATH=/ssd/sgl_kernel-iluvatar-shim:$repo_root/python${PYTHONPATH:+:$PYTHONPATH}

python3 -m sglang.bench_serving \
    --backend sglang-oai \
    --host $host \
    --port $port \
    --model $model_path \
    --tokenizer $model_path \
    --served-model-name $model_path \
    --max-concurrency $batch \
    --seed ${SEED:-12345} \
    --random-range-ratio 1.0 \
    --request-rate inf \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups "$gsp_num_groups" \
    --gsp-prompts-per-group "$gsp_prompts_per_group" \
    --gsp-system-prompt-len "$gsp_system_tokens" \
    --gsp-question-len "$gsp_question_tokens" \
    --gsp-output-len $output_tokens \
    ${flush_cache_args[@]} \
    --warmup-requests 1 \
    --num-prompts "$num_prompts" \
    2>&1 | tee $log_path

grep -aE '^(Mean TPOT|Mean TTFT|Median ITL|Request throughput|Output token throughput)' $log_path || true
