#!/usr/bin/env bash
set -euo pipefail

host=${HOST_IP:-192.168.4.29}
port=${PORT:-30000}
model_path=${MODEL_PATH:-/models/models/DeepSeek-V4.1-Flash-1017}
served_model_name=${SERVED_MODEL_NAME:-/ssd/models/DeepSeek-V4.1-Flash-1017-W4A8}
input_len=${INPUT_LEN:-4096}
output_len=${OUTPUT_LEN:-1024}
batch=${BATCH:-1}
num_prompts=${NUM_PROMPTS:-$((batch * 3))}
result_dir=${RESULT_DIR:-/tmp/iluvatar-dspark-offload-bench}

mkdir -p "$result_dir"
result_log="$result_dir/input_${input_len}_output_${output_len}_batch_${batch}.log"

python3 -m sglang.bench_serving \
    --backend sglang-oai \
    --host "$host" \
    --port "$port" \
    --model "$model_path" \
    --tokenizer "$model_path" \
    --served-model-name "$served_model_name" \
    --dataset-name generated-shared-prefix \
    --random-range-ratio 1.0 \
    --request-rate inf \
    --gsp-num-groups 1 \
    --gsp-prompts-per-group "$num_prompts" \
    --gsp-system-prompt-len 0 \
    --gsp-question-len "$input_len" \
    --gsp-output-len "$output_len" \
    --max-concurrency "$batch" \
    --warmup-requests 0 \
    --num-prompts "$num_prompts" \
    2>&1 | tee "$result_log"
