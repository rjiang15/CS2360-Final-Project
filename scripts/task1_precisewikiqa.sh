#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

set -e  # Exit on error

# Get project root directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_ROOT"

# Create logs directory and log file with timestamp
mkdir -p logs
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
MAIN_LOG="logs/task1_precisewikiqa_${TIMESTAMP}.log"
echo "Main execution log: $MAIN_LOG"

# Initialize log file with header
{
    echo "============================================================"
    echo "PreciseWikiQA Task 1 Execution Log"
    echo "Started at: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "============================================================"
    echo ""
} > "$MAIN_LOG"

# Function to log messages to both terminal and file
log_msg() {
    local message="$1"
    echo "$message" | tee -a "$MAIN_LOG"
}

# Function to log with timestamp
log_with_time() {
    local message="$1"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $message" | tee -a "$MAIN_LOG"
}

# Function to run command with logging
run_logged() {
    local cmd_description="$1"
    shift

    log_with_time "START: $cmd_description"

    # Run command, capturing both stdout and stderr
    "$@" 2>&1 | tee -a "$MAIN_LOG"
    local exit_code=${PIPESTATUS[0]}

    if [ $exit_code -eq 0 ]; then
        log_with_time "COMPLETE: $cmd_description (exit code: $exit_code)"
    else
        log_with_time "FAILED: $cmd_description (exit code: $exit_code)"
    fi

    return $exit_code
}

# Cleanup function
cleanup() {
    log_msg ""
    log_msg "============================================================"
    log_with_time "Execution finished"
    log_msg "Execution log saved to: $MAIN_LOG"
    log_msg "============================================================"
}

# Set trap to cleanup on script exit
trap cleanup EXIT INT TERM

MODELS=(
    "meta-llama/Llama-3.1-8B-Instruct"
    # "meta-llama/Llama-3.1-70B-Instruct"
    # "meta-llama/Llama-3.1-405B-Instruct-FP8"
    # "meta-llama/Llama-3.3-70B-Instruct"
    # "google/gemma-2-9b-it"
    # "google/gemma-2-27b-it"
    # "Qwen/Qwen2.5-7B-Instruct"
    # "Qwen/Qwen2.5-14B-Instruct"
    # "mistralai/Mistral-7B-Instruct-v0.3"
    # "mistralai/Mistral-Nemo-Instruct-2407"
    # "claude-3-sonnet"
    # "claude-3-haiku"
    # "gpt-4o"
)

MODE=dynamic
N=5

log_msg "============================================================"
log_msg "PreciseWikiQA Task 1 - All-in-One Execution"
log_msg "============================================================"
log_msg "Configuration:"
log_msg "  Mode: $MODE"
log_msg "  N: $N"
log_msg "  Models to evaluate: ${#MODELS[@]}"
log_msg "============================================================"
log_msg ""

for MODEL in "${MODELS[@]}"
do
    log_msg "============================================================"
    log_msg "Processing Model: $MODEL"
    log_msg "============================================================"

    run_logged "PreciseWikiQA for $MODEL (generate + inference + eval)" \
        python -m tasks.shortform.precise_wikiqa \
            --do_generate_prompt \
            --do_inference \
            --do_eval \
            --model "$MODEL" \
            --wiki_src goodwiki \
            --mode "$MODE" \
            --inference_method vllm \
            --N "$N"

    log_msg ""
done

log_msg "============================================================"
log_msg "All models processed successfully!"
log_msg "============================================================"
