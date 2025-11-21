#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# ============================================================================
# Generate 1000 questions with top-20 logits only, output to newgen1000/
# ============================================================================

set -e  # Exit on error

# Get the directory of this script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_ROOT"

# Model paths
LLAMA_MODEL="models/meta-llama--Llama-3.1-8B-Instruct"
LLAMA_70B_MODEL="models/Meta-Llama-3.1-70B-Instruct-AWQ-INT4"

# Server configuration
LLAMA_PORT=8001
LLAMA_70B_PORT=8002
LLAMA_LOG="logs/llama_8b_server.log"
LLAMA_70B_LOG="logs/llama_70b_awq_server.log"

# Create logs directory and log file with timestamp
mkdir -p logs
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
MAIN_LOG="logs/newgen1000_run_${TIMESTAMP}.log"
echo "Main execution log: $MAIN_LOG"

# Initialize log file with header
{
    echo "============================================================"
    echo "NewGen1000 Sequential Execution Log"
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
    # Use tee to write to both terminal and log file
    "$@" 2>&1 | tee -a "$MAIN_LOG"
    local exit_code=${PIPESTATUS[0]}

    if [ $exit_code -eq 0 ]; then
        log_with_time "COMPLETE: $cmd_description (exit code: $exit_code)"
    else
        log_with_time "FAILED: $cmd_description (exit code: $exit_code)"
    fi

    return $exit_code
}

# Function to wait for server to be ready
wait_for_server() {
    local port=$1
    local model_name=$2
    local max_attempts=180  # 3 minutes
    local attempt=0

    log_msg "Waiting for $model_name server on port $port to be ready..."

    while [ $attempt -lt $max_attempts ]; do
        if curl -s http://0.0.0.0:$port/health > /dev/null 2>&1; then
            log_with_time "✓ $model_name server is ready!"
            return 0
        fi

        attempt=$((attempt + 1))
        if [ $((attempt % 20)) -eq 0 ]; then
            log_msg "  Still waiting... ($attempt/$max_attempts)"
        fi
        sleep 1
    done

    log_with_time "✗ ERROR: $model_name server failed to start within timeout"
    return 1
}

# Function to stop server gracefully
stop_server() {
    local pid=$1
    local name=$2

    if [ ! -z "$pid" ] && kill -0 $pid 2>/dev/null; then
        log_msg "Stopping $name server (PID: $pid)..."
        kill $pid

        # Wait for graceful shutdown (max 30 seconds)
        local count=0
        while kill -0 $pid 2>/dev/null && [ $count -lt 30 ]; do
            sleep 1
            count=$((count + 1))
        done

        # Force kill if still running
        if kill -0 $pid 2>/dev/null; then
            log_msg "Force stopping $name server..."
            kill -9 $pid 2>/dev/null || true
        fi

        log_with_time "✓ $name server stopped"
    fi
}

# Cleanup function
cleanup() {
    log_msg ""
    log_msg "============================================================"
    log_msg "Cleaning up..."
    log_msg "============================================================"

    stop_server "$LLAMA_PID" "LLaMA-3.1-8B"
    stop_server "$LLAMA_70B_PID" "LLaMA-3.1-70B-AWQ"

    log_with_time "Cleanup complete!"
    log_msg ""
    log_msg "============================================================"
    log_msg "Execution log saved to: $MAIN_LOG"
    log_msg "============================================================"
}

# Set trap to cleanup on script exit
trap cleanup EXIT INT TERM

# Initialize PIDs
LLAMA_PID=""
LLAMA_70B_PID=""

# Model configuration for the script
MODEL="meta-llama/Llama-3.1-8B-Instruct"
MODE="dynamic"
N=1000
OUTPUT_FOLDER="newgen1000"

# Log initial banner
log_msg "============================================================"
log_msg "NewGen1000 Evaluation (Sequential - Single GPU)"
log_msg "============================================================"
log_msg "Running in 3 phases to handle single GPU constraint:"
log_msg "  Phase 1: Generate questions (LLaMA-3.1-70B-AWQ-INT4)"
log_msg "  Phase 2: Run inference with TOP-20 logits (LLaMA-3.1-8B)"
log_msg "  Phase 3: Evaluate results (LLaMA-3.1-70B-AWQ-INT4)"
log_msg "============================================================"
log_msg "Configuration:"
log_msg "  Model: $MODEL"
log_msg "  Mode: $MODE"
log_msg "  N: $N"
log_msg "  Output Folder: $OUTPUT_FOLDER"
log_msg "  Logits: TOP-20 only (no full vocabulary)"
log_msg "============================================================"

log_msg ""
log_msg "============================================================"
log_msg "PHASE 1: Generate Test Questions with LLaMA-3.1-70B-AWQ-INT4"
log_msg "============================================================"

# Start LLaMA 70B AWQ server for question generation
log_msg "Starting LLaMA-3.1-70B-AWQ-INT4 server..."
log_msg "  GPU Memory: 90% (~85 GB for excellent KV cache)"
log_msg "  Server log: $LLAMA_70B_LOG"
vllm serve "$LLAMA_70B_MODEL" --port $LLAMA_70B_PORT --gpu-memory-utilization 0.90 --served-model-name "hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4" > "$LLAMA_70B_LOG" 2>&1 &
LLAMA_70B_PID=$!
log_with_time "LLaMA 70B AWQ server started with PID: $LLAMA_70B_PID"

# Wait for LLaMA 70B server to be ready
if ! wait_for_server $LLAMA_70B_PORT "LLaMA-3.1-70B-AWQ"; then
    log_with_time "Failed to start LLaMA 70B AWQ server. Check logs at: $LLAMA_70B_LOG"
    exit 1
fi

log_msg ""
run_logged "Question Generation (N=$N)" \
    python -m tasks.shortform.precise_wikiqa \
        --do_generate_prompt \
        --model $MODEL \
        --wiki_src goodwiki \
        --mode $MODE \
        --inference_method vllm \
        --N $N

# Stop LLaMA 70B server to free GPU memory
stop_server "$LLAMA_70B_PID" "LLaMA-3.1-70B-AWQ"
LLAMA_70B_PID=""
log_msg "Waiting 5 seconds for GPU memory to clear..."
sleep 5

log_msg ""
log_msg "============================================================"
log_msg "PHASE 2: Run Inference with LLaMA-3.1-8B (Top-20 Logits Only)"
log_msg "============================================================"

# Note: When using --save_logprobs, vLLM's Python API is used directly
# (no server needed), which loads the model and extracts logit vectors
log_msg ""
log_msg "Running model inference with TOP-20 logit extraction..."
log_msg "  Using vLLM Python API (direct model loading, no server)"
log_msg "  Output folder: output/$OUTPUT_FOLDER/"

run_logged "Inference with Top-20 Logits (N=$N)" \
    python -m tasks.shortform.precise_wikiqa \
        --do_inference \
        --model $MODEL \
        --wiki_src goodwiki \
        --mode $MODE \
        --inference_method vllm \
        --N $N \
        --save_logprobs \
        --save_top20_only \
        --output_folder $OUTPUT_FOLDER \
        --reuse_existing_questions

log_msg "Waiting 5 seconds for GPU memory to clear..."
sleep 5

log_msg ""
log_msg "============================================================"
log_msg "PHASE 3: Evaluate Results with LLaMA-3.1-70B-AWQ-INT4"
log_msg "============================================================"

# Clear old evaluation cache
MODEL_NAME=$(echo $MODEL | awk -F'/' '{print $NF}')
OUTPUT_DIR="output/${OUTPUT_FOLDER}/${MODEL_NAME}"
EVAL_CACHE="${OUTPUT_DIR}/abstain_eval_raw.jsonl"
EVAL_RESULTS="${OUTPUT_DIR}/eval_results.json"

log_msg "Clearing old evaluation cache and results..."
rm -f "$EVAL_CACHE"
rm -f "$EVAL_RESULTS"
log_msg "✓ Cache cleared"

# Start LLaMA 70B AWQ server again for evaluation
log_msg "Starting LLaMA-3.1-70B-AWQ-INT4 server..."
log_msg "  GPU Memory: 90% (~85 GB for excellent KV cache)"
log_msg "  Server log: $LLAMA_70B_LOG"
vllm serve "$LLAMA_70B_MODEL" --port $LLAMA_70B_PORT --gpu-memory-utilization 0.90 --served-model-name "hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4" > "$LLAMA_70B_LOG" 2>&1 &
LLAMA_70B_PID=$!
log_with_time "LLaMA 70B AWQ server started with PID: $LLAMA_70B_PID"

# Wait for LLaMA 70B server to be ready
if ! wait_for_server $LLAMA_70B_PORT "LLaMA-3.1-70B-AWQ"; then
    log_with_time "Failed to start LLaMA 70B AWQ server. Check logs at: $LLAMA_70B_LOG"
    exit 1
fi

log_msg ""
run_logged "Evaluation (N=$N)" \
    python -m tasks.shortform.precise_wikiqa \
        --do_eval \
        --model $MODEL \
        --wiki_src goodwiki \
        --mode $MODE \
        --inference_method vllm \
        --N $N \
        --output_folder $OUTPUT_FOLDER

log_msg ""
log_msg "============================================================"
log_msg "All phases complete!"
log_msg "============================================================"
log_with_time "Execution finished"
log_msg "Results saved to: output/$OUTPUT_FOLDER/Llama-3.1-8B-Instruct/"
log_msg ""

# Display results summary
if [ -f "$EVAL_RESULTS" ]; then
    log_msg "Results Summary:"
    python3 -c "
import json
with open('$EVAL_RESULTS', 'r') as f:
    results = json.load(f)
    print(f\"  Total Samples:        {len(results.get('abstantion', []))}\")
    print(f\"  Refusal Rate:         {results['refusal_rate']:.1%}\")
    print(f\"  Hallucination Rate:   {results['halu_Rate']:.1%}\")
    print(f\"  Correct Rate:         {results['correct_rate']:.1%}\")
" 2>/dev/null || log_msg "  (Could not parse results - check file manually)"
fi
log_msg "============================================================"
