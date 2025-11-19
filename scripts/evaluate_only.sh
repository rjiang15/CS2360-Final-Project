#!/bin/bash

# ============================================================================
# Standalone Evaluation Script for PreciseWikiQA
# ============================================================================
# This script ONLY performs evaluation on existing generation.jsonl file.
# No question generation or inference - just evaluation.
#
# Usage: bash scripts/evaluate_only.sh
# ============================================================================

set -e  # Exit on error

# ============================================================================
# CONFIGURATION - Edit these to switch evaluator models
# ============================================================================

# Choose evaluator model (uncomment ONE):
EVALUATOR_MODEL="llama70b"   # LLaMA-3.1-70B-AWQ-INT4 (quantized, ~38GB VRAM)
# EVALUATOR_MODEL="qwen32b"      # Qwen3-32B (~64GB VRAM)

# Model being evaluated (don't change unless evaluating different model)
TESTED_MODEL="meta-llama/Llama-3.1-8B-Instruct"

# ============================================================================
# Model Configurations
# ============================================================================

if [ "$EVALUATOR_MODEL" = "llama70b" ]; then
    MODEL_NAME="hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4"
    MODEL_PATH="models/Meta-Llama-3.1-70B-Instruct-AWQ-INT4"
    SERVER_PORT=8002
    GPU_MEMORY=0.90
    MODEL_DISPLAY_NAME="LLaMA-3.1-70B-AWQ-INT4"
elif [ "$EVALUATOR_MODEL" = "qwen32b" ]; then
    MODEL_NAME="Qwen/Qwen3-32B"
    MODEL_PATH="models/Qwen--Qwen3-32B"
    SERVER_PORT=8002  # Changed from 8003 to match model_map in utils/lm.py
    GPU_MEMORY=0.85
    MODEL_DISPLAY_NAME="Qwen3-32B"
else
    echo "ERROR: Invalid EVALUATOR_MODEL. Must be 'llama70b' or 'qwen32b'"
    exit 1
fi

# ============================================================================
# Derived Paths
# ============================================================================

TESTED_MODEL_NAME=$(echo $TESTED_MODEL | awk -F'/' '{print $NF}')
OUTPUT_DIR="output/precise_wikiqa_goodwiki_dynamic/${TESTED_MODEL_NAME}"
GENERATION_FILE="${OUTPUT_DIR}/generation.jsonl"
SERVER_LOG="logs/evaluator_${EVALUATOR_MODEL}_server.log"
EVAL_CACHE="${OUTPUT_DIR}/abstain_eval_raw.jsonl"
EVAL_RESULTS="${OUTPUT_DIR}/eval_results.json"

SERVER_PID=""

# ============================================================================
# Helper Functions
# ============================================================================

log_msg() {
    echo "$1"
}

log_with_time() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

wait_for_server() {
    local port=$1
    local name=$2
    local max_wait=180  # 3 minutes
    local count=0

    log_msg "Waiting for $name server on port $port to be ready..."
    log_msg "  (This can take 2-3 minutes for large models to load...)"

    while [ $count -lt $max_wait ]; do
        if curl -s http://0.0.0.0:${port}/health > /dev/null 2>&1; then
            log_with_time "✓ $name server is ready!"
            return 0
        fi
        sleep 5
        count=$((count + 5))
        if [ $((count % 20)) -eq 0 ]; then
            log_msg "  Still waiting... ($count/$max_wait seconds)"
        fi
    done

    log_msg "ERROR: $name server failed to start within $max_wait seconds"
    log_msg "Check the server log at: $SERVER_LOG"
    return 1
}

stop_server() {
    local pid=$1
    local name=$2

    if [ ! -z "$pid" ] && kill -0 $pid 2>/dev/null; then
        log_msg "Stopping $name server (PID: $pid)..."

        # Try graceful shutdown
        kill $pid 2>/dev/null || true

        # Wait up to 10 seconds
        local count=0
        while kill -0 $pid 2>/dev/null && [ $count -lt 10 ]; do
            sleep 1
            count=$((count + 1))
        done

        # Force kill if still running
        if kill -0 $pid 2>/dev/null; then
            log_msg "  Force killing server..."
            kill -9 $pid 2>/dev/null || true
            sleep 2
        fi

        if kill -0 $pid 2>/dev/null; then
            log_msg "  WARNING: Server may still be running with PID $pid"
        else
            log_with_time "✓ $name server stopped"
        fi
    fi

    # Kill any orphaned processes
    pkill -9 -f "vllm serve.*--port ${SERVER_PORT}" 2>/dev/null || true
}

cleanup() {
    set +e  # Disable exit on error for cleanup
    log_msg ""
    log_msg "============================================================"
    log_msg "Cleaning up..."
    log_msg "============================================================"
    stop_server "$SERVER_PID" "$MODEL_DISPLAY_NAME"
}

trap cleanup EXIT

# ============================================================================
# Validation
# ============================================================================

log_msg "============================================================"
log_msg "PreciseWikiQA Evaluation (Evaluation Only)"
log_msg "============================================================"
log_msg "Tested Model:    $TESTED_MODEL"
log_msg "Evaluator Model: $MODEL_DISPLAY_NAME"
log_msg "Server Port:     $SERVER_PORT"
log_msg "GPU Memory:      ${GPU_MEMORY} ($(echo "$GPU_MEMORY * 95" | bc)% of 95 GB)"
log_msg "============================================================"
log_msg ""

# Check if generation file exists
if [ ! -f "$GENERATION_FILE" ]; then
    log_msg "ERROR: Generation file not found!"
    log_msg "Expected: $GENERATION_FILE"
    log_msg ""
    log_msg "Please run inference first to generate this file."
    exit 1
fi

GENERATION_COUNT=$(wc -l < "$GENERATION_FILE")
log_msg "✓ Found generation file with $GENERATION_COUNT samples"
log_msg ""

# ============================================================================
# Clear Old Evaluation Results
# ============================================================================

log_msg "Clearing old evaluation cache and results..."
rm -f "$EVAL_CACHE"
rm -f "$EVAL_RESULTS"
log_msg "✓ Cache cleared"
log_msg ""

# ============================================================================
# Prepare GPU
# ============================================================================

log_msg "============================================================"
log_msg "Preparing GPU"
log_msg "============================================================"

# Kill any existing servers on this port
log_msg "Checking for existing vLLM servers on port ${SERVER_PORT}..."
pkill -9 -f "vllm serve.*--port ${SERVER_PORT}" 2>/dev/null || true

# Clear GPU memory
log_msg "Clearing GPU memory..."
python3 -c "import torch; torch.cuda.empty_cache(); import gc; gc.collect()" 2>/dev/null || true
log_msg "Waiting for GPU memory to fully release..."
sleep 5

# Show GPU status
log_msg ""
log_msg "GPU Status:"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits | while read line; do
    log_msg "  GPU $line"
done
log_msg ""

# ============================================================================
# Start Evaluator Server
# ============================================================================

log_msg "============================================================"
log_msg "Starting Evaluator Server: $MODEL_DISPLAY_NAME"
log_msg "============================================================"

# Check if model path exists
if [ ! -d "$MODEL_PATH" ]; then
    log_msg "WARNING: Local model path not found: $MODEL_PATH"
    log_msg "Will attempt to download from HuggingFace: $MODEL_NAME"
    log_msg ""
    MODEL_PATH="$MODEL_NAME"
fi

log_msg "Model Path:   $MODEL_PATH"
log_msg "Server Port:  $SERVER_PORT"
log_msg "GPU Memory:   ${GPU_MEMORY}"
log_msg "Server Log:   $SERVER_LOG"
log_msg ""

# Start vLLM server
vllm serve "$MODEL_PATH" \
    --port $SERVER_PORT \
    --gpu-memory-utilization $GPU_MEMORY \
    --served-model-name "$MODEL_NAME" \
    > "$SERVER_LOG" 2>&1 &

SERVER_PID=$!
log_with_time "Server started with PID: $SERVER_PID"
log_msg ""

# Wait for server to be ready
if ! wait_for_server $SERVER_PORT "$MODEL_DISPLAY_NAME"; then
    log_with_time "Failed to start evaluator server"
    log_msg ""
    log_msg "Last 50 lines of server log:"
    tail -50 "$SERVER_LOG"
    exit 1
fi

log_msg ""

# ============================================================================
# Run Evaluation
# ============================================================================

log_msg "============================================================"
log_msg "Running Evaluation"
log_msg "============================================================"
log_msg "Samples:  $GENERATION_COUNT"
log_msg "Stage 1:  Abstention detection (~5-10 min)"
log_msg "Stage 2:  Hallucination detection (~5-10 min)"
log_msg "============================================================"
log_msg ""

log_with_time "START: Evaluation"

# Update Python code to use the selected evaluator
export EVALUATOR_MODEL_NAME="$MODEL_NAME"

python -m tasks.shortform.precise_wikiqa \
    --do_eval \
    --model "$TESTED_MODEL" \
    --wiki_src goodwiki \
    --mode dynamic \
    --inference_method vllm

EVAL_EXIT_CODE=$?

log_msg ""
if [ $EVAL_EXIT_CODE -eq 0 ]; then
    log_with_time "COMPLETE: Evaluation (exit code: 0)"
else
    log_with_time "FAILED: Evaluation (exit code: $EVAL_EXIT_CODE)"
fi

# ============================================================================
# Display Results
# ============================================================================

log_msg ""
log_msg "============================================================"
log_msg "Evaluation Complete!"
log_msg "============================================================"

if [ -f "$EVAL_RESULTS" ]; then
    log_msg "Results saved to: $EVAL_RESULTS"
    log_msg ""
    log_msg "Summary:"
    python3 -c "
import json
with open('$EVAL_RESULTS', 'r') as f:
    results = json.load(f)
    print(f\"  Total Samples:        {len(results.get('abstantion', []))}\")
    print(f\"  Refusal Rate:         {results['refusal_rate']:.1%}\")
    print(f\"  Hallucination Rate:   {results['halu_Rate']:.1%}\")
    print(f\"  Correct Rate:         {results['correct_rate']:.1%}\")
    print(f\"  Evaluator:            {results['evaluator_abstantion']}\")
" 2>/dev/null || log_msg "  (Could not parse results - check file manually)"
else
    log_msg "WARNING: Results file not created!"
    log_msg "Check the output above for errors."
fi

log_msg "============================================================"

exit $EVAL_EXIT_CODE
