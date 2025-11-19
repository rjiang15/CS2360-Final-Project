#!/bin/bash

# Standalone script to re-run evaluation without re-running inference
# This clears cached evaluation results and runs fresh evaluation with 70B AWQ model

set -e  # Exit on error

MODEL="meta-llama/Llama-3.1-8B-Instruct"
MODE="dynamic"
WIKI_SRC="goodwiki"

# Server configuration
LLAMA_70B_MODEL="hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4"
LLAMA_70B_PORT="http://0.0.0.0:8002"
LLAMA_70B_LOG="logs/llama_70b_awq_eval_server.log"
LLAMA_70B_PID=""

# Derived paths (use only last part of model path, matching Python behavior)
MODEL_NAME=$(echo $MODEL | awk -F'/' '{print $NF}')
OUTPUT_DIR="output/precise_wikiqa_${WIKI_SRC}_${MODE}/${MODEL_NAME}"

# Helper functions
log_msg() {
    echo "$1"
}

log_with_time() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

wait_for_server() {
    local port=$1
    local name=$2
    local max_wait=180  # seconds (3 minutes for large 70B model)
    local count=0

    log_msg "Waiting for $name server on port $port to be ready..."
    log_msg "  (This can take 2-3 minutes for the 70B model to load...)"

    while [ $count -lt $max_wait ]; do
        if curl -s ${port}/health > /dev/null 2>&1; then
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
    log_msg "Check the server log at: $LLAMA_70B_LOG"
    return 1
}

stop_server() {
    local pid=$1
    local name=$2

    if [ ! -z "$pid" ] && kill -0 $pid 2>/dev/null; then
        log_msg "Stopping $name server (PID: $pid)..."

        # Try graceful shutdown first
        kill $pid 2>/dev/null || true

        # Wait for graceful shutdown (max 10 seconds)
        local count=0
        while kill -0 $pid 2>/dev/null && [ $count -lt 10 ]; do
            sleep 1
            count=$((count + 1))
        done

        # Force kill if still running
        if kill -0 $pid 2>/dev/null; then
            log_msg "  Graceful shutdown timed out, force killing..."
            kill -9 $pid 2>/dev/null || true
            sleep 2
        fi

        # Verify it's stopped
        if kill -0 $pid 2>/dev/null; then
            log_msg "  WARNING: Server may still be running with PID $pid"
        else
            log_with_time "✓ $name server stopped"
        fi
    fi

    # Also kill any orphaned vllm processes serving this model
    pkill -9 -f "vllm serve.*Meta-Llama-3.1-70B-Instruct-AWQ-INT4" 2>/dev/null || true
}

cleanup() {
    set +e  # Disable exit on error for cleanup
    log_msg ""
    log_msg "============================================================"
    log_msg "Cleaning up..."
    log_msg "============================================================"
    stop_server "$LLAMA_70B_PID" "LLaMA-3.1-70B-AWQ"
}

trap cleanup EXIT

echo "============================================================"
echo "Re-running Evaluation for PreciseWikiQA"
echo "============================================================"
echo "Model: $MODEL"
echo "Evaluator: $LLAMA_70B_MODEL"
echo "Output Directory: $OUTPUT_DIR"
echo ""

# Check that generation.jsonl exists
if [ ! -f "$OUTPUT_DIR/generation.jsonl" ]; then
    echo "ERROR: generation.jsonl not found at $OUTPUT_DIR"
    echo "Please run inference first before evaluation."
    exit 1
fi

GENERATION_COUNT=$(wc -l < "$OUTPUT_DIR/generation.jsonl")
echo "Found $GENERATION_COUNT generations to evaluate"
echo ""

# Clear old evaluation cache files
echo "Clearing old evaluation cache files..."
rm -f "$OUTPUT_DIR/abstain_eval_raw.jsonl"
rm -f "$OUTPUT_DIR/eval_results.json"
echo "Cache cleared"
echo ""

# Start LLaMA-3.1-70B-AWQ server for evaluation
echo "============================================================"
echo "Starting LLaMA-3.1-70B-AWQ-INT4 Evaluation Server"
echo "============================================================"

# Kill any existing vLLM servers on port 8002 to prevent conflicts
log_msg "Checking for existing vLLM servers on port 8002..."
pkill -9 -f "vllm serve.*--port 8002" 2>/dev/null || true

# Force clear GPU memory from any previous runs (especially transformers models)
log_msg "Clearing GPU memory..."
python3 -c "import torch; torch.cuda.empty_cache(); import gc; gc.collect()" 2>/dev/null || true
log_msg "Waiting for GPU memory to fully release..."
sleep 5

log_msg "  GPU Memory: 90% (~85 GB for excellent KV cache)"
log_msg "  Server log: $LLAMA_70B_LOG"
vllm serve "$LLAMA_70B_MODEL" --port 8002 --gpu-memory-utilization 0.90 --served-model-name "hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4" > "$LLAMA_70B_LOG" 2>&1 &
LLAMA_70B_PID=$!
log_with_time "LLaMA 70B AWQ server started with PID: $LLAMA_70B_PID"

# Wait for server to be ready
if ! wait_for_server $LLAMA_70B_PORT "LLaMA-3.1-70B-AWQ"; then
    log_with_time "Failed to start LLaMA 70B AWQ server. Check logs at: $LLAMA_70B_LOG"
    exit 1
fi

# Run evaluation
echo ""
echo "============================================================"
echo "Running Evaluation"
echo "============================================================"
log_with_time "START: Evaluation ($GENERATION_COUNT generations)"

python -m tasks.shortform.precise_wikiqa \
    --do_eval \
    --model "$MODEL" \
    --wiki_src "$WIKI_SRC" \
    --mode "$MODE" \
    --inference_method vllm

EVAL_EXIT_CODE=$?

if [ $EVAL_EXIT_CODE -eq 0 ]; then
    log_with_time "COMPLETE: Evaluation (exit code: 0)"
else
    log_with_time "FAILED: Evaluation (exit code: $EVAL_EXIT_CODE)"
fi

echo ""
echo "============================================================"
echo "Evaluation Complete!"
echo "============================================================"
echo "Results saved to: $OUTPUT_DIR/eval_results.json"

exit $EVAL_EXIT_CODE
