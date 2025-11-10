#!/bin/bash

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

set -e  # Exit on error

echo "========================================="
echo "PreciseWikiQA Evaluation with Local vLLM"
echo "========================================="

# Get the directory of this script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_ROOT"

# Model paths
LLAMA_MODEL="models/meta-llama--Llama-3.1-8B-Instruct"
QWEN_MODEL="models/Qwen--Qwen3-32B"

# Ports
LLAMA_PORT=8001
QWEN_PORT=8002

# Log files
LLAMA_LOG="logs/llama_8b_server.log"
QWEN_LOG="logs/qwen_32b_server.log"

# Create logs directory
mkdir -p logs

# Function to check if port is in use
check_port() {
    local port=$1
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1 ; then
        return 0  # Port is in use
    else
        return 1  # Port is free
    fi
}

# Function to wait for server to be ready
wait_for_server() {
    local port=$1
    local model_name=$2
    local max_attempts=60
    local attempt=0

    echo "Waiting for $model_name server on port $port to be ready..."

    while [ $attempt -lt $max_attempts ]; do
        if curl -s http://0.0.0.0:$port/v1/models > /dev/null 2>&1; then
            echo "✓ $model_name server is ready!"
            return 0
        fi

        attempt=$((attempt + 1))
        if [ $((attempt % 10)) -eq 0 ]; then
            echo "  Still waiting... ($attempt/$max_attempts)"
        fi
        sleep 2
    done

    echo "✗ ERROR: $model_name server failed to start within timeout"
    return 1
}

# Function to cleanup servers on exit
cleanup() {
    echo ""
    echo "========================================="
    echo "Cleaning up servers..."
    echo "========================================="

    if [ ! -z "$LLAMA_PID" ] && kill -0 $LLAMA_PID 2>/dev/null; then
        echo "Stopping LLaMA-3.1-8B server (PID: $LLAMA_PID)..."
        kill $LLAMA_PID
    fi

    if [ ! -z "$QWEN_PID" ] && kill -0 $QWEN_PID 2>/dev/null; then
        echo "Stopping Qwen3-32B server (PID: $QWEN_PID)..."
        kill $QWEN_PID
    fi

    # Wait a moment for processes to terminate
    sleep 2

    # Force kill if still running
    if [ ! -z "$LLAMA_PID" ] && kill -0 $LLAMA_PID 2>/dev/null; then
        echo "Force stopping LLaMA server..."
        kill -9 $LLAMA_PID 2>/dev/null || true
    fi

    if [ ! -z "$QWEN_PID" ] && kill -0 $QWEN_PID 2>/dev/null; then
        echo "Force stopping Qwen server..."
        kill -9 $QWEN_PID 2>/dev/null || true
    fi

    echo "Cleanup complete!"
}

# Set trap to cleanup on script exit
trap cleanup EXIT INT TERM

# Check if ports are already in use
echo "Checking ports..."
if check_port $LLAMA_PORT; then
    echo "✗ ERROR: Port $LLAMA_PORT is already in use!"
    echo "  Please stop the existing service or change the port."
    exit 1
fi

if check_port $QWEN_PORT; then
    echo "✗ ERROR: Port $QWEN_PORT is already in use!"
    echo "  Please stop the existing service or change the port."
    exit 1
fi

echo "✓ Ports are available"
echo ""

# Start LLaMA-3.1-8B server
echo "========================================="
echo "Starting LLaMA-3.1-8B server..."
echo "========================================="
echo "Model: $LLAMA_MODEL"
echo "Port: $LLAMA_PORT"
echo "GPU Memory: 35% (smaller 8B model)"
echo "Log: $LLAMA_LOG"
echo ""

vllm serve "$LLAMA_MODEL" --port $LLAMA_PORT --gpu-memory-utilization 0.35 > "$LLAMA_LOG" 2>&1 &
LLAMA_PID=$!
echo "LLaMA server started with PID: $LLAMA_PID"

# Start Qwen3-32B server
echo ""
echo "========================================="
echo "Starting Qwen3-32B server..."
echo "========================================="
echo "Model: $QWEN_MODEL"
echo "Port: $QWEN_PORT"
echo "GPU Memory: 50% (larger 32B model)"
echo "Log: $QWEN_LOG"
echo ""

vllm serve "$QWEN_MODEL" --port $QWEN_PORT --gpu-memory-utilization 0.50 > "$QWEN_LOG" 2>&1 &
QWEN_PID=$!
echo "Qwen server started with PID: $QWEN_PID"

echo ""
echo "========================================="
echo "Waiting for servers to initialize..."
echo "========================================="
echo "This may take several minutes..."
echo "You can monitor logs with:"
echo "  tail -f $LLAMA_LOG"
echo "  tail -f $QWEN_LOG"
echo ""

# Wait for both servers to be ready
if ! wait_for_server $LLAMA_PORT "LLaMA-3.1-8B"; then
    echo "Failed to start LLaMA server. Check logs at: $LLAMA_LOG"
    exit 1
fi

if ! wait_for_server $QWEN_PORT "Qwen3-32B"; then
    echo "Failed to start Qwen server. Check logs at: $QWEN_LOG"
    exit 1
fi

echo ""
echo "========================================="
echo "Both servers are ready!"
echo "========================================="
echo ""
echo "Running PreciseWikiQA evaluation..."
echo ""

# Run the evaluation
bash scripts/task1_precisewikiqa.sh

echo ""
echo "========================================="
echo "Evaluation complete!"
echo "========================================="
echo ""
echo "Servers will be stopped automatically..."
