#!/bin/bash
# vLLM Benchmark Suite Launcher

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="/home/syd/vllm-env"

# Activate vLLM environment
if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
else
    echo "Error: vLLM virtual environment not found at $VENV_DIR"
    echo "Please install vLLM first."
    exit 1
fi

# Run the benchmark runner
python3 "$SCRIPT_DIR/run_all_benchmarks.py" "$@"
