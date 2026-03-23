#!/bin/bash
# Generate master HTML report from all benchmark results

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="/home/syd/vllm-env"
RESULTS_DIR="${SCRIPT_DIR}/benchmark_results"

# Activate vLLM environment
if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
else
    echo "Error: vLLM virtual environment not found at $VENV_DIR"
    exit 1
fi

# Default model name
MODEL=${1:-"Unknown Model"}

echo "Generating master benchmark report..."
echo "Results directory: $RESULTS_DIR"
echo "Model: $MODEL"

python3 "$SCRIPT_DIR/generate_master_report.py" \
    "$RESULTS_DIR" \
    "$MODEL" \
    "$RESULTS_DIR/master_report.html"

echo ""
echo "✅ Master report generated!"
echo "Open in browser: $RESULTS_DIR/master_report.html"
