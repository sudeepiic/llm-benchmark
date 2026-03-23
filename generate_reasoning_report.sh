#!/bin/bash
# Generate reasoning benchmark HTML report

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="/home/syd/vllm-env"

# Activate vLLM environment
if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
else
    echo "❌ Error: vLLM virtual environment not found at $VENV_DIR"
    exit 1
fi

# Find latest detailed_io.json from reasoning benchmark
IO_FILE=${1:-""}

if [ -z "$IO_FILE" ]; then
    # Find most recent reasoning detailed_io.json that has content
    IO_FILE=$(find ./benchmark_results -name "detailed_io.json" -type f -size +0 2>/dev/null | head -1)
    if [ -z "$IO_FILE" ]; then
        echo "❌ Error: No valid detailed_io.json found (files are empty or missing)"
        echo "   Run reasoning benchmark first:"
        echo "   python3 test_05_reasoning.py --model MODEL --output reasoning.json"
        exit 1
    fi
    echo "✅ Using: $IO_FILE"
fi

# Verify file has content
if [ ! -s "$IO_FILE" ]; then
    echo "❌ Error: File is empty: $IO_FILE"
    echo "   Run reasoning benchmark again to generate valid data"
    exit 1
fi

MODEL=${2:-"Unknown Model"}
OUTPUT_FILE=${3:-"./benchmark_results/reasoning_report.html"}

echo "📊 Generating reasoning benchmark report..."
echo "   Input: $IO_FILE"
echo "   Model: $MODEL"
echo "   Output: $OUTPUT_FILE"

python3 "$SCRIPT_DIR/generate_reasoning_report.py" "$IO_FILE" "$MODEL" "$OUTPUT_FILE"

if [ -f "$OUTPUT_FILE" ]; then
    SIZE=$(ls -lh "$OUTPUT_FILE" | awk '{print $5}')
    echo ""
    echo "✅ Report generated: $OUTPUT_FILE ($SIZE)"
    echo "   Open in browser: firefox $OUTPUT_FILE"
else
    echo "❌ Failed to generate report"
    exit 1
fi
