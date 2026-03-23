#!/bin/bash
# Generate ALL benchmark HTML reports with one command

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="/home/syd/vllm-env"
RESULTS_DIR="${SCRIPT_DIR}/benchmark_results"

# Activate vLLM environment
if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
else
    echo "❌ Error: vLLM virtual environment not found at $VENV_DIR"
    exit 1
fi

# Default model name
MODEL=${1:-"Unknown Model"}

echo "╔══════════════════════════════════════════════════════════╗"
echo "║     vLLM Benchmark Suite - Generate All Reports         ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Model: $MODEL"
echo "Results directory: $RESULTS_DIR"
echo ""

# Check if results directory exists
if [ ! -d "$RESULTS_DIR" ]; then
    echo "❌ Error: Results directory not found: $RESULTS_DIR"
    echo "   Run benchmarks first: ./run_benchmarks.sh"
    exit 1
fi

# Count result directories
RESULT_COUNT=$(find "$RESULTS_DIR" -maxdepth 1 -type d -name "results_*" | wc -l)
echo "📊 Found $RESULT_COUNT benchmark run(s)"
echo ""

# Generate Master Report
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📈 Generating Master Report..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python3 "$SCRIPT_DIR/generate_master_report.py" \
    "$RESULTS_DIR" \
    "$MODEL" \
    "$RESULTS_DIR/master_report.html"

if [ -f "$RESULTS_DIR/master_report.html" ]; then
    SIZE=$(ls -lh "$RESULTS_DIR/master_report.html" | awk '{print $5}')
    echo "✅ Master Report: $RESULTS_DIR/master_report.html ($SIZE)"
else
    echo "❌ Failed to generate master report"
fi
echo ""

# Generate Unified Report
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🧩 Generating Unified Report..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python3 "$SCRIPT_DIR/generate_unified_report.py" \
    "$RESULTS_DIR" \
    "$RESULTS_DIR/unified_report.html"

if [ -f "$RESULTS_DIR/unified_report.html" ]; then
    SIZE=$(ls -lh "$RESULTS_DIR/unified_report.html" | awk '{print $5}')
    echo "✅ Unified Report: $RESULTS_DIR/unified_report.html ($SIZE)"
else
    echo "❌ Failed to generate unified report"
fi
echo ""

# Generate Reasoning Report (if reasoning data exists)
REASONING_IO=$(find "$RESULTS_DIR" -name "detailed_io.json" -type f 2>/dev/null | grep -i reasoning | head -1)

if [ -z "$REASONING_IO" ]; then
    # Try to find any detailed_io.json that might contain reasoning data
    REASONING_IO=$(find "$RESULTS_DIR" -name "detailed_io.json" -type f 2>/dev/null | head -1)
fi

if [ -n "$REASONING_IO" ] && [ -f "$REASONING_IO" ]; then
    # Verify JSON is valid
    if python3 -m json.tool "$REASONING_IO" > /dev/null 2>&1; then
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "🧠 Generating Reasoning Report..."
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        python3 "$SCRIPT_DIR/generate_reasoning_report.py" \
            "$REASONING_IO" \
            "$MODEL" \
            "$RESULTS_DIR/reasoning_report.html"
        
        if [ -f "$RESULTS_DIR/reasoning_report.html" ]; then
            SIZE=$(ls -lh "$RESULTS_DIR/reasoning_report.html" | awk '{print $5}')
            echo "✅ Reasoning Report: $RESULTS_DIR/reasoning_report.html ($SIZE)"
        else
            echo "❌ Failed to generate reasoning report"
        fi
    else
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "⚠️  Reasoning data file is corrupted: $REASONING_IO"
        echo "   Run reasoning benchmark again: python3 test_05_reasoning.py"
    fi
else
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "⚠️  No reasoning benchmark data found"
    echo "   Run: python3 test_05_reasoning.py --model $MODEL"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
fi
echo ""

# List individual reports
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📁 Individual Run Reports:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
INDIVIDUAL_REPORTS=$(find "$RESULTS_DIR" -path "*/results_*/report.html" -type f 2>/dev/null | sort)

if [ -n "$INDIVIDUAL_REPORTS" ]; then
    echo "$INDIVIDUAL_REPORTS" | while read -r report; do
        SIZE=$(ls -lh "$report" | awk '{print $5}')
        DIR=$(dirname "$report")
        echo "  ✅ $(basename $DIR)/report.html ($SIZE)"
    done
else
    echo "  No individual reports found"
    echo "  Run: ./run_benchmarks.sh --model $MODEL"
fi
echo ""

# Summary
echo "╔══════════════════════════════════════════════════════════╗"
echo "║                    ✅ Complete!                          ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "📊 Generated Reports:"
echo "   ├─ Master Report:       $RESULTS_DIR/master_report.html"
echo "   ├─ Unified Report:      $RESULTS_DIR/unified_report.html"
if [ -f "$RESULTS_DIR/reasoning_report.html" ]; then
    echo "   ├─ Reasoning Report:    $RESULTS_DIR/reasoning_report.html"
fi
echo "   └─ Individual Reports:  $RESULTS_DIR/results_*/report.html"
echo ""
echo "🌐 Open in browser:"
echo "   firefox $RESULTS_DIR/master_report.html"
echo "   firefox $RESULTS_DIR/unified_report.html"
echo "   firefox $RESULTS_DIR/reasoning_report.html"
echo ""
echo "📖 Documentation: $SCRIPT_DIR/HTML_REPORTS_GUIDE.md"
echo ""
