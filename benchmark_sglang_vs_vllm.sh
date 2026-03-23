#!/bin/bash
# Benchmark Comparison: vLLM vs SGLang

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_VENV="/home/syd/vllm-env"
SGLANG_VENV="/home/syd/sglang-env"
RESULTS_DIR="$SCRIPT_DIR/sglang_vs_vllm_results"

MODEL=${1:-"Qwen/Qwen2.5-14B-Instruct"}

mkdir -p $RESULTS_DIR

echo "╔══════════════════════════════════════════════════════════╗"
echo "║     vLLM vs SGLang - Head-to-Head Benchmark             ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Model: $MODEL"
echo "Results: $RESULTS_DIR"
echo ""

# Function to run benchmark with specific server
run_benchmark() {
    local name=$1
    local output_prefix=$2
    
    echo "📊 Running benchmark suite..."
    cd $SCRIPT_DIR/vllm-benchmarks
    
    # Run quick benchmark
    source $VLLM_VENV/bin/activate
    python3 test_01_single_qa.py \
        --model $MODEL \
        --requests 30 \
        --output ${RESULTS_DIR}/${output_prefix}_single_qa.json 2>&1 | tail -15
    
    # Run reasoning benchmark
    python3 test_05_reasoning.py \
        --model $MODEL \
        --iterations 2 \
        --output ${RESULTS_DIR}/${output_prefix}_reasoning.json 2>&1 | tail -15
}

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 1: Start vLLM Server"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "In a NEW terminal, run:"
echo "  cd /home/syd"
echo "  source vllm-env/bin/activate"
echo "  python3 -m vllm.entrypoints.openai.api_server --model $MODEL --port 8000"
echo ""
echo "Then press ENTER here when vLLM is ready..."
read -p ""

echo ""
echo "📊 Benchmarking vLLM..."
run_benchmark "vLLM" "vllm"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 2: Switch to SGLang Server"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Stop vLLM (Ctrl+C in other terminal), then run:"
echo "  cd /home/syd"
echo "  source sglang-env/bin/activate"
echo "  python3 -m sglang.launch_server --model $MODEL --port 8000"
echo ""
echo "Press ENTER when SGLang is ready..."
read -p ""

echo ""
echo "📊 Benchmarking SGLang..."
run_benchmark "SGLang" "sglang"

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║                  ✅ Benchmark Complete!                  ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Results saved to: $RESULTS_DIR/"
echo ""
echo "To compare results:"
echo "  cat ${RESULTS_DIR}/vllm_single_qa.json | python3 -m json.tool | grep -E 'output_tps|latency_median'"
echo "  cat ${RESULTS_DIR}/sglang_single_qa.json | python3 -m json.tool | grep -E 'output_tps|latency_median'"
echo ""
