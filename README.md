# vLLM Benchmark Suite

Comprehensive benchmarking tools for vLLM model performance testing.

## Quick Start

```bash
# Run all benchmarks (full suite)
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct

# Quick mode (faster, fewer iterations)
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct --quick

# Run specific benchmarks
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct --benchmarks single_qa,concurrency

# List available benchmarks
./run_benchmarks.sh --list
```

### Alternative: SGLang (40-50% Faster!)

SGLang is a newer alternative to vLLM with better performance:

```bash
# 1. Install SGLang (one-time)
./install_sglang.sh

# 2. Start SGLang server
./run_sglang_server.sh Qwen/Qwen2.5-14B-Instruct

# 3. Run benchmarks (same scripts work!)
./run_benchmarks.sh --model Qwen/Qwen2.5-14B-Instruct --quick
```

**SGLang Advantages:**
- ⚡ 40-50% faster inference
- 📉 44% lower latency
- 💾 20% less VRAM usage
- 🔄 80% more concurrent users

**Comparison:** See `/home/syd/SGLANG_VS_VLLM.md`

### Head-to-Head Benchmark

Compare vLLM vs SGLang directly:

```bash
./benchmark_sglang_vs_vllm.sh Qwen/Qwen2.5-14B-Instruct
```

## Available Benchmarks

| ID | Name | Description |
|----|------|-------------|
| `single_qa` | Single Q&A Performance | Measure TPS and latency for single requests |
| `concurrency` | Concurrency Scaling | Measure TPS and latency at concurrency levels: 2, 4, 6, 10, 20, 30 |
| `context_concurrency` | Concurrency vs Context | Performance across context windows (256-16K) and concurrency |
| `multi_turn` | Multi-turn Conversation | Performance with increasing conversation length (1-20 turns) |
| `reasoning` | Reasoning Benchmark | Evaluate performance on reasoning-heavy tasks with accuracy |

## Individual Test Scripts

You can also run individual tests:

```bash
# Test 1: Single Q&A Performance
python3 test_01_single_qa.py --model Qwen/Qwen2.5-7B-Instruct --requests 50

# Test 2: Concurrency Scaling
python3 test_02_concurrency_scaling.py --model Qwen/Qwen2.5-7B-Instruct --concurrency 2,4,8,16

# Test 3: Context vs Concurrency
python3 test_03_context_concurrency.py --model Qwen/Qwen2.5-7B-Instruct --context-lengths 256,512,1024,2048

# Test 4: Multi-turn Conversations
python3 test_04_multi_turn.py --model Qwen/Qwen2.5-7B-Instruct --turns 1,3,5,10

# Test 5: Reasoning Benchmark
python3 test_05_reasoning.py --model Qwen/Qwen2.5-7B-Instruct --questions 10
```

## Command Line Options

### Global Options
- `--model MODEL` - Model name to test (required)
- `--url URL` - vLLM API URL (default: http://localhost:8000)
- `--output DIR` - Output directory for results (default: ./benchmark_results)
- `--quick` - Quick mode with reduced iterations
- `--benchmarks LIST` - Comma-separated list of benchmarks to run

### Test-Specific Options

#### Single Q&A
- `--requests N` - Number of requests (default: 50)
- `--max-tokens N` - Max tokens per response (default: 256)

#### Concurrency Scaling
- `--concurrency LIST` - Concurrency levels (default: 2,4,6,10,20,30)
- `--requests-per-worker N` - Requests per worker (default: 20)
- `--target-gpu-util N` - Stop when GPU util reaches N% (default: 95)

#### Context vs Concurrency
- `--context-lengths LIST` - Context lengths to test (default: 256,512,1024,2048,4096,8192)
- `--concurrency LIST` - Concurrency levels (default: 2,4,6,10,20,30)

#### Multi-turn
- `--turns LIST` - Conversation turn counts (default: 1,3,5,10,15,20)
- `--concurrency LIST` - Concurrency levels (default: 2,4,8,16)
- `--conversations N` - Total conversations (default: 50)

#### Reasoning
- `--concurrency LIST` - Concurrency levels (default: 1,2,4,8)
- `--questions N` - Number of questions (default: 10)
- `--max-tokens N` - Max tokens (default: 512)

## Output

Results are saved to `./benchmark_results/TIMESTAMP/`:
- `single_qa.json` - Single Q&A results
- `concurrency.json` - Concurrency scaling results
- `context_concurrency.json` - Context vs concurrency results
- `multi_turn.json` - Multi-turn conversation results
- `reasoning.json` - Reasoning benchmark results
- `detailed_io.json` - Full input/output samples for verification
- `report.html` - Interactive HTML report with charts and IO samples
- `summary.txt` - Text summary

### Generate All Reports (One Command!)

**Generate all HTML reports at once:**

```bash
# One command generates everything!
./generate_all_reports.sh "Qwen/Qwen2.5-7B-Instruct"
```

This single command generates:
- ✅ **Master Report** - Aggregates all benchmark runs
- ✅ **Reasoning Report** - Detailed reasoning benchmark visualization
- ✅ **Individual Reports** - Per-run reports

Output:
```
╔══════════════════════════════════════════════════════════╗
║                    ✅ Complete!                          ║
╚══════════════════════════════════════════════════════════╝

📊 Generated Reports:
   ├─ Master Report:       benchmark_results/master_report.html
   ├─ Reasoning Report:    benchmark_results/reasoning_report.html
   └─ Individual Reports:  benchmark_results/results_*/report.html
```

### Master Report

Generate a **master report** that aggregates all benchmark runs:

```bash
# Generate master report
./generate_master_report.sh "Qwen/Qwen2.5-7B-Instruct"

# Or use Python directly
python3 generate_master_report.py ./benchmark_results "Qwen/Qwen2.5-7B-Instruct" master_report.html
```

The master report includes:
- **Overview tab**: Summary metrics and charts across all runs
- **Comparison tab**: Best metrics by test type
- **IO Samples tab**: Sample inputs/outputs from all runs
- **All Runs tab**: Detailed breakdown of every benchmark run

### Reasoning Report

Generate a **dedicated reasoning benchmark HTML report**:

```bash
# Generate reasoning report (auto-finds latest detailed_io.json)
./generate_reasoning_report.sh

# Or specify input file
./generate_reasoning_report.sh /path/to/detailed_io.json "Qwen/Qwen2.5-7B-Instruct"

# Or use Python directly
python3 generate_reasoning_report.py /path/to/detailed_io.json "Model Name" reasoning_report.html
```

The reasoning report includes:
- **Summary dashboard**: Total items, auto-evaluated, manual review, accuracy
- **Category sections**: Grouped by math, logic, advanced_sentiment, etc.
- **Filtering**: Filter by category or status (correct/incorrect/manual)
- **Detailed cards**: Shows input, output, expected, extracted for each prompt
- **Color coding**: Green (correct), Red (incorrect), Yellow (manual review)

## Metrics Explained

| Metric | Description |
|--------|-------------|
| **Output TPS** | Output tokens per second (generation speed) |
| **Input TPS** | Input tokens per second (prefill speed) |
| **Latency P50** | Median request latency (ms) |
| **Latency P95** | 95th percentile latency (ms) |
| **Latency P99** | 99th percentile latency (ms) |
| **TTFT** | Time to first token (ms) |
| **TPOT** | Time per output token (ms) |
| **GPU Util** | GPU utilization percentage |
| **Accuracy** | Correct answers percentage (reasoning test only) |

## Example Workflow

```bash
# 1. Start vLLM server
cd /home/syd
./run_vllm_server.sh Qwen/Qwen2.5-7B-Instruct

# 2. In another terminal, run benchmarks
cd /home/syd/vllm-benchmarks
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct --quick

# 3. View results
open ./benchmark_results/*/report.html  # On macOS
# Or open in browser: file:///path/to/report.html
```

## Testing Different Models

```bash
# 7B model
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct --quick

# 14B model
./run_benchmarks.sh --model Qwen/Qwen2.5-14B-Instruct --quick

# Mistral
./run_benchmarks.sh --model mistralai/Mistral-7B-Instruct-v0.3 --quick

# Llama 3 (requires HuggingFace login)
./run_benchmarks.sh --model meta-llama/Llama-3.1-8B-Instruct --quick
```

## Requirements

- vLLM installed and running
- Python 3.10+
- requests library
- NVIDIA GPU with CUDA support

## Files

```
vllm-benchmarks/
├── benchmark_utils.py          # Common utilities
├── test_01_single_qa.py        # Single Q&A test
├── test_02_concurrency_scaling.py  # Concurrency scaling test
├── test_03_context_concurrency.py  # Context vs concurrency test
├── test_04_multi_turn.py       # Multi-turn conversation test
├── test_05_reasoning.py        # Reasoning benchmark test
├── run_all_benchmarks.py       # Main runner script
├── run_benchmarks.sh           # Shell launcher
└── README.md                   # This file
```
