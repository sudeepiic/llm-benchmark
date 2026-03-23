# vLLM Benchmark Suite - Quick Reference

**One Command for Everything:**
```bash
./generate_all_reports.sh "Qwen/Qwen2.5-7B-Instruct"
```

---

## Complete Workflow

### 1. Start vLLM Server
```bash
cd /home/syd
./run_vllm_server.sh Qwen/Qwen2.5-7B-Instruct
```

### 2. Run Benchmarks
```bash
cd /home/syd/vllm-benchmarks

# Quick test (fast)
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct --quick

# Full suite (comprehensive)
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct

# Specific test
python3 test_01_single_qa.py --model Qwen/Qwen2.5-7B-Instruct --requests 50
```

### 3. Generate All Reports
```bash
./generate_all_reports.sh "Qwen/Qwen2.5-7B-Instruct"
```

### 4. View Reports
```bash
firefox ./benchmark_results/master_report.html
firefox ./benchmark_results/reasoning_report.html
firefox ./benchmark_results/results_*/report.html
```

---

## Individual Tests

| Test | Command |
|------|---------|
| **Single Q&A** | `python3 test_01_single_qa.py --model MODEL --requests 50` |
| **Concurrency** | `python3 test_02_concurrency_scaling.py --model MODEL` |
| **Context × Concurrency** | `python3 test_03_context_concurrency.py --model MODEL` |
| **Multi-turn** | `python3 test_04_multi_turn.py --model MODEL` |
| **Reasoning** | `python3 test_05_reasoning.py --model MODEL --iterations 3` |

---

## Report Generation

| Report | Command |
|--------|---------|
| **All Reports** | `./generate_all_reports.sh "MODEL"` |
| **Master Only** | `./generate_master_report.sh "MODEL"` |
| **Reasoning Only** | `./generate_reasoning_report.sh` |

---

## Common Options

```bash
--model MODEL          # Model name (required)
--url URL              # vLLM API URL (default: http://localhost:8000)
--output FILE          # Output JSON file
--quick                # Quick mode (fewer iterations)
--requests N           # Number of requests (single_qa)
--concurrency LIST     # Concurrency levels (e.g., "2,4,8")
--iterations N         # Iterations per prompt (reasoning)
--max-tokens N         # Max tokens per response
```

---

## Output Files

```
benchmark_results/
├── master_report.html          ← All runs aggregated
├── reasoning_report.html       ← Reasoning benchmark details
├── results_20260319_031247/   ← Individual run
│   ├── single_qa.json
│   ├── detailed_io.json
│   └── report.html
└── ...
```

---

## Key Metrics

| Metric | Description | Good Value |
|--------|-------------|------------|
| **Output TPS** | Tokens generated/sec | Higher (>50) |
| **Input TPS** | Tokens processed/sec | Higher (>100) |
| **Latency P50** | Median latency (ms) | Lower (<1000) |
| **Accuracy** | Correct answers (%) | Higher (>80%) |
| **GPU Util** | GPU utilization (%) | 70-95% |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Server not responding | `./run_vllm_server.sh MODEL` |
| No benchmark data | `./run_benchmarks.sh --model MODEL` |
| Empty reports | Re-run benchmarks, check JSON files |
| OOM error | Reduce `--max-model-len` or `--gpu-memory-utilization` |

---

## File Locations

| File | Path |
|------|------|
| vLLM venv | `/home/syd/vllm-env/` |
| Benchmarks | `/home/syd/vllm-benchmarks/` |
| Results | `/home/syd/vllm-benchmarks/benchmark_results/` |
| Server script | `/home/syd/run_vllm_server.sh` |

---

## Quick Test (5 minutes)

```bash
# 1. Start server
./run_vllm_server.sh Qwen/Qwen2.5-7B-Instruct

# 2. Wait 60 seconds for server to start
curl http://localhost:8000/health

# 3. Run quick benchmarks
cd /home/syd/vllm-benchmarks
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct --quick

# 4. Generate reports
./generate_all_reports.sh "Qwen/Qwen2.5-7B-Instruct"

# 5. Open reports
firefox ./benchmark_results/master_report.html
```

---

**Full Documentation:**
- `README.md` - Benchmark suite guide
- `HTML_REPORTS_GUIDE.md` - Reports documentation
- `VLLM_COMPLETE_GUIDE.md` - Complete vLLM setup
