# vLLM Benchmark Suite - Detailed I/O Feature Update

**Date:** March 19, 2026  
**Feature:** Comprehensive Input/Output Capture for Verification

---

## What's New

The benchmark suite now captures and displays **detailed input/output samples** for every test, allowing you to:

- ✅ **Verify response quality** - See actual LLM responses
- ✅ **Check correctness** - Validate answers are accurate
- ✅ **Debug issues** - Identify problematic prompts or responses
- ✅ **Review in HTML** - Beautiful formatted IO samples in reports

---

## Files Updated

### 1. `test_01_single_qa.py`
- Captures full input question and output response for each request
- Saves to `detailed_io.json` alongside benchmark results
- Includes tokens, latency, TTFT, TPOT per request

### 2. `test_02_concurrency_scaling.py`
- Captures sample IO (first 5) per concurrency level
- Prevents file bloat while providing representative samples
- Includes request ID, input, output tokens, latency

### 3. `run_all_benchmarks.py`
- HTML report generator now includes IO samples section
- Styled input/output boxes with syntax highlighting
- Shows up to 10 samples per test

---

## Output Files

After running a benchmark, you'll get:

```
benchmark_results/
└── 20260319_143022/
    ├── single_qa.json           # Performance metrics
    ├── detailed_io.json         # ⭐ NEW: Full IO samples
    ├── concurrency.json
    ├── report.html              # ⭐ UPDATED: With IO samples
    └── summary.txt
```

---

## Detailed IO Format

### Single Q&A Test

```json
{
  "model": "Qwen/Qwen2.5-7B-Instruct",
  "test_name": "Single Q&A Performance",
  "timestamp": "2026-03-19T02:56:27.348223",
  "total_requests": 5,
  "detailed_io": [
    {
      "request_id": 1,
      "input": "What is the capital of France?",
      "output": "The capital of France is Paris.",
      "input_tokens": 36,
      "output_tokens": 8,
      "latency_ms": 671.71,
      "ttft_ms": 671.71,
      "tpot_ms": 83.96
    },
    {
      "request_id": 2,
      "input": "Explain quantum entanglement in simple terms.",
      "output": "Quantum entanglement is a phenomenon...",
      "input_tokens": 39,
      "output_tokens": 100,
      "latency_ms": 1230.75,
      "ttft_ms": 1230.75,
      "tpot_ms": 12.31
    }
  ]
}
```

---

## HTML Report Example

The HTML report now includes sections like:

```
┌─────────────────────────────────────────────────────┐
│ 📝 Sample Input/Output - Single Q&A Performance    │
├─────────────────────────────────────────────────────┤
│ Request #1                        Latency: 671.71ms│
│                                                     │
│ 📤 Input:                                           │
│ What is the capital of France?                     │
│                                                     │
│ 📤 Output:                                          │
│ The capital of France is Paris.                    │
└─────────────────────────────────────────────────────┘
```

---

## Usage Examples

### Run Single Test with IO Capture

```bash
cd /home/syd/vllm-benchmarks
source /home/syd/vllm-env/bin/activate

# Run single QA test
python3 test_01_single_qa.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --requests 20 \
    --output ./results/single_qa.json

# Check detailed IO
cat ./results/detailed_io.json
```

### Run Full Suite with IO

```bash
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct --quick

# Open HTML report with IO samples
firefox ./benchmark_results/*/report.html
```

---

## IO Capture by Test Type

| Test | IO Captured | Sample Limit |
|------|-------------|--------------|
| **Single Q&A** | Full input + output | All requests |
| **Concurrency Scaling** | Input + output tokens | 5 per concurrency level |
| **Context vs Concurrency** | Input + output tokens | 5 per config |
| **Multi-turn** | Conversation turns | 5 per config |
| **Reasoning** | Full Q&A + correctness | All requests |

---

## Benefits

### 1. Quality Verification
- See actual model responses
- Verify answer accuracy
- Check for hallucinations

### 2. Performance Analysis
- Correlate response length with latency
- Identify slow queries
- Understand TPOT variations

### 3. Debugging
- Find problematic prompts
- Identify error patterns
- Test edge cases

### 4. Reporting
- Share concrete examples
- Demonstrate model capabilities
- Document behavior

---

## Example: Verify Response Quality

```bash
# Run benchmark
python3 test_01_single_qa.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --requests 10 \
    --output /tmp/results.json

# Check IO
python3 -c "
import json
with open('/tmp/detailed_io.json') as f:
    data = json.load(f)
    for io in data['detailed_io']:
        print(f\"Q: {io['input']}\")
        print(f\"A: {io['output'][:200]}...\")
        print()
"
```

---

## Storage Considerations

Detailed IO files can grow large:

| Requests | Avg Response | IO File Size |
|----------|--------------|--------------|
| 10 | 100 tokens | ~5 KB |
| 50 | 100 tokens | ~25 KB |
| 100 | 100 tokens | ~50 KB |
| 500 | 100 tokens | ~250 KB |

**Recommendations:**
- Use `--quick` mode for routine tests
- Save full IO only for final benchmarks
- Compress old results: `gzip detailed_io.json`

---

## Future Enhancements

Potential additions:
- [ ] Export IO samples to CSV
- [ ] Add response quality scoring
- [ ] Compare responses across models
- [ ] Highlight differences in multi-model tests
- [ ] Add search/filter in HTML report

---

**Status:** ✅ Implemented and tested  
**Version:** 1.0  
**Compatible with:** vLLM 0.17.1+
