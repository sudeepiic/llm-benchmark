# vLLM Master Report Feature

**Date:** March 19, 2026  
**Feature:** Aggregated HTML report across all benchmark runs

---

## Overview

The **Master Report** (`generate_master_report.py`) creates a comprehensive HTML report that aggregates data from **all benchmark runs**, allowing you to:

- ✅ Compare performance across multiple test runs
- ✅ Track improvements over time
- ✅ Identify best configurations
- ✅ View all IO samples in one place
- ✅ See trends across different test types

---

## Files Added

| File | Purpose |
|------|---------|
| `generate_master_report.py` | Python script to generate master report |
| `generate_master_report.sh` | Shell wrapper for easy execution |

---

## Usage

### Quick Start

```bash
cd /home/syd/vllm-benchmarks

# Generate master report
./generate_master_report.sh "Qwen/Qwen2.5-7B-Instruct"
```

### Python Direct Usage

```bash
python3 generate_master_report.py <base_dir> [model_name] [output_file]

# Example
python3 generate_master_report.py ./benchmark_results "Qwen/Qwen2.5-7B-Instruct" master_report.html
```

---

## Master Report Features

### 1. Summary Dashboard

Shows aggregate metrics at a glance:
- Total benchmark runs
- Total tests executed
- Best output TPS achieved
- Best latency achieved
- Maximum GPU utilization

### 2. Overview Tab

**Interactive Charts:**
- **TPS Chart**: Bar chart comparing output/input TPS across all runs
- **Latency Chart**: Line chart showing latency trends

### 3. Comparison Tab

**Test Comparison Table:**
| Test Name | Runs | Best TPS | Best Latency | Best GPU | Avg Tokens |
|-----------|------|----------|--------------|----------|------------|
| Single Q&A | 5 | 140.2 | 890.5 | 87% | 215 |
| Concurrency | 3 | 95.8 | 1250.3 | 92% | 180 |

- Highlights best performing test in green
- Sorts by output TPS (descending)

### 4. IO Samples Tab

Displays up to **20 representative samples** from all runs:

```
┌────────────────────────────────────────────────┐
│ Run 20260319_031247 | Request #1  Latency: 257ms│
├────────────────────────────────────────────────┤
│ 📤 Input:                                      │
│ What is the capital of France?                │
│                                                │
│ 📤 Output:                                     │
│ The capital of France is Paris.               │
└────────────────────────────────────────────────┘
```

### 5. All Runs Tab

Detailed breakdown of every benchmark run:

```
📁 20260319_031247  [5 tests] [50 IO samples]
┌──────────────┬─────────┬─────────┬──────────┬─────────┐
│ Test         │ Concur  │ Out TPS │ Latency  │ GPU %   │
├──────────────┼─────────┼─────────┼──────────┼─────────┤
│ Single Q&A   │ 1       │ 140.2   │ 890.5    │ 87%     │
│ Concurrency  │ 4       │ 95.8    │ 1250.3   │ 92%     │
└──────────────┴─────────┴─────────┴──────────┴─────────┘
```

---

## How It Works

1. **Scans** `benchmark_results/` for all `results_*` directories
2. **Loads** all JSON benchmark files from each run
3. **Loads** `detailed_io.json` from each run (if exists)
4. **Aggregates** metrics by test name
5. **Generates** interactive HTML with:
   - Summary statistics
   - Chart.js visualizations
   - Tabbed navigation
   - IO samples grid
   - Detailed run breakdowns

---

## Example Workflow

```bash
# Run multiple benchmarks over time
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct --quick
./run_benchmarks.sh --model Qwen/Qwen2.5-14B-Instruct --quick
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct --benchmarks concurrency

# Generate master report
./generate_master_report.sh "Qwen Family"

# Open in browser
firefox ./benchmark_results/master_report.html
```

---

## Output Structure

```
benchmark_results/
├── results_20260319_031247/
│   ├── single_qa.json
│   ├── detailed_io.json
│   └── report.html
├── results_20260319_031530/
│   ├── single_qa.json
│   ├── concurrency.json
│   ├── detailed_io.json
│   └── report.html
└── master_report.html  ← Aggregates ALL runs above
```

---

## Technical Details

### Data Aggregation

```python
# Groups results by test name
tests_by_name = {
    "Single Q&A Performance": [result1, result2, ...],
    "Concurrency Scaling": [result3, result4, ...]
}

# Collects IO samples (limited per run)
all_io_samples = [io1, io2, ...]  # Up to 5 per run
```

### Best Metrics Calculation

```python
best_output_tps = max(r.get("output_tps", 0) for r in all_results)
best_latency = min(r.get("latency_median_ms", inf) for r in all_results)
best_gpu_util = max(r.get("gpu_utilization", 0) for r in all_results)
```

### HTML Features

- **Responsive design**: Works on desktop and mobile
- **Tabbed navigation**: Easy switching between views
- **Chart.js**: Interactive charts with tooltips
- **Color coding**: Best metrics highlighted in green
- **Gradient background**: Modern purple gradient

---

## Benefits

### For Performance Tuning
- Compare different model configurations
- Track impact of parameter changes
- Identify optimal concurrency levels

### For Model Selection
- Compare multiple models side-by-side
- See which model performs best for your use case
- Track quality vs speed tradeoffs

### For Reporting
- Single HTML file to share with team
- Comprehensive view of all testing
- Professional visualizations

---

## Limitations

- **Empty IO files**: Skips corrupted `detailed_io.json` files
- **Large reports**: May be slow with 100+ runs
- **Memory**: Loads all JSON into memory

---

## Future Enhancements

Potential additions:
- [ ] Export to PDF
- [ ] Trend analysis over time
- [ ] Statistical significance testing
- [ ] Model comparison mode
- [ ] Custom metric weighting
- [ ] Email report delivery

---

**Status:** ✅ Implemented and tested  
**Version:** 1.0  
**Compatible with:** vLLM 0.17.1+
