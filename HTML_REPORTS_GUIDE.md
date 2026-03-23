# vLLM Benchmark Suite - HTML Reports Guide

**Date:** March 19, 2026

---

## Overview

The benchmark suite generates **three types of HTML reports**:

1. **Individual Run Reports** - Per benchmark run
2. **Master Report** - Aggregates all runs
3. **Reasoning Report** - Dedicated reasoning benchmark visualization

---

## 1. Individual Run Reports

**Generated automatically** when you run any benchmark.

### Location
```
benchmark_results/
└── results_20260319_031247/
    ├── single_qa.json
    ├── detailed_io.json
    └── report.html  ← Individual report
```

### Contents
- Summary metrics
- Performance charts
- Results table
- Sample IO (up to 10 items)

### How to Generate
```bash
# Run any benchmark - report is auto-generated
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct --quick
```

---

## 2. Master Report

**Aggregates all benchmark runs** into one comprehensive report.

### Location
```
benchmark_results/
└── master_report.html  ← Master report
```

### Contents
- **Summary Dashboard**: Total runs, tests, best metrics
- **Overview Tab**: Charts across all runs
- **Comparison Tab**: Best metrics by test type
- **IO Samples Tab**: Samples from all runs
- **All Runs Tab**: Detailed breakdown per run

### How to Generate
```bash
# Option 1: Shell script (recommended)
./generate_master_report.sh "Qwen/Qwen2.5-7B-Instruct"

# Option 2: Python directly
python3 generate_master_report.py ./benchmark_results "Model Name" master_report.html
```

### Features
- **Interactive charts** (Chart.js)
- **Tabbed navigation**
- **Color-coded metrics**
- **Responsive design**

---

## 3. Reasoning Report

**Dedicated report for reasoning benchmarks** with detailed evaluation.

### Location
```
benchmark_results/
└── reasoning_report.html  ← Reasoning report
```

### Contents
- **Summary Dashboard**:
  - Total items
  - Auto-evaluated count
  - Correct/Incorrect counts
  - Manual review count
  - Auto accuracy %

- **Category Sections**:
  - math (auto-evaluated)
  - logic (auto-evaluated)
  - reasoning_chain (auto-evaluated)
  - advanced_perception (manual)
  - advanced_sentiment (manual)
  - advanced_reasoning (manual)

- **Filtering**:
  - By category
  - By status (correct/incorrect/manual)

- **Detailed Cards**:
  - Input (question/prompt)
  - Model output
  - Expected answer
  - Extracted answer
  - Status indicator

### How to Generate
```bash
# Option 1: Auto-find latest detailed_io.json
./generate_reasoning_report.sh

# Option 2: Specify input file
./generate_reasoning_report.sh /path/to/detailed_io.json "Model Name"

# Option 3: Python directly
python3 generate_reasoning_report.py detailed_io.json "Model Name" reasoning_report.html
```

### Visual Features
- **Color-coded cards**:
  - 🟢 Green border: Correct
  - 🔴 Red border: Incorrect
  - 🟡 Yellow border: Manual review

- **Color-coded badges**:
  - ✅ Green: Correct count
  - ❌ Red: Incorrect count
  - ⚠️ Yellow: Manual review count

- **Interactive filtering**:
  - Click category buttons
  - Click status buttons
  - Real-time filtering

---

## Quick Start Examples

### Run All Benchmarks + Generate All Reports

```bash
cd /home/syd/vllm-benchmarks

# 1. Run benchmarks
./run_benchmarks.sh --model Qwen/Qwen2.5-7B-Instruct --quick

# 2. Generate master report
./generate_master_report.sh "Qwen/Qwen2.5-7B-Instruct"

# 3. Generate reasoning report
./generate_reasoning_report.sh

# 4. Open reports
firefox ./benchmark_results/master_report.html
firefox ./benchmark_results/reasoning_report.html
firefox ./benchmark_results/results_*/report.html
```

### Reasoning Benchmark Only

```bash
# 1. Run reasoning benchmark
python3 test_05_reasoning.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --iterations 3 \
    --output reasoning_results.json

# 2. Generate reasoning report
python3 generate_reasoning_report.py \
    ./detailed_io.json \
    "Qwen/Qwen2.5-7B-Instruct" \
    reasoning_report.html
```

---

## Report Comparison

| Feature | Individual | Master | Reasoning |
|---------|-----------|--------|-----------|
| **Scope** | Single run | All runs | Reasoning only |
| **Auto-generated** | ✅ Yes | ❌ No | ❌ No |
| **Charts** | ✅ Yes | ✅ Yes | ❌ No |
| **IO Samples** | Limited (10) | Limited (20) | All items |
| **Filtering** | ❌ No | ❌ No | ✅ Yes |
| **Category Breakdown** | ❌ No | ✅ Yes | ✅ Yes |
| **Manual Review** | ❌ No | ❌ No | ✅ Yes |

---

## File Sizes

| Report Type | Typical Size | Items |
|-------------|--------------|-------|
| Individual | 15-30 KB | 50 IO samples |
| Master | 30-60 KB | All runs |
| Reasoning | 50-100 KB | 21+ items |

---

## Browser Compatibility

- ✅ Chrome/Edge (recommended)
- ✅ Firefox
- ✅ Safari
- ⚠️ IE11 (limited support)

---

## Troubleshooting

### Report Not Generated

**Problem:** HTML file missing after benchmark run

**Solution:**
```bash
# Check if detailed_io.json exists
ls -la benchmark_results/*/detailed_io.json

# Manually generate report
python3 generate_master_report.py ./benchmark_results "Model" master_report.html
```

### Empty Report

**Problem:** Report shows "No results found"

**Solution:**
```bash
# Verify JSON files exist
ls -la benchmark_results/results_*/

# Check JSON validity
python3 -m json.tool benchmark_results/results_*/single_qa.json
```

### Reasoning Report Shows 0 Items

**Problem:** Reasoning report empty

**Solution:**
```bash
# Run reasoning benchmark first
python3 test_05_reasoning.py --model Qwen/Qwen2.5-7B-Instruct --output reasoning.json

# Find detailed_io.json
find benchmark_results -name "detailed_io.json" -type f

# Generate report with explicit path
python3 generate_reasoning_report.py /path/to/detailed_io.json "Model" report.html
```

---

## Customization

### Change Report Colors

Edit the CSS in the generator scripts:
- `generate_master_report.py` - Lines 120-150
- `generate_reasoning_report.py` - Lines 30-60

### Add More Metrics

Edit the HTML template in generator scripts:
- Add new stat cards in summary section
- Add new columns to tables
- Add new chart types

### Export to PDF

```bash
# Open report in Chrome
firefox benchmark_results/master_report.html

# Print → Save as PDF
# Or use:
chrome --headless --print-to-pdf=report.pdf file:///path/to/master_report.html
```

---

## Best Practices

1. **Run benchmarks regularly** to track performance over time
2. **Generate master report** after each benchmark session
3. **Use reasoning report** for detailed model evaluation
4. **Save reports** for comparison across model versions
5. **Share master report** with team for comprehensive view

---

## Future Enhancements

Planned features:
- [ ] Dark mode toggle
- [ ] Export to CSV/Excel
- [ ] Email report delivery
- [ ] Interactive diff between runs
- [ ] Model comparison mode
- [ ] Custom report templates
- [ ] API endpoint for reports

---

**Status:** ✅ Implemented  
**Version:** 1.0  
**Last Updated:** March 19, 2026
