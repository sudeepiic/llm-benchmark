#!/usr/bin/env python3
"""
vLLM Complete Benchmark Suite Runner
Runs all benchmarks and generates comprehensive reports
"""

import argparse
import sys
import os
import json
import html as html_lib
import importlib.metadata
import subprocess
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_utils import BenchmarkClient, save_results, print_results_table, BenchmarkResult


# Benchmark scripts
BENCHMARKS = {
    "single_qa": {
        "name": "Single Q&A Performance",
        "script": "test_01_single_qa.py",
        "description": "Measure TPS and latency for single requests"
    },
    "concurrency": {
        "name": "Concurrency Scaling",
        "script": "test_02_concurrency_scaling.py",
        "description": "Measure TPS and latency at different concurrency levels"
    },
    "context_concurrency": {
        "name": "Concurrency vs Context Length",
        "script": "test_03_context_concurrency.py",
        "description": "Measure performance across context windows and concurrency"
    },
    "multi_turn": {
        "name": "Multi-turn Conversation",
        "script": "test_04_multi_turn.py",
        "description": "Measure performance with increasing conversation length"
    },
    "reasoning": {
        "name": "Reasoning Benchmark",
        "script": "test_05_reasoning.py",
        "description": "Evaluate performance on reasoning-heavy tasks"
    }
}


def run_benchmark_script(script_name: str, args: list) -> bool:
    """Run a benchmark script with given arguments"""
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    
    if not os.path.exists(script_path):
        print(f"Error: Script not found: {script_path}")
        return False
    
    cmd = [sys.executable, script_path] + args
    
    print(f"\n{'='*60}")
    print(f"Running: {script_name}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    
    try:
        result = subprocess.run(cmd, check=False)
        return result.returncode == 0
    except Exception as e:
        print(f"Error running benchmark: {e}")
        return False


def collect_runtime_metadata(
    model: str,
    url: str,
    benchmark_overrides: dict | None = None,
    server_max_model_len: int | None = None,
    runtime_note: str | None = None,
):
    metadata = {
        "backend": "vLLM OpenAI-compatible API server",
        "model": model,
        "url": url,
        "runner": "run_all_benchmarks.py",
        "server_entrypoint": "python3 -m vllm.entrypoints.openai.api_server",
        "software": {},
        "captured_at": datetime.now().isoformat(),
    }
    for package in ("vllm", "torch", "transformers", "openai"):
        try:
            metadata["software"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    if benchmark_overrides:
        metadata["benchmark_overrides"] = benchmark_overrides
    if server_max_model_len is not None:
        metadata["server_max_model_len"] = server_max_model_len
    if runtime_note:
        metadata["note"] = runtime_note
    try:
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if smi.returncode == 0:
            metadata["gpu"] = [line.strip() for line in smi.stdout.splitlines() if line.strip()]
    except Exception:
        pass
    return metadata


def generate_html_report(results_dir: str, output_file: str, model: str):
    """Generate an HTML report from benchmark results with detailed IO samples"""
    
    # Load all JSON results
    all_results = []
    all_detailed_io = []
    results_path = Path(results_dir)
    
    for json_file in results_path.glob("*.json"):
        if "detailed_io" in json_file.name:
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    all_detailed_io.extend(data.get('detailed_io', []))
            except Exception as e:
                print(f"Warning: Could not load {json_file}: {e}")
        elif json_file.name != "report.html":
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        all_results.extend(data)
            except Exception as e:
                print(f"Warning: Could not load {json_file}: {e}")
    
    if not all_results:
        print("No results found to generate report")
        return
    
    # Group detailed IO by test
    io_by_test = {}
    for io_item in all_detailed_io:
        test_name = io_item.get('test_name', 'Unknown')
        if test_name not in io_by_test:
            io_by_test[test_name] = []
        io_by_test[test_name].append(io_item)
    
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>vLLM Benchmark Report - {model}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 40px; background: #f5f5f5; }}
        .container {{ max-width: 1400px; margin: 0 auto; background: white; padding: 40px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ color: #333; border-bottom: 3px solid #007bff; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 40px; }}
        .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin: 20px 0; }}
        .metric {{ background: #f8f9fa; padding: 20px; border-radius: 8px; text-align: center; }}
        .metric-value {{ font-size: 2em; font-weight: bold; color: #007bff; }}
        .metric-label {{ color: #666; margin-top: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #007bff; color: white; }}
        tr:hover {{ background: #f5f5f5; }}
        .chart-container {{ margin: 30px 0; }}
        .test-section {{ margin: 40px 0; padding: 20px; background: #fafafa; border-radius: 8px; }}
        .timestamp {{ color: #888; font-size: 0.9em; }}
        .io-samples {{ margin: 20px 0; }}
        .io-sample {{ background: white; border: 1px solid #e0e0e0; border-radius: 6px; margin: 15px 0; padding: 15px; }}
        .io-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid #f0f0f0; }}
        .io-badge {{ background: #007bff; color: white; padding: 4px 10px; border-radius: 4px; font-size: 0.85em; font-weight: 600; }}
        .io-metric {{ color: #666; font-size: 0.9em; }}
        .io-content {{ }}
        .io-input {{ margin-bottom: 12px; }}
        .io-output {{ }}
        .io-input strong, .io-output strong {{ display: block; margin-bottom: 6px; color: #333; }}
        .io-input p {{ background: #f8f9fa; padding: 10px; border-radius: 4px; margin: 0; font-size: 0.95em; line-height: 1.5; }}
        .io-output p {{ background: #e8f5e9; padding: 10px; border-radius: 4px; margin: 0; font-size: 0.95em; line-height: 1.5; white-space: pre-wrap; word-wrap: break-word; }}
    </style>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head>
<body>
    <div class="container">
        <h1>🚀 vLLM Benchmark Report</h1>
        <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <p><strong>Model:</strong> {model}</p>
        
        <h2>📊 Summary</h2>
        <div class="summary">
            <div class="metric">
                <div class="metric-value">{len(all_results)}</div>
                <div class="metric-label">Test Runs</div>
            </div>
            <div class="metric">
                <div class="metric-value">{max((r.get('tokens_per_second', 0) for r in all_results), default=0):.1f}</div>
                <div class="metric-label">Max TPS</div>
            </div>
            <div class="metric">
                <div class="metric-value">{min((r.get('latency_median_ms', 99999) for r in all_results), default=0):.1f}</div>
                <div class="metric-label">Min Median Latency (ms)</div>
            </div>
            <div class="metric">
                <div class="metric-value">{max((r.get('gpu_utilization', 0) for r in all_results), default=0):.1f}%</div>
                <div class="metric-label">Max GPU Util</div>
            </div>
        </div>
"""
    
    # Group results by test name
    tests = {}
    for r in all_results:
        test_name = r.get('test_name', 'Unknown')
        if test_name not in tests:
            tests[test_name] = []
        tests[test_name].append(r)
    
    # Add sections for each test
    for test_name, results in tests.items():
        html_content += f"""
        <div class="test-section">
            <h2>📈 {test_name}</h2>
            <table>
                <thead>
                    <tr>
                        <th>Concurrency</th>
                        <th>Context</th>
                        <th>Output TPS</th>
                        <th>Input TPS</th>
                        <th>Latency P50 (ms)</th>
                        <th>Latency P95 (ms)</th>
                        <th>TTFT P50 (ms)</th>
                        <th>GPU Util %</th>
                        <th>Success Rate</th>
                    </tr>
                </thead>
                <tbody>
"""
        for r in sorted(results, key=lambda x: x.get('concurrency', 0)):
            success_rate = (r.get('successful_requests', 0) / max(r.get('total_requests', 1), 1) * 100)
            html_content += f"""
                    <tr>
                        <td>{r.get('concurrency', 'N/A')}</td>
                        <td>{r.get('context_length', 'N/A')}</td>
                        <td>{r.get('output_tps', 0):.2f}</td>
                        <td>{r.get('input_tps', 0):.2f}</td>
                        <td>{r.get('latency_median_ms', 0):.1f}</td>
                        <td>{r.get('latency_p95_ms', 0):.1f}</td>
                        <td>{r.get('ttft_median_ms', 0):.1f}</td>
                        <td>{r.get('gpu_utilization', 0):.1f}</td>
                        <td>{success_rate:.1f}%</td>
                    </tr>
"""
        
        html_content += """
                </tbody>
            </table>
        </div>
"""
        
        # Add detailed IO samples section
        if test_name in io_by_test and io_by_test[test_name]:
            html_content += f"""
        <div class="test-section">
            <h3>📝 Sample Input/Output - {test_name}</h3>
            <p><em>Showing sample requests and responses for verification:</em></p>
            <div class="io-samples">
"""
            for io_item in io_by_test[test_name][:10]:  # Show first 10 samples
                input_text = io_item.get('input', 'N/A')
                output_text = io_item.get('output', io_item.get('output_tokens', 'N/A'))
                latency = io_item.get('latency_ms', 'N/A')
                req_id = io_item.get('request_id', '?')
                
                # Escape HTML in content
                input_escaped = html_lib.escape(str(input_text))
                if isinstance(output_text, str):
                    output_escaped = html_lib.escape(output_text)
                else:
                    output_escaped = f"Output tokens: {output_text}"
                
                html_content += f"""
                <div class="io-sample">
                    <div class="io-header">
                        <span class="io-badge">Request #{req_id}</span>
                        <span class="io-metric">Latency: {latency}ms</span>
                    </div>
                    <div class="io-content">
                        <div class="io-input">
                            <strong>📤 Input:</strong>
                            <p>{input_escaped}</p>
                        </div>
                        <div class="io-output">
                            <strong>📤 Output:</strong>
                            <p>{output_escaped}</p>
                        </div>
                    </div>
                </div>
"""
            
            html_content += """
            </div>
        </div>
"""
    
    # Add charts
    html_content += """
        <h2>📉 Performance Charts</h2>
        <div class="chart-container">
            <canvas id="tpsChart" width="400" height="200"></canvas>
        </div>
        <div class="chart-container">
            <canvas id="latencyChart" width="400" height="200"></canvas>
        </div>
        
        <script>
            const data = """ + json.dumps(all_results) + """;
            
            // TPS Chart
            new Chart(document.getElementById('tpsChart'), {
                type: 'line',
                data: {
                    labels: data.map(r => 'Conc:' + r.concurrency),
                    datasets: [{
                        label: 'Output TPS',
                        data: data.map(r => r.output_tps || 0),
                        borderColor: '#007bff',
                        tension: 0.1
                    }, {
                        label: 'Input TPS',
                        data: data.map(r => r.input_tps || 0),
                        borderColor: '#28a745',
                        tension: 0.1
                    }]
                },
                options: {
                    responsive: true,
                    plugins: { title: { display: true, text: 'Throughput by Concurrency' } },
                    scales: { y: { beginAtZero: true } }
                }
            });
            
            // Latency Chart
            new Chart(document.getElementById('latencyChart'), {
                type: 'bar',
                data: {
                    labels: data.map(r => 'Conc:' + r.concurrency),
                    datasets: [{
                        label: 'Median Latency (ms)',
                        data: data.map(r => r.latency_median_ms || 0),
                        backgroundColor: '#dc3545'
                    }]
                },
                options: {
                    responsive: true,
                    plugins: { title: { display: true, text: 'Latency by Concurrency' } },
                    scales: { y: { beginAtZero: true } }
                }
            });
        </script>
    </div>
</body>
</html>
"""
    
    with open(output_file, 'w') as f:
        f.write(html_content)
    
    print(f"HTML report saved to: {output_file}")


def run_all_benchmarks(
    model: str,
    url: str,
    output_dir: str,
    benchmarks: list = None,
    quick_mode: bool = False,
    context_lengths: str | None = None,
    suite_concurrency: str | None = None,
    multi_turn_turns: str | None = None,
    reasoning_concurrency: str | None = None,
    server_max_model_len: int | None = None,
    runtime_note: str | None = None,
):
    """Run all selected benchmarks"""
    
    if benchmarks is None:
        benchmarks = list(BENCHMARKS.keys())
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(output_dir, f"results_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("vLLM COMPLETE BENCHMARK SUITE")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print(f"Server URL: {url}")
    print(f"Output directory: {results_dir}")
    print(f"Benchmarks: {', '.join(benchmarks)}")
    print(f"{'='*60}")
    
    # Check server health
    client = BenchmarkClient(base_url=url)
    if not client.check_health():
        print("\n❌ Error: vLLM server is not responding!")
        print("Please start the server first:")
        print(f"  ./run_vllm_server.sh {model}")
        sys.exit(1)
    
    print("\n✓ Server is healthy")
    
    # Get model info
    models = client.get_models()
    print(f"Available models: {models}")

    benchmark_overrides = {}
    if context_lengths:
        benchmark_overrides["context_lengths"] = context_lengths
    if suite_concurrency:
        benchmark_overrides["suite_concurrency"] = suite_concurrency
    if multi_turn_turns:
        benchmark_overrides["multi_turn_turns"] = multi_turn_turns
    if reasoning_concurrency:
        benchmark_overrides["reasoning_concurrency"] = reasoning_concurrency

    runtime_metadata = collect_runtime_metadata(
        model,
        url,
        benchmark_overrides=benchmark_overrides or None,
        server_max_model_len=server_max_model_len,
        runtime_note=runtime_note,
    )
    metadata_file = os.path.join(results_dir, "run_metadata.json")
    with open(metadata_file, "w") as f:
        json.dump(runtime_metadata, f, indent=2)
    print(f"Runtime metadata: {metadata_file}")
    
    # Common arguments
    common_args = [
        "--model", model,
        "--url", url,
    ]
    
    if quick_mode:
        print("\n🚀 QUICK MODE: Reduced iterations for faster results")
    
    results = []
    aggregated_detailed_io = []
    
    # Run each benchmark
    for benchmark_id in benchmarks:
        if benchmark_id not in BENCHMARKS:
            print(f"Warning: Unknown benchmark '{benchmark_id}'")
            continue
        
        benchmark = BENCHMARKS[benchmark_id]
        output_file = os.path.join(results_dir, f"{benchmark_id}.json")
        
        args = common_args + ["--output", output_file]

        if benchmark_id == "concurrency" and suite_concurrency:
            args += ["--concurrency", suite_concurrency]
        elif benchmark_id == "context_concurrency":
            if context_lengths:
                args += ["--context-lengths", context_lengths]
            if suite_concurrency:
                args += ["--concurrency", suite_concurrency]
        elif benchmark_id == "multi_turn":
            if multi_turn_turns:
                args += ["--turns", multi_turn_turns]
            if suite_concurrency:
                args += ["--concurrency", suite_concurrency]
        elif benchmark_id == "reasoning" and reasoning_concurrency:
            args += ["--concurrency", reasoning_concurrency]
        
        # Add quick mode adjustments
        if quick_mode:
            if benchmark_id == "single_qa":
                args += ["--requests", "20"]
            elif benchmark_id == "concurrency":
                args += ["--concurrency", "2,4,8", "--requests-per-worker", "10"]
            elif benchmark_id == "context_concurrency":
                args += ["--context-lengths", "256,512,1024", "--concurrency", "2,4", "--requests-per-worker", "5"]
            elif benchmark_id == "multi_turn":
                args += ["--turns", "1,3,5", "--concurrency", "2,4", "--conversations", "20"]
            elif benchmark_id == "reasoning":
                args += ["--concurrency", "1,2", "--iterations", "5"]
        
        success = run_benchmark_script(benchmark["script"], args)
        
        if success and os.path.exists(output_file):
            results.append(output_file)
            io_file = os.path.join(results_dir, "detailed_io.json")
            if os.path.exists(io_file):
                benchmark_io_file = os.path.join(results_dir, f"detailed_io_{benchmark_id}.json")
                try:
                    with open(io_file, 'r') as f:
                        io_payload = json.load(f)
                    for item in io_payload.get("detailed_io", []):
                        item["benchmark_id"] = benchmark_id
                    aggregated_detailed_io.extend(io_payload.get("detailed_io", []))
                    os.replace(io_file, benchmark_io_file)
                    print(f"✓ Detailed I/O captured: {os.path.basename(benchmark_io_file)}")
                except Exception as e:
                    print(f"Warning: Could not process detailed IO for {benchmark_id}: {e}")
            print(f"✓ {benchmark['name']} completed")
        else:
            print(f"✗ {benchmark['name']} failed")
    
    # Generate summary
    print(f"\n{'='*60}")
    print("BENCHMARK SUITE COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to: {results_dir}")

    if aggregated_detailed_io:
        aggregate_io_file = os.path.join(results_dir, "detailed_io.json")
        with open(aggregate_io_file, 'w') as f:
            json.dump({
                "model": model,
                "timestamp": datetime.now().isoformat(),
                "benchmarks": benchmarks,
                "detailed_io": aggregated_detailed_io
            }, f, indent=2)
        print(f"Aggregated detailed I/O: {aggregate_io_file}")
    
    # Generate HTML report
    html_report = os.path.join(results_dir, "report.html")
    generate_html_report(results_dir, html_report, model)
    
    # Create summary file
    summary_file = os.path.join(results_dir, "summary.txt")
    with open(summary_file, 'w') as f:
        f.write(f"vLLM Benchmark Summary\n")
        f.write(f"======================\n\n")
        f.write(f"Backend: {runtime_metadata['backend']}\n")
        f.write(f"Runner: {runtime_metadata['runner']}\n")
        f.write(f"Server entrypoint: {runtime_metadata['server_entrypoint']}\n")
        f.write(f"Model: {model}\n")
        f.write(f"Date: {timestamp}\n")
        f.write(f"Results directory: {results_dir}\n\n")
        if runtime_metadata.get("server_max_model_len") is not None:
            f.write(f"Server max model len: {runtime_metadata['server_max_model_len']}\n")
        if runtime_metadata.get("benchmark_overrides"):
            f.write("Benchmark overrides:\n")
            for name, value in runtime_metadata["benchmark_overrides"].items():
                f.write(f"  - {name}: {value}\n")
        if runtime_metadata.get("note"):
            f.write(f"Note: {runtime_metadata['note']}\n")
        if (
            runtime_metadata.get("server_max_model_len") is not None
            or runtime_metadata.get("benchmark_overrides")
            or runtime_metadata.get("note")
        ):
            f.write("\n")
        f.write("Software versions:\n")
        for name, version in runtime_metadata["software"].items():
            f.write(f"  - {name}: {version}\n")
        if runtime_metadata.get("gpu"):
            f.write("GPU:\n")
            for gpu_line in runtime_metadata["gpu"]:
                f.write(f"  - {gpu_line}\n")
        f.write("\n")
        f.write(f"Completed benchmarks:\n")
        for r in results:
            f.write(f"  - {os.path.basename(r)}\n")
    
    print(f"\nSummary: {summary_file}")
    print(f"HTML Report: {html_report}")
    
    return results_dir


def main():
    parser = argparse.ArgumentParser(description="vLLM Complete Benchmark Suite")
    parser.add_argument("--model", type=str, help="Model name to benchmark")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="vLLM API URL")
    parser.add_argument("--output", type=str, default="./benchmark_results", help="Output directory")
    parser.add_argument("--benchmarks", type=str, default="all",
                        help="Comma-separated list of benchmarks to run (all,single_qa,concurrency,context_concurrency,multi_turn,reasoning)")
    parser.add_argument("--quick", action="store_true", help="Quick mode with reduced iterations")
    parser.add_argument("--list", action="store_true", help="List available benchmarks")
    parser.add_argument("--context-lengths", type=str, default=None, help="Override context lengths for context benchmark")
    parser.add_argument("--suite-concurrency", type=str, default=None, help="Override concurrency levels for concurrency, context, and multi-turn benchmarks")
    parser.add_argument("--multi-turn-turns", type=str, default=None, help="Override turn counts for multi-turn benchmark")
    parser.add_argument("--reasoning-concurrency", type=str, default=None, help="Override concurrency levels for reasoning benchmark")
    parser.add_argument("--server-max-model-len", type=int, default=None, help="Record the server max model length in runtime metadata")
    parser.add_argument("--runtime-note", type=str, default=None, help="Additional runtime note to store with the suite artifacts")
    
    args = parser.parse_args()
    
    if args.list:
        print("\nAvailable Benchmarks:")
        print("-" * 50)
        for bid, info in BENCHMARKS.items():
            print(f"\n{bid}:")
            print(f"  Name: {info['name']}")
            print(f"  Description: {info['description']}")
        return
    
    if not args.model:
        print("Error: --model is required")
        parser.print_help()
        sys.exit(1)
    
    benchmarks = None
    if args.benchmarks.lower() != "all":
        benchmarks = [x.strip() for x in args.benchmarks.split(',')]
    
    run_all_benchmarks(
        model=args.model,
        url=args.url,
        output_dir=args.output,
        benchmarks=benchmarks,
        quick_mode=args.quick,
        context_lengths=args.context_lengths,
        suite_concurrency=args.suite_concurrency,
        multi_turn_turns=args.multi_turn_turns,
        reasoning_concurrency=args.reasoning_concurrency,
        server_max_model_len=args.server_max_model_len,
        runtime_note=args.runtime_note,
    )


if __name__ == "__main__":
    main()
