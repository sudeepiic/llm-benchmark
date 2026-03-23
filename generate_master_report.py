#!/usr/bin/env python3
"""
Generate a master HTML report that aggregates all benchmark results
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime
from collections import defaultdict


def load_all_results(base_dir: str):
    """Load all benchmark results from all runs"""
    
    all_runs = []
    base_path = Path(base_dir)
    
    # Find all result directories
    result_dirs = sorted(base_path.glob("results_*"), reverse=True)
    
    for result_dir in result_dirs:
        run_data = {
            "dir": str(result_dir),
            "timestamp": result_dir.name.replace("results_", ""),
            "results": [],
            "detailed_io": []
        }
        
        # Load benchmark results
        for json_file in result_dir.glob("*.json"):
            if json_file.name == "report.html" or json_file.name == "detailed_io.json":
                continue
            
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        for item in data:
                            item["source_file"] = json_file.name
                            item["run_timestamp"] = run_data["timestamp"]
                            run_data["results"].append(item)
                    else:
                        data["source_file"] = json_file.name
                        data["run_timestamp"] = run_data["timestamp"]
                        run_data["results"].append(data)
            except Exception as e:
                print(f"Warning: Could not load {json_file}: {e}")
        
        # Load detailed IO
        io_file = result_dir / "detailed_io.json"
        if io_file.exists():
            try:
                with open(io_file, 'r') as f:
                    data = json.load(f)
                    run_data["detailed_io"] = data.get("detailed_io", [])
            except Exception as e:
                print(f"Warning: Could not load {io_file}: {e}")
        
        if run_data["results"]:
            all_runs.append(run_data)
    
    return all_runs


def generate_master_report(all_runs: list, output_file: str, model: str):
    """Generate master HTML report"""
    
    if not all_runs:
        print("No benchmark results found")
        return
    
    # Aggregate metrics by test type
    tests_by_name = defaultdict(list)
    all_io_samples = []
    
    for run in all_runs:
        for result in run["results"]:
            test_name = result.get("test_name", "Unknown")
            tests_by_name[test_name].append(result)
        
        # Collect IO samples (limit per run)
        for io_item in run["detailed_io"][:5]:
            io_item["run_timestamp"] = run["timestamp"]
            all_io_samples.append(io_item)
    
    # Calculate summary statistics
    total_runs = len(all_runs)
    total_tests = sum(len(tests) for tests in tests_by_name.values())
    
    # Get best metrics
    best_output_tps = 0
    best_latency = float('inf')
    best_gpu_util = 0
    
    for run in all_runs:
        for result in run["results"]:
            tps = result.get("output_tps", 0)
            latency = result.get("latency_median_ms", float('inf'))
            gpu = result.get("gpu_utilization", 0)
            
            if tps > best_output_tps:
                best_output_tps = tps
            if latency < best_latency and latency > 0:
                best_latency = latency
            if gpu > best_gpu_util:
                best_gpu_util = gpu
    
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>vLLM Master Benchmark Report - {model}</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }}
        .container {{ max-width: 1600px; margin: 0 auto; background: white; border-radius: 12px; box-shadow: 0 10px 40px rgba(0,0,0,0.2); overflow: hidden; }}
        .header {{ background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); color: white; padding: 40px; }}
        .header h1 {{ margin: 0 0 10px 0; font-size: 2.5em; }}
        .header p {{ margin: 0; opacity: 0.9; }}
        .summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; padding: 30px; background: #f8f9fa; border-bottom: 1px solid #e0e0e0; }}
        .metric-card {{ background: white; padding: 20px; border-radius: 8px; text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
        .metric-value {{ font-size: 2.5em; font-weight: bold; color: #1e3c72; }}
        .metric-label {{ color: #666; margin-top: 5px; font-size: 0.9em; }}
        .content {{ padding: 30px; }}
        .section {{ margin-bottom: 40px; }}
        .section h2 {{ color: #1e3c72; border-bottom: 3px solid #667eea; padding-bottom: 10px; margin-bottom: 20px; }}
        .run-card {{ background: #fafafa; border: 1px solid #e0e0e0; border-radius: 8px; padding: 20px; margin-bottom: 20px; }}
        .run-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px; }}
        .run-timestamp {{ font-weight: bold; color: #1e3c72; }}
        .run-stats {{ display: flex; gap: 20px; flex-wrap: wrap; }}
        .stat-badge {{ background: #667eea; color: white; padding: 6px 12px; border-radius: 4px; font-size: 0.85em; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #1e3c72; color: white; }}
        tr:hover {{ background: #f5f5f5; }}
        .io-samples {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 20px; }}
        .io-sample {{ background: white; border: 1px solid #e0e0e0; border-radius: 6px; padding: 15px; }}
        .io-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid #f0f0f0; }}
        .io-badge {{ background: #667eea; color: white; padding: 4px 10px; border-radius: 4px; font-size: 0.85em; font-weight: 600; }}
        .io-metric {{ color: #666; font-size: 0.9em; }}
        .io-input strong, .io-output strong {{ display: block; margin-bottom: 6px; color: #333; }}
        .io-input p {{ background: #f8f9fa; padding: 10px; border-radius: 4px; margin: 0; font-size: 0.9em; line-height: 1.5; }}
        .io-output p {{ background: #e8f5e9; padding: 10px; border-radius: 4px; margin: 0; font-size: 0.9em; line-height: 1.5; white-space: pre-wrap; word-wrap: break-word; max-height: 200px; overflow-y: auto; }}
        .chart-container {{ margin: 30px 0; padding: 20px; background: white; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
        .comparison-table {{ font-size: 0.9em; }}
        .highlight-best {{ background: #d4edda !important; }}
        .nav-tabs {{ display: flex; gap: 10px; margin-bottom: 20px; }}
        .nav-tab {{ padding: 10px 20px; background: #e0e0e0; border: none; border-radius: 6px; cursor: pointer; font-size: 1em; }}
        .nav-tab.active {{ background: #667eea; color: white; }}
        .tab-content {{ display: none; }}
        .tab-content.active {{ display: block; }}
    </style>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚀 vLLM Master Benchmark Report</h1>
            <p>Model: <strong>{model}</strong> | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        
        <div class="summary-grid">
            <div class="metric-card">
                <div class="metric-value">{total_runs}</div>
                <div class="metric-label">Benchmark Runs</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{total_tests}</div>
                <div class="metric-label">Total Tests</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{best_output_tps:.1f}</div>
                <div class="metric-label">Best Output TPS</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{best_latency:.1f}</div>
                <div class="metric-label">Best Latency (ms)</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{best_gpu_util:.1f}%</div>
                <div class="metric-label">Max GPU Util</div>
            </div>
        </div>
        
        <div class="content">
            <div class="nav-tabs">
                <button class="nav-tab active" onclick="showTab('overview')">📊 Overview</button>
                <button class="nav-tab" onclick="showTab('comparison')">📈 Comparison</button>
                <button class="nav-tab" onclick="showTab('samples')">📝 IO Samples</button>
                <button class="nav-tab" onclick="showTab('runs')">📁 All Runs</button>
            </div>
            
            <div id="overview" class="tab-content active">
                <div class="section">
                    <h2>Performance Overview</h2>
                    <div class="chart-container">
                        <canvas id="tpsChart"></canvas>
                    </div>
                    <div class="chart-container">
                        <canvas id="latencyChart"></canvas>
                    </div>
                </div>
            </div>
            
            <div id="comparison" class="tab-content">
                <div class="section">
                    <h2>Test Comparison</h2>
                    <p>Comparing best metrics across all test runs:</p>
                    <table class="comparison-table">
                        <thead>
                            <tr>
                                <th>Test Name</th>
                                <th>Runs</th>
                                <th>Best Output TPS</th>
                                <th>Best Latency (ms)</th>
                                <th>Best GPU Util</th>
                                <th>Avg Tokens/Req</th>
                            </tr>
                        </thead>
                        <tbody>
"""
    
    # Group by test name and calculate best metrics
    test_summaries = []
    for test_name, results in tests_by_name.items():
        best_tps = max((r.get("output_tps", 0) for r in results), default=0)
        best_lat = min((r.get("latency_median_ms", float('inf')) for r in results if r.get("latency_median_ms", 0) > 0), default=0)
        best_gpu = max((r.get("gpu_utilization", 0) for r in results), default=0)
        avg_tokens = sum(r.get("total_output_tokens", 0) for r in results) / max(len(results), 1)
        
        test_summaries.append({
            "name": test_name,
            "runs": len(results),
            "best_tps": best_tps,
            "best_lat": best_lat,
            "best_gpu": best_gpu,
            "avg_tokens": avg_tokens
        })
    
    # Sort by best TPS
    test_summaries.sort(key=lambda x: x["best_tps"], reverse=True)
    
    for i, ts in enumerate(test_summaries):
        highlight = 'class="highlight-best"' if i == 0 else ''
        html_content += f"""
                            <tr {highlight}>
                                <td><strong>{ts['name']}</strong></td>
                                <td>{ts['runs']}</td>
                                <td>{ts['best_tps']:.2f}</td>
                                <td>{ts['best_lat']:.1f}</td>
                                <td>{ts['best_gpu']:.1f}%</td>
                                <td>{ts['avg_tokens']:.1f}</td>
                            </tr>
"""
    
    html_content += """
                        </tbody>
                    </table>
                </div>
            </div>
            
            <div id="samples" class="tab-content">
                <div class="section">
                    <h2>Sample Input/Output</h2>
                    <p>Representative samples from all benchmark runs:</p>
                    <div class="io-samples">
"""
    
    for io_item in all_io_samples[:20]:  # Show up to 20 samples
        input_text = io_item.get('input', 'N/A')
        output_text = io_item.get('output', f"Output tokens: {io_item.get('output_tokens', 'N/A')}")
        latency = io_item.get('latency_ms', 'N/A')
        req_id = io_item.get('request_id', '?')
        run_ts = io_item.get('run_timestamp', 'Unknown')
        
        # Escape HTML
        import html as html_lib
        input_escaped = html_lib.escape(str(input_text))
        if isinstance(output_text, str):
            output_escaped = html_lib.escape(output_text)
        else:
            output_escaped = f"Output tokens: {output_text}"
        
        html_content += f"""
                        <div class="io-sample">
                            <div class="io-header">
                                <span class="io-badge">Run {run_ts} | Request #{req_id}</span>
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
    
    html_content += f"""
                    </div>
                </div>
            </div>
            
            <div id="runs" class="tab-content">
                <div class="section">
                    <h2>All Benchmark Runs</h2>
"""
    
    for run in all_runs:
        html_content += f"""
                    <div class="run-card">
                        <div class="run-header">
                            <span class="run-timestamp">📁 {run['timestamp']}</span>
                            <div class="run-stats">
                                <span class="stat-badge">{len(run['results'])} tests</span>
                                <span class="stat-badge">{len(run['detailed_io'])} IO samples</span>
                            </div>
                        </div>
                        <table>
                            <thead>
                                <tr>
                                    <th>Test</th>
                                    <th>Concurrency</th>
                                    <th>Output TPS</th>
                                    <th>Input TPS</th>
                                    <th>Latency P50 (ms)</th>
                                    <th>GPU Util %</th>
                                </tr>
                            </thead>
                            <tbody>
"""
        for result in sorted(run["results"], key=lambda x: x.get("test_name", "")):
            html_content += f"""
                                <tr>
                                    <td>{result.get('test_name', 'N/A')}</td>
                                    <td>{result.get('concurrency', 'N/A')}</td>
                                    <td>{result.get('output_tps', 0):.2f}</td>
                                    <td>{result.get('input_tps', 0):.2f}</td>
                                    <td>{result.get('latency_median_ms', 0):.1f}</td>
                                    <td>{result.get('gpu_utilization', 0):.1f}</td>
                                </tr>
"""
        
        html_content += """
                            </tbody>
                        </table>
                    </div>
"""
    
    # Add charts script
    all_runs_data = []
    for run in all_runs:
        for result in run["results"]:
            all_runs_data.append({
                "timestamp": run["timestamp"],
                "test_name": result.get("test_name", "Unknown"),
                "output_tps": result.get("output_tps", 0),
                "input_tps": result.get("input_tps", 0),
                "latency": result.get("latency_median_ms", 0),
                "gpu_util": result.get("gpu_utilization", 0)
            })
    
    html_content += f"""
                </div>
            </div>
        </div>
    </div>
    
    <script>
        const allRunsData = {json.dumps(all_runs_data)};
        
        // Tab switching
        function showTab(tabId) {{
            document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
            document.querySelectorAll('.nav-tab').forEach(el => el.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            event.target.classList.add('active');
        }}
        
        // TPS Chart
        new Chart(document.getElementById('tpsChart'), {{
            type: 'bar',
            data: {{
                labels: allRunsData.map(r => r.test_name + ' (' + r.timestamp + ')'),
                datasets: [{{
                    label: 'Output TPS',
                    data: allRunsData.map(r => r.output_tps),
                    backgroundColor: 'rgba(102, 126, 234, 0.8)',
                    borderColor: 'rgba(102, 126, 234, 1)',
                    borderWidth: 1
                }}, {{
                    label: 'Input TPS',
                    data: allRunsData.map(r => r.input_tps),
                    backgroundColor: 'rgba(118, 75, 162, 0.8)',
                    borderColor: 'rgba(118, 75, 162, 1)',
                    borderWidth: 1
                }}]
            }},
            options: {{
                responsive: true,
                plugins: {{ 
                    title: {{ display: true, text: 'Throughput Across All Runs' }},
                    legend: {{ position: 'top' }}
                }},
                scales: {{ 
                    y: {{ beginAtZero: true, title: {{ display: true, text: 'Tokens/sec' }} }},
                    x: {{ ticks: {{ maxRotation: 45, minRotation: 45 }} }}
                }}
            }}
        }});
        
        // Latency Chart
        new Chart(document.getElementById('latencyChart'), {{
            type: 'line',
            data: {{
                labels: allRunsData.map(r => r.test_name + ' (' + r.timestamp + ')'),
                datasets: [{{
                    label: 'Median Latency (ms)',
                    data: allRunsData.map(r => r.latency),
                    borderColor: 'rgba(234, 102, 102, 1)',
                    backgroundColor: 'rgba(234, 102, 102, 0.2)',
                    fill: true,
                    tension: 0.3
                }}]
            }},
            options: {{
                responsive: true,
                plugins: {{ 
                    title: {{ display: true, text: 'Latency Across All Runs' }}
                }},
                scales: {{ 
                    y: {{ beginAtZero: true, title: {{ display: true, text: 'Milliseconds' }} }}
                }}
            }}
        }});
    </script>
</body>
</html>
"""
    
    with open(output_file, 'w') as f:
        f.write(html_content)
    
    print(f"Master report saved to: {output_file}")


def main():
    if len(sys.argv) < 2:
        print("Usage: generate_master_report.py <base_dir> [model_name] [output_file]")
        print("  base_dir: Directory containing results_* folders")
        print("  model_name: Model being tested (optional)")
        print("  output_file: Output HTML file (optional, default: master_report.html)")
        sys.exit(1)
    
    base_dir = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else "Unknown Model"
    output_file = sys.argv[3] if len(sys.argv) > 3 else "master_report.html"
    
    print(f"Loading results from: {base_dir}")
    all_runs = load_all_results(base_dir)
    print(f"Found {len(all_runs)} benchmark runs")
    
    generate_master_report(all_runs, output_file, model)


if __name__ == "__main__":
    main()
