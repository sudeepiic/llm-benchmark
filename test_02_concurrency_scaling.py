#!/usr/bin/env python3
"""
Test 2: Concurrency Scaling
Measure TPS and latency at different concurrency levels
"""

import argparse
import sys
import os
import time
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_utils import (
    BenchmarkClient, BenchmarkResult, get_gpu_stats,
    calculate_percentile, print_results_table, save_results
)


CONCURRENCY_LEVELS = [2, 4, 6, 10, 20, 30]

SAMPLE_QUESTIONS = [
    "What is the capital of France?",
    "Explain quantum entanglement in simple terms.",
    "Write a short poem about the ocean.",
    "What are the benefits of exercise?",
    "How does photosynthesis work?",
    "What is the theory of relativity?",
    "Describe the water cycle.",
    "What causes seasons on Earth?",
    "Explain how vaccines work.",
    "What is machine learning?",
    "How do airplanes fly?",
    "What is climate change?",
    "Explain the stock market.",
    "What is artificial intelligence?",
    "How does the internet work?",
]


def worker_request(client: BenchmarkClient, model: str, max_tokens: int) -> dict:
    """Single worker request - uses non-streaming for accurate token counts"""
    question = SAMPLE_QUESTIONS[hash(str(time.time())) % len(SAMPLE_QUESTIONS)]
    messages = [{"role": "user", "content": question}]
    
    response, latency, ttft, tpot = client.chat_completion(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        stream=False  # Non-streaming for accurate usage
    )
    
    input_tokens = 0
    output_tokens = 0
    if response:
        usage = response.get('usage', {})
        input_tokens = usage.get('prompt_tokens', 0)
        output_tokens = usage.get('completion_tokens', 0)
        # Fallback estimate
        if output_tokens == 0 and response.get('choices'):
            content = response['choices'][0].get('message', {}).get('content', '')
            output_tokens = max(1, int(len(content.split()) * 1.3))
    
    return {
        'success': response is not None,
        'latency': latency,
        'ttft': ttft,
        'tpot': tpot,
        'input_tokens': input_tokens,
        'output_tokens': output_tokens
    }


def run_concurrency_test(
    client: BenchmarkClient,
    model: str,
    concurrency: int,
    num_requests_per_worker: int,
    max_tokens: int,
    target_gpu_util: float = 95.0
) -> tuple:
    """Run concurrency test at a specific level"""
    
    print(f"\nTesting concurrency level: {concurrency}")
    
    latencies = []
    ttfts = []
    tpots = []
    input_tokens = 0
    output_tokens = 0
    successful = 0
    failed = 0
    errors = []
    detailed_io = []
    
    gpu_util_start, gpu_mem_start = get_gpu_stats()
    start_time = time.perf_counter()
    request_counter = [0]  # Use list for mutable counter in nested function
    
    def worker(worker_id: int):
        local_client = BenchmarkClient(base_url=client.base_url)
        results = []
        local_io = []
        for i in range(num_requests_per_worker):
            result = worker_request(local_client, model, max_tokens)
            request_counter[0] += 1
            req_id = request_counter[0]
            
            # Store sample IO (first 5 per concurrency level)
            if len(local_io) < 5 and result['success']:
                question = SAMPLE_QUESTIONS[hash(str(time.time())) % len(SAMPLE_QUESTIONS)]
                local_io.append({
                    "request_id": req_id,
                    "test_name": "Concurrency Scaling",
                    "concurrency": concurrency,
                    "input": question,
                    "output_tokens": result['output_tokens'],
                    "latency_ms": round(result['latency'], 2)
                })
            
            results.append(result)
            time.sleep(0.05)
        return results, local_io
    
    # Run concurrent workers
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(worker, i) for i in range(concurrency)]
        
        for future in as_completed(futures):
            try:
                worker_results, worker_io = future.result()
                for r in worker_results:
                    if r['success']:
                        successful += 1
                        latencies.append(r['latency'])
                        if r['ttft']:
                            ttfts.append(r['ttft'])
                        if r['tpot']:
                            tpots.append(r['tpot'])
                        input_tokens += r['input_tokens']
                        output_tokens += r['output_tokens']
                    else:
                        failed += 1
                detailed_io.extend(worker_io)
            except Exception as e:
                failed += 1
                errors.append(str(e))
    
    total_time = time.perf_counter() - start_time
    gpu_util_end, gpu_mem_end = get_gpu_stats()
    
    # Check if we've hit GPU utilization target
    if gpu_util_end >= target_gpu_util:
        print(f"  ⚠ GPU utilization reached {gpu_util_end:.1f}% (target: {target_gpu_util}%)")
    
    total_tokens = input_tokens + output_tokens
    
    result = BenchmarkResult(
        test_name="Concurrency Scaling",
        model=model,
        timestamp=datetime.now().isoformat(),
        concurrency=concurrency,
        total_requests=successful + failed,
        successful_requests=successful,
        failed_requests=failed,
        total_input_tokens=input_tokens,
        total_output_tokens=output_tokens,
        total_time_seconds=total_time,
        requests_per_second=successful / total_time if total_time > 0 else 0,
        tokens_per_second=total_tokens / total_time if total_time > 0 else 0,
        input_tps=input_tokens / total_time if total_time > 0 else 0,
        output_tps=output_tokens / total_time if total_time > 0 else 0,
        latency_mean_ms=sum(latencies) / len(latencies) if latencies else 0,
        latency_median_ms=calculate_percentile(latencies, 50),
        latency_p95_ms=calculate_percentile(latencies, 95),
        latency_p99_ms=calculate_percentile(latencies, 99),
        ttft_mean_ms=sum(ttfts) / len(ttfts) if ttfts else 0,
        ttft_median_ms=calculate_percentile(ttfts, 50),
        ttft_p95_ms=calculate_percentile(ttfts, 95),
        tpot_mean_ms=sum(tpots) / len(tpots) if tpots else 0,
        tpot_median_ms=calculate_percentile(tpots, 50),
        gpu_utilization=gpu_util_end,
        gpu_memory_used_gb=gpu_mem_end,
        error_messages=errors[:10]
    )
    
    return result, detailed_io


def run_concurrency_scaling_benchmark(
    client: BenchmarkClient,
    model: str,
    concurrency_levels: list = None,
    requests_per_worker: int = 20,
    max_tokens: int = 256,
    target_gpu_util: float = 95.0,
    output_file: str = None
) -> list:
    """Run full concurrency scaling benchmark"""
    
    if concurrency_levels is None:
        concurrency_levels = CONCURRENCY_LEVELS
    
    print(f"\n{'='*60}")
    print("CONCURRENCY SCALING TEST")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print(f"Concurrency levels: {concurrency_levels}")
    print(f"Requests per worker: {requests_per_worker}")
    print(f"Max tokens: {max_tokens}")
    print(f"Target GPU utilization: {target_gpu_util}%")
    
    results = []
    all_detailed_io = []
    
    for concurrency in concurrency_levels:
        result, detailed_io = run_concurrency_test(
            client=client,
            model=model,
            concurrency=concurrency,
            num_requests_per_worker=requests_per_worker,
            max_tokens=max_tokens,
            target_gpu_util=target_gpu_util
        )
        results.append(result)
        all_detailed_io.extend(detailed_io)
        
        print(f"  Concurrency {concurrency}: {result.output_tps:.2f} out TPS, "
              f"{result.latency_median_ms:.1f} ms median latency, "
              f"{result.gpu_utilization:.1f}% GPU")
        
        # Stop if we've hit GPU utilization target
        if result.gpu_utilization >= target_gpu_util:
            print(f"\nStopping: GPU utilization target reached")
            break
    
    print("\n")
    print_results_table(results)
    
    if output_file:
        save_results(results, output_file)

        # Save detailed IO
        output_dir = os.path.dirname(output_file)
        if not output_dir:
            output_dir = "."
        os.makedirs(output_dir, exist_ok=True)
        io_file = os.path.join(output_dir, "detailed_io.json")
        with open(io_file, 'w') as f:
            json.dump({
                "model": model,
                "test_name": "Concurrency Scaling",
                "timestamp": datetime.now().isoformat(),
                "detailed_io": all_detailed_io
            }, f, indent=2)
        print(f"Detailed I/O saved to: {io_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Concurrency Scaling Benchmark")
    parser.add_argument("--model", type=str, required=True, help="Model name to test")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="vLLM API URL")
    parser.add_argument("--concurrency", type=str, default="2,4,6,10,20,30", 
                        help="Comma-separated concurrency levels")
    parser.add_argument("--requests-per-worker", type=int, default=20, help="Requests per worker")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max tokens per response")
    parser.add_argument("--target-gpu-util", type=float, default=95.0, help="Target GPU utilization %")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file")
    
    args = parser.parse_args()
    
    concurrency_levels = [int(x.strip()) for x in args.concurrency.split(',')]
    
    client = BenchmarkClient(base_url=args.url)
    
    if not client.check_health():
        print("Error: vLLM server is not responding. Please start the server first.")
        sys.exit(1)
    
    run_concurrency_scaling_benchmark(
        client=client,
        model=args.model,
        concurrency_levels=concurrency_levels,
        requests_per_worker=args.requests_per_worker,
        max_tokens=args.max_tokens,
        target_gpu_util=args.target_gpu_util,
        output_file=args.output
    )


if __name__ == "__main__":
    main()
