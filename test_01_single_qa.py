#!/usr/bin/env python3
"""
Test 1: Single Q&A Performance
Measure TPS and latency for a single request
"""

import argparse
import sys
import os
import json
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_utils import (
    BenchmarkClient, BenchmarkResult, get_gpu_stats,
    calculate_percentile, print_results_table, save_results
)


# Sample questions for testing
SINGLE_QUESTIONS = [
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
]


def run_single_qa_benchmark(
    client: BenchmarkClient,
    model: str,
    num_requests: int = 50,
    max_tokens: int = 256,
    output_file: str = None
) -> tuple:
    """Run single Q&A benchmark"""
    
    print(f"\n{'='*60}")
    print("SINGLE Q&A PERFORMANCE TEST")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print(f"Requests: {num_requests}")
    print(f"Max tokens: {max_tokens}")
    print()
    
    latencies = []
    ttfts = []
    tpots = []
    input_tokens = 0
    output_tokens = 0
    successful = 0
    failed = 0
    errors = []
    
    # Store detailed IO for verification
    detailed_io = []
    
    # Sample GPU stats at start and end
    gpu_util_start, gpu_mem_start = get_gpu_stats()
    start_time = datetime.now()

    for i in range(num_requests):
        question = SINGLE_QUESTIONS[i % len(SINGLE_QUESTIONS)]
        messages = [{"role": "user", "content": question}]

        # Use non-streaming for accurate token counts
        response, latency, ttft, tpot = client.chat_completion(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            stream=False
        )

        if response:
            successful += 1
            latencies.append(latency)
            if ttft:
                ttfts.append(ttft)
            if tpot:
                tpots.append(tpot)

            usage = response.get('usage', {})
            prompt_tokens = usage.get('prompt_tokens', 0)
            completion_tokens = usage.get('completion_tokens', 0)
            
            # Fallback: estimate from response if no usage data
            if completion_tokens == 0 and response.get('choices'):
                content = response['choices'][0].get('message', {}).get('content', '')
                completion_tokens = max(1, len(content.split()) * 1.3)
            
            input_tokens += prompt_tokens
            output_tokens += completion_tokens
            
            # Get response content
            response_content = ""
            if response.get('choices'):
                response_content = response['choices'][0].get('message', {}).get('content', '')
            
            # Store detailed IO
            detailed_io.append({
                "request_id": i + 1,
                "test_name": "Single Q&A Performance",
                "input": question,
                "output": response_content,
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
                "latency_ms": round(latency, 2),
                "ttft_ms": round(ttft, 2) if ttft else None,
                "tpot_ms": round(tpot, 2) if tpot else None
            })

            elapsed = (datetime.now() - start_time).total_seconds()
            current_tps = output_tokens / elapsed if elapsed > 0 else 0
            print(f"\rProgress: {i+1}/{num_requests} ({(i+1)/num_requests*100:.1f}%) | Out Tokens: {output_tokens} | TPS: {current_tps:.1f}", end='', flush=True)
        else:
            failed += 1
            errors.append(f"Request {i+1} failed")
            print(f"\rRequest {i+1} failed", flush=True)

    # Sample GPU stats at end
    gpu_util_end, gpu_mem_end = get_gpu_stats()
    total_time = (datetime.now() - start_time).total_seconds()
    
    # Ensure we have a valid total_time
    if total_time < 0.001:
        total_time = sum(latencies) / 1000.0

    # Calculate statistics
    result = BenchmarkResult(
        test_name="Single Q&A Performance",
        model=model,
        timestamp=datetime.now().isoformat(),
        concurrency=1,
        total_requests=num_requests,
        successful_requests=successful,
        failed_requests=failed,
        total_input_tokens=input_tokens,
        total_output_tokens=output_tokens,
        total_time_seconds=total_time,
        requests_per_second=successful / total_time if total_time > 0 else 0,
        tokens_per_second=(input_tokens + output_tokens) / total_time if total_time > 0 else 0,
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
        gpu_utilization=max(gpu_util_start, gpu_util_end),
        gpu_memory_used_gb=max(gpu_mem_start, gpu_mem_end),
        error_messages=errors[:10]
    )

    print("\n")
    print_results_table([result])

    if output_file:
        save_results([result], output_file)

        # Save detailed IO to separate file
        output_dir = os.path.dirname(output_file)
        if not output_dir:
            output_dir = "."
        os.makedirs(output_dir, exist_ok=True)
        io_file = os.path.join(output_dir, "detailed_io.json")
        with open(io_file, 'w') as f:
            json.dump({
                "model": model,
                "test_name": "Single Q&A Performance",
                "timestamp": result.timestamp,
                "total_requests": successful,
                "detailed_io": detailed_io
            }, f, indent=2)
        print(f"Detailed I/O saved to: {io_file}")

    return result, detailed_io


def main():
    parser = argparse.ArgumentParser(description="Single Q&A Performance Benchmark")
    parser.add_argument("--model", type=str, required=True, help="Model name to test")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="vLLM API URL")
    parser.add_argument("--requests", type=int, default=50, help="Number of requests")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max tokens per response")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file")

    args = parser.parse_args()

    client = BenchmarkClient(base_url=args.url)

    if not client.check_health():
        print("Error: vLLM server is not responding. Please start the server first.")
        sys.exit(1)

    run_single_qa_benchmark(
        client=client,
        model=args.model,
        num_requests=args.requests,
        max_tokens=args.max_tokens,
        output_file=args.output
    )


if __name__ == "__main__":
    main()
