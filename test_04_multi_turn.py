#!/usr/bin/env python3
"""
Test 4: Multi-turn Conversation Performance
Measure TPS and latency with increasing conversation length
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


CONVERSATION_TURNS = [1, 3, 5, 10, 15, 20]
CONCURRENCY_LEVELS = [2, 4, 6, 10, 20, 30]

# Conversation starter topics
CONVERSATION_TOPICS = [
    ["Tell me about machine learning.", "What are neural networks?", "How do they learn?", "What is backpropagation?", "Explain gradient descent."],
    ["What is climate change?", "What causes it?", "What are the effects?", "How can we reduce it?", "What is renewable energy?"],
    ["Tell me about space exploration.", "What is the ISS?", "Who are the major players?", "What is the Artemis program?", "What about Mars colonization?"],
    ["What is blockchain?", "How does cryptocurrency work?", "What is Bitcoin?", "What are smart contracts?", "Explain DeFi."],
    ["Tell me about human biology.", "How does the heart work?", "What is the nervous system?", "How do muscles grow?", "What is metabolism?"],
]


def build_conversation(turns: int, topic_index: int) -> list:
    """Build a multi-turn conversation"""
    topic = CONVERSATION_TOPICS[topic_index % len(CONVERSATION_TOPICS)]
    messages = []

    for i in range(turns):
        prompt = topic[i % len(topic)]
        if i >= len(topic):
            cycle = i // len(topic) + 1
            prompt = f"{prompt} Please continue and go one level deeper for step {cycle}."
        messages.append({"role": "user", "content": prompt})
        if i < turns - 1:
            messages.append({"role": "assistant", "content": f"This is a simulated response to turn {i+1}. " * 10})
    
    return messages


def run_multi_turn_test(
    client: BenchmarkClient,
    model: str,
    turns: int,
    concurrency: int,
    num_conversations: int,
    max_tokens: int,
    target_gpu_util: float = 95.0
) -> BenchmarkResult:
    """Run multi-turn conversation test"""
    
    print(f"\n  Testing: turns={turns}, concurrency={concurrency}")
    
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
    
    request_counter = [0]

    def worker(worker_id: int):
        local_client = BenchmarkClient(base_url=client.base_url)
        results = []
        local_io = []
        
        for i in range(num_conversations // concurrency + 1):
            if len(results) >= num_conversations // concurrency + 1:
                break
                
            topic_index = (worker_id + i) % len(CONVERSATION_TOPICS)
            messages = build_conversation(turns, topic_index)
            
            if not messages:
                continue
            
            response, latency, ttft, tpot = local_client.chat_completion(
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
                response_content = ""
                if response.get('choices'):
                    response_content = response['choices'][0].get('message', {}).get('content', '')
                if output_tokens == 0 and response.get('choices'):
                    output_tokens = max(1, int(len(response_content.split()) * 1.3))
            else:
                response_content = ""

            request_counter[0] += 1
            req_id = request_counter[0]
            if len(local_io) < 3 and response is not None:
                local_io.append({
                    "request_id": req_id,
                    "test_name": "Multi-turn Conversation",
                    "concurrency": concurrency,
                    "context_length": turns,
                    "input": json.dumps(messages, ensure_ascii=True, indent=2)[:1000],
                    "output": response_content,
                    "output_tokens": output_tokens,
                    "latency_ms": round(latency, 2)
                })
            
            results.append({
                'success': response is not None,
                'latency': latency,
                'ttft': ttft,
                'tpot': tpot,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens
            })
            
            time.sleep(0.1)
        
        return results, local_io
    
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
    
    total_tokens = input_tokens + output_tokens
    
    return BenchmarkResult(
        test_name="Multi-turn Conversation",
        model=model,
        timestamp=datetime.now().isoformat(),
        concurrency=concurrency,
        context_length=turns,  # Using context_length field for turns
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
    ), detailed_io


def run_multi_turn_benchmark(
    client: BenchmarkClient,
    model: str,
    conversation_turns: list = None,
    concurrency_levels: list = None,
    num_conversations: int = 50,
    max_tokens: int = 256,
    target_gpu_util: float = 95.0,
    output_file: str = None
) -> list:
    """Run full multi-turn conversation benchmark"""
    
    if conversation_turns is None:
        conversation_turns = CONVERSATION_TURNS
    if concurrency_levels is None:
        concurrency_levels = CONCURRENCY_LEVELS
    
    print(f"\n{'='*60}")
    print("MULTI-TURN CONVERSATION PERFORMANCE TEST")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print(f"Conversation turns: {conversation_turns}")
    print(f"Concurrency levels: {concurrency_levels}")
    print(f"Total conversations: {num_conversations}")
    print(f"Max tokens: {max_tokens}")
    print(f"Target GPU utilization: {target_gpu_util}%")
    
    results = []
    all_detailed_io = []
    gpu_limit_reached = False
    
    for turns in conversation_turns:
        if gpu_limit_reached:
            break
            
        print(f"\n{'─'*40}")
        print(f"Conversation Turns: {turns}")
        print(f"{'─'*40}")
        
        for concurrency in concurrency_levels:
            result, detailed_io = run_multi_turn_test(
                client=client,
                model=model,
                turns=turns,
                concurrency=concurrency,
                num_conversations=num_conversations,
                max_tokens=max_tokens,
                target_gpu_util=target_gpu_util
            )
            results.append(result)
            all_detailed_io.extend(detailed_io)
            
            print(f"    Conc={concurrency}: {result.output_tps:6.2f} TPS, "
                  f"{result.latency_median_ms:7.1f} ms latency, "
                  f"{result.gpu_utilization:5.1f}% GPU")
            
            if result.gpu_utilization >= target_gpu_util:
                print(f"    ⚠ GPU utilization target reached for turns={turns}")
                gpu_limit_reached = True
                break
    
    print("\n")
    print_results_table(results)
    
    if output_file:
        save_results(results, output_file)
        output_dir = os.path.dirname(output_file)
        if not output_dir:
            output_dir = "."
        os.makedirs(output_dir, exist_ok=True)
        io_file = os.path.join(output_dir, "detailed_io.json")
        with open(io_file, 'w') as f:
            json.dump({
                "model": model,
                "test_name": "Multi-turn Conversation",
                "timestamp": datetime.now().isoformat(),
                "detailed_io": all_detailed_io
            }, f, indent=2)
        print(f"Detailed I/O saved to: {io_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Multi-turn Conversation Benchmark")
    parser.add_argument("--model", type=str, required=True, help="Model name to test")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="vLLM API URL")
    parser.add_argument("--turns", type=str, default="1,3,5,10,15,20", 
                        help="Comma-separated conversation turn counts")
    parser.add_argument("--concurrency", type=str, default="2,4,6,10,20,30", 
                        help="Comma-separated concurrency levels")
    parser.add_argument("--conversations", type=int, default=50, help="Total conversations to test")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max tokens per response")
    parser.add_argument("--target-gpu-util", type=float, default=95.0, help="Target GPU utilization %")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file")
    
    args = parser.parse_args()
    
    conversation_turns = [int(x.strip()) for x in args.turns.split(',')]
    concurrency_levels = [int(x.strip()) for x in args.concurrency.split(',')]
    
    client = BenchmarkClient(base_url=args.url)
    
    if not client.check_health():
        print("Error: vLLM server is not responding. Please start the server first.")
        sys.exit(1)
    
    run_multi_turn_benchmark(
        client=client,
        model=args.model,
        conversation_turns=conversation_turns,
        concurrency_levels=concurrency_levels,
        num_conversations=args.conversations,
        max_tokens=args.max_tokens,
        target_gpu_util=args.target_gpu_util,
        output_file=args.output
    )


if __name__ == "__main__":
    main()
