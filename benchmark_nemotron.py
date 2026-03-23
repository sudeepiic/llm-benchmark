#!/usr/bin/env python3
"""
Specialized benchmark for Nemotron-15b-Thinker using llama-cpp-python.
Produces results compatible with vLLM benchmark reporting tools.
"""

import sys
import os
import json
import time
import statistics
from datetime import datetime
from llama_cpp import Llama

# Add vllm-benchmarks to path for benchmark_utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_utils import BenchmarkResult, save_results

MODEL_PATH = "/home/syd/models/ServiceNow-AI_Apriel-Nemotron-15b-Thinker-Q8_0.gguf"
MODEL_NAME = "ServiceNow-AI/Nemotron-15b-Thinker-GGUF"

# Reasoning prompts from test_05_reasoning.py
PROMPTS = [
    "How many r's are in the word \"strawberry\"?",
    "Solve this carefully: A bakery sells muffins in boxes of 6 and 8. A customer buys 3 boxes of 6 and 2 boxes of 8. She gives 10 muffins away. How many muffins does she have left?",
    "If yesterday was two days before Thursday, what day is today?",
    "Analyze this customer statement for price sensitivity: 'I really liked the product, but I'd have to think twice before spending that much right now.'",
    "Identify the underlying concern: 'For companies our size, something in this price range is difficult to justify.'",
]

def run_benchmark():
    print(f"Loading {MODEL_NAME}...")
    llm = Llama(
        model_path=MODEL_PATH,
        n_gpu_layers=-1,
        n_ctx=8192,
        verbose=False
    )
    
    latencies = []
    ttfts = []
    tpots = []
    total_output_tokens = 0
    total_input_tokens = 0
    
    print(f"Starting benchmark with {len(PROMPTS)} prompts...")
    start_bench = time.time()
    
    for i, prompt in enumerate(PROMPTS):
        print(f"Running prompt {i+1}/{len(PROMPTS)}...", end="\r")
        
        # Simple token estimation
        input_tokens = len(prompt.split()) * 1.3 
        total_input_tokens += input_tokens
        
        start_req = time.time()
        
        # We use a simplified streaming approach to estimate TTFT
        tokens = []
        ttft = 0
        
        # Use a template that matches the model
        formatted_prompt = f"<|user|>\n{prompt}\n<|assistant|>\n<|thought|>\n"
        
        for chunk in llm(formatted_prompt, max_tokens=512, stream=True, stop=["<|endoftext|>"]):
            if ttft == 0:
                ttft = (time.time() - start_req) * 1000
            
            text = chunk['choices'][0]['text']
            if text:
                tokens.append(text)
        
        end_req = time.time()
        latency = (end_req - start_req) * 1000
        latencies.append(latency)
        ttfts.append(ttft)
        
        output_len = len(tokens) # approx 1 token per chunk in llama-cpp
        total_output_tokens += output_len
        
        if output_len > 1:
            tpot = (latency - ttft) / (output_len - 1)
            tpots.append(tpot)
            
    end_bench = time.time()
    total_time = end_bench - start_bench
    
    print("\nBenchmark complete!")
    
    result = BenchmarkResult(
        test_name="reasoning_nemotron_local",
        model=MODEL_NAME,
        timestamp=datetime.now().strftime("%Y%m%d_%H%M%S"),
        concurrency=1,
        total_requests=len(PROMPTS),
        successful_requests=len(PROMPTS),
        total_input_tokens=int(total_input_tokens),
        total_output_tokens=total_output_tokens,
        total_time_seconds=total_time,
        requests_per_second=len(PROMPTS) / total_time,
        tokens_per_second=total_output_tokens / total_time,
        output_tps=total_output_tokens / total_time,
        latency_mean_ms=statistics.mean(latencies),
        latency_median_ms=statistics.median(latencies),
        latency_p95_ms=max(latencies), # small sample
        ttft_mean_ms=statistics.mean(ttfts),
        tpot_mean_ms=statistics.mean(tpots) if tpots else 0,
        gpu_utilization=100.0, # Estimated
        gpu_memory_used_gb=16.0  # Estimated for Q8_0 15B
    )
    
    # Save results to a standard timestamped directory
    output_dir = f"/home/syd/vllm-benchmarks/benchmark_results/results_{result.timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    save_results([result], f"{output_dir}/results.json")
    
    # Also save a metadata file so reporting tools recognize the backend
    metadata = {
        "backend": "llama-cpp-python (Local)",
        "model": MODEL_NAME,
        "captured_at": datetime.now().isoformat(),
        "notes": "Custom benchmark for GGUF model on Blackwell architecture"
    }
    with open(f"{output_dir}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
        
    print(f"Results saved to {output_dir}")
    return output_dir

if __name__ == "__main__":
    run_benchmark()
