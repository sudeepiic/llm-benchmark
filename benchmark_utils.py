#!/usr/bin/env python3
"""
vLLM Benchmark Utilities
Common utilities for benchmarking vLLM models
"""

import json
import time
import statistics
import subprocess
import requests
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@dataclass
class BenchmarkResult:
    """Stores results from a benchmark run"""
    test_name: str
    model: str
    timestamp: str
    concurrency: int = 1
    context_length: int = 0
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_time_seconds: float = 0.0
    requests_per_second: float = 0.0
    tokens_per_second: float = 0.0
    input_tps: float = 0.0
    output_tps: float = 0.0
    latency_mean_ms: float = 0.0
    latency_median_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_p99_ms: float = 0.0
    ttft_mean_ms: float = 0.0  # Time to first token
    ttft_median_ms: float = 0.0
    ttft_p95_ms: float = 0.0
    tpot_mean_ms: float = 0.0  # Time per output token
    tpot_median_ms: float = 0.0
    gpu_utilization: float = 0.0
    gpu_memory_used_gb: float = 0.0
    error_messages: List[str] = field(default_factory=list)


class BenchmarkClient:
    """Client for making requests to vLLM API"""
    
    def __init__(self, base_url: str = "http://localhost:8000", api_key: str = "not-needed"):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        })
    
    def check_health(self) -> bool:
        """Check if server is healthy"""
        # Try different common health endpoints
        base = self.base_url.rstrip('/')
        if base.endswith('/v1'):
            base = base[:-3]
            
        endpoints = [
            f"{base}/health",      # vLLM
            f"{base}/v1/models",   # llama-cpp / general OpenAI
            f"{base}/models"       # Alternative
        ]
        
        for url in endpoints:
            try:
                response = self.session.get(url, timeout=2)
                if response.status_code == 200:
                    return True
            except Exception:
                continue
        return False
    
    def get_models(self) -> List[str]:
        """Get available models"""
        try:
            response = self.session.get(f"{self.base_url}/v1/models", timeout=10)
            response.raise_for_status()
            data = response.json()
            return [m['id'] for m in data.get('data', [])]
        except Exception as e:
            print(f"Error getting models: {e}")
            return []
    
    def chat_completion(
        self,
        model: str,
        messages: List[Dict],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stream: bool = False
    ) -> Tuple[Optional[Dict], float, float, float]:
        """
        Make a chat completion request
        Returns: (response, latency_ms, ttft_ms, tpot_ms)
        """
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream
        }
        
        # Only add stream_options for streaming requests
        if stream:
            payload["stream_options"] = {"include_usage": True}

        start_time = time.perf_counter()
        ttft = None
        first_token_received = False

        try:
            if stream:
                response_text = ""
                token_times = []
                prompt_tokens = 0
                completion_tokens = 0
                with self.session.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                    stream=True,
                    timeout=300
                ) as r:
                    r.raise_for_status()
                    for line in r.iter_lines():
                        if line:
                            line = line.decode('utf-8')
                            if line.startswith('data: '):
                                data = line[6:]
                                if data == '[DONE]':
                                    break
                                try:
                                    chunk = json.loads(data)
                                    if not first_token_received and chunk.get('choices'):
                                        ttft = (time.perf_counter() - start_time) * 1000
                                        first_token_received = True
                                    if chunk.get('choices') and chunk['choices'][0].get('delta', {}).get('content'):
                                        token_times.append(time.perf_counter())
                                        response_text += chunk['choices'][0]['delta']['content']
                                    # Capture usage from final chunk
                                    if chunk.get('usage'):
                                        prompt_tokens = chunk['usage'].get('prompt_tokens', 0)
                                        completion_tokens = chunk['usage'].get('completion_tokens', 0)
                                except json.JSONDecodeError:
                                    continue

                latency = (time.perf_counter() - start_time) * 1000
                tpot = None
                if len(token_times) > 1:
                    intervals = [token_times[i+1] - token_times[i] for i in range(len(token_times)-1)]
                    tpot = statistics.mean(intervals) * 1000
                
                # If no usage from stream, estimate from text
                if completion_tokens == 0:
                    completion_tokens = len(response_text.split()) * 1.3  # Estimate
                
                return {
                    "text": response_text, 
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens
                    }
                }, latency, ttft, tpot
            else:
                response = self.session.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                    timeout=300
                )
                response.raise_for_status()
                latency = (time.perf_counter() - start_time) * 1000
                result = response.json()
                ttft = latency  # For non-streaming, TTFT ≈ latency
                tpot = None
                if result.get('usage', {}).get('completion_tokens', 0) > 0:
                    tpot = latency / result['usage']['completion_tokens']
                return result, latency, ttft, tpot

        except Exception as e:
            print(f"Error in chat_completion: {e}")
            return None, (time.perf_counter() - start_time) * 1000, None, None
    
    def completion(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        stream: bool = False
    ) -> Tuple[Optional[Dict], float, float, float]:
        """Make a completion request (non-chat)"""
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream
        }
        
        start_time = time.perf_counter()
        
        try:
            response = self.session.post(
                f"{self.base_url}/v1/completions",
                json=payload,
                timeout=300
            )
            response.raise_for_status()
            latency = (time.perf_counter() - start_time) * 1000
            result = response.json()
            ttft = latency
            tpot = None
            if result.get('usage', {}).get('completion_tokens', 0) > 0:
                tpot = latency / result['usage']['completion_tokens']
            return result, latency, ttft, tpot
        except Exception as e:
            return None, (time.perf_counter() - start_time) * 1000, None, None


def get_gpu_stats() -> Tuple[float, float]:
    """Get GPU utilization and memory usage using nvidia-smi"""
    try:
        result = subprocess.run(
            [
                'nvidia-smi',
                '--query-gpu=utilization.gpu,memory.used',
                '--format=csv,nounits,noheader'
            ],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            if lines:
                parts = lines[0].split(', ')
                utilization = float(parts[0])
                memory_mb = float(parts[1])
                return utilization, memory_mb / 1024  # Convert to GB
    except Exception as e:
        print(f"Warning: Could not get GPU stats: {e}")
    return 0.0, 0.0


def generate_context_tokens(num_tokens: int) -> str:
    """Generate a context string of approximately num_tokens tokens"""
    # Average English word is ~1.3 tokens
    words_needed = int(num_tokens / 1.3)
    
    # Sample text to repeat
    sample_text = """
    The quick brown fox jumps over the lazy dog. This is a sample sentence used for 
    generating context tokens for benchmarking purposes. The performance of language 
    models is typically measured in tokens per second for both input processing and 
    output generation. Context length significantly impacts both latency and throughput.
    """
    
    words_in_sample = len(sample_text.split())
    repetitions = max(1, words_needed // words_in_sample)
    
    return (sample_text * repetitions).strip()[:int(num_tokens * 4)]  # Rough estimate


def calculate_percentile(values: List[float], percentile: float) -> float:
    """Calculate percentile of a list of values"""
    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = int(len(sorted_values) * percentile / 100)
    return sorted_values[min(index, len(sorted_values) - 1)]


def save_results(results: List[BenchmarkResult], output_file: str):
    """Save benchmark results to JSON file"""
    data = [asdict(r) for r in results]
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Results saved to: {output_file}")


def load_results(input_file: str) -> List[BenchmarkResult]:
    """Load benchmark results from JSON file"""
    with open(input_file, 'r') as f:
        data = json.load(f)
    return [BenchmarkResult(**d) for d in data]


def print_results_table(results: List[BenchmarkResult]):
    """Print benchmark results in a formatted table"""
    if not results:
        print("No results to display")
        return
    
    print("\n" + "="*120)
    print("BENCHMARK RESULTS")
    print("="*120)
    
    for r in results:
        print(f"\nTest: {r.test_name}")
        print(f"Model: {r.model}")
        print(f"Time: {r.timestamp}")
        print(f"Concurrency: {r.concurrency} | Context: {r.context_length}")
        print(f"Requests: {r.successful_requests}/{r.total_requests} successful")
        print(f"Throughput: {r.tokens_per_second:.2f} tokens/s ({r.requests_per_second:.2f} req/s)")
        print(f"Output TPS: {r.output_tps:.2f} | Input TPS: {r.input_tps:.2f}")
        print(f"Latency (ms): mean={r.latency_mean_ms:.1f} median={r.latency_median_ms:.1f} p95={r.latency_p95_ms:.1f} p99={r.latency_p99_ms:.1f}")
        print(f"TTFT (ms): mean={r.ttft_mean_ms:.1f} median={r.ttft_median_ms:.1f} p95={r.ttft_p95_ms:.1f}")
        if r.tpot_mean_ms:
            print(f"TPOT (ms): mean={r.tpot_mean_ms:.1f} median={r.tpot_median_ms:.1f}")
        print(f"GPU: {r.gpu_utilization:.1f}% util | {r.gpu_memory_used_gb:.1f} GB used")
        if r.error_messages:
            print(f"Errors: {len(r.error_messages)}")
    
    print("\n" + "="*120)


if __name__ == "__main__":
    # Quick test
    client = BenchmarkClient()
    print("Checking vLLM server health...")
    if client.check_health():
        print("✓ Server is healthy")
        models = client.get_models()
        print(f"Available models: {models}")
    else:
        print("✗ Server not responding")
