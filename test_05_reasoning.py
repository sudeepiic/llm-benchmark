#!/usr/bin/env python3
"""
Test 5: Reasoning Benchmark
Evaluate performance on reasoning-heavy tasks with structured evaluation
"""

import argparse
import sys
import os
import re
import json
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_utils import (
    BenchmarkClient, BenchmarkResult, get_gpu_stats,
    calculate_percentile, print_results_table, save_results
)


# Structured reasoning prompts with evaluation criteria
REASONING_PROMPTS = [
    # Basic Reasoning (6 prompts)
    {
        "id": "math_1",
        "category": "math",
        "evaluation_type": "numeric",
        "expected_answer": "24",
        "prompt": "Solve this carefully and return only the final answer in the form \"FINAL: <value>\".\nA bakery sells muffins in boxes of 6 and 8.\nA customer buys 3 boxes of 6 and 2 boxes of 8.\nShe gives 10 muffins away.\nHow many muffins does she have left?"
    },
    {
        "id": "math_2",
        "category": "math",
        "evaluation_type": "numeric",
        "expected_answer": "64",
        "prompt": "Solve this word problem and return only \"FINAL: <value>\".\nA train travels 180 km in 3 hours, then 140 km in 2 hours.\nWhat is the average speed over the whole trip in km/h?"
    },
    {
        "id": "logic_1",
        "category": "logic",
        "evaluation_type": "exact_match",
        "expected_answer": "B",
        "prompt": "Answer with only \"FINAL: <letter>\".\nThree boxes are labeled:\nA: \"Gold is in box A\"\nB: \"Gold is not in box B\"\nC: \"Gold is in box A\"\nExactly one statement is true.\nWhich box contains the gold? (A, B, or C)"
    },
    {
        "id": "logic_2",
        "category": "logic",
        "evaluation_type": "exact_match",
        "expected_answer": "Wednesday",
        "prompt": "Return only \"FINAL: <day>\".\nIf yesterday was two days before Thursday, what day is today?"
    },
    {
        "id": "reasoning_chain_1",
        "category": "reasoning_chain",
        "evaluation_type": "numeric",
        "expected_answer": "5.5",
        "prompt": "Work step by step internally, but output only \"FINAL: <value>\".\nStart with 3.\nDouble it.\nAdd 7.\nDivide by 2.\nSubtract 1.\nWhat is the final result?"
    },
    {
        "id": "reasoning_chain_2",
        "category": "reasoning_chain",
        "evaluation_type": "numeric",
        "expected_answer": "5",
        "prompt": "Output only \"FINAL: <value>\".\nIn a group of 14 people, 5 are engineers and 4 are designers.\nThe rest are analysts.\nHow many analysts are there?"
    },
    # Advanced Reasoning (15 prompts)
    {
        "id": "adv_01_strawberry_r_count",
        "category": "advanced_perception",
        "evaluation_type": "manual_review",
        "expected_answer": "3",
        "prompt": "How many r's are in the word \"strawberry\"?"
    },
    {
        "id": "adv_02_indirect_affordability",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Price sensitivity / affordability concern.",
        "prompt": "\"I really liked the product, but I'd have to think twice before spending that much right now.\"\nQuestion: What issue does this sentence most likely indicate?"
    },
    {
        "id": "adv_03_budget_constraint",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Budget limitation / pricing justification concern.",
        "prompt": "\"For companies our size, something in this price range is difficult to justify.\"\nQuestion: Identify the underlying concern expressed in this statement."
    },
    {
        "id": "adv_04_multi_intent_commitment",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Cost concern and onboarding/implementation effort concern.",
        "prompt": "\"The product itself seems good, but between the subscription fee and the onboarding time, it's a bit of a commitment.\"\nQuestion: What issues are being suggested here?"
    },
    {
        "id": "adv_05_soft_rejection_budget_timing",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Current budget not available; deferred purchase.",
        "prompt": "\"We'll probably revisit this later in the year once budgets open up.\"\nQuestion: What underlying issue or constraint is implied?"
    },
    {
        "id": "adv_06_hidden_support_complaint",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Slow/no support response.",
        "prompt": "\"I sent a couple of messages last week but maybe your team is just really busy these days.\"\nQuestion: What problem is the user indirectly referring to?"
    },
    {
        "id": "adv_07_ux_vs_bug_ambiguity",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Likely product bug (dashboard reset/export issue), with some UX ambiguity.",
        "prompt": "\"I'm not sure if I'm doing something wrong, but the dashboard keeps resetting whenever I try to export the report.\"\nQuestion: What type of issue is most likely being described?"
    },
    {
        "id": "adv_08_delivery_ambiguity",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Late delivery / shipment delay.",
        "prompt": "\"We placed the order quite a while ago and were hoping to have it by now.\"\nQuestion: What concern does this sentence imply?"
    },
    {
        "id": "adv_09_hidden_usability_issue",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Discoverability/navigation usability issue.",
        "prompt": "\"It took me a while to figure out where the settings were.\"\nQuestion: What kind of product issue might this indicate?"
    },
    {
        "id": "adv_10_mixed_sentiment_pricing",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Positive product sentiment with pricing/cost concern.",
        "prompt": "\"Everything works great so far - just wish the monthly cost was a little lighter.\"\nQuestion: What issue category should this feedback fall under?"
    },
    {
        "id": "adv_11_feature_gap_vs_misunderstanding",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Potential missing CRM integration capability or discoverability/documentation gap.",
        "prompt": "\"Maybe I missed it somewhere, but I couldn't find a way to integrate it with our CRM.\"\nQuestion: What potential issue is being highlighted?"
    },
    {
        "id": "adv_12_scalability_concern",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Scalability/enterprise fit concern.",
        "prompt": "\"This works well for small teams, but I'm not sure how practical it would be for an organization of our size.\"\nQuestion: What concern is the user hinting at?"
    },
    {
        "id": "adv_13_indirect_performance_complaint",
        "category": "advanced_sentiment",
        "evaluation_type": "manual_review",
        "expected_answer": "Slow performance / high latency.",
        "prompt": "\"The reports eventually load, but sometimes I have enough time to grab coffee while waiting.\"\nQuestion: What problem does this sentence suggest?"
    },
    {
        "id": "adv_14_keyword_semantic_grouping",
        "category": "advanced_reasoning",
        "evaluation_type": "manual_review",
        "expected_answer": "Words grouped into: pricing/cost, performance/latency, reliability/bugs, usability/UX, support/responsiveness, delivery/logistics, integration/compatibility, scalability/capacity.",
        "prompt": "You are given a list of words that customers might use when describing different problems or concerns about a product or service.\n\nGroup the words into categories where the words have similar meaning or represent the same underlying issue.\n\nWord List:\nexpensive, costly, overpriced, pricey, unaffordable, budget, affordability, payment, fee, subscription, slow, lag, delay, sluggish, loading, crash, bug, glitch, error, failure, confusing, complicated, unclear, difficult, support, helpdesk, assistance, response, reply, shipment, delivery, dispatch, courier, late, integration, compatibility, connection, API, scaling, capacity, performance, speed, latency"
    },
    {
        "id": "adv_15_crossclimb_semantic_puzzle",
        "category": "advanced_reasoning",
        "evaluation_type": "manual_review",
        "expected_answer": "A valid 5-word 4-letter chain (e.g., HAT->CAT->BAT->BIT->STICK varies), each step one-letter apart.",
        "prompt": "Solve the following clues. Each answer is a four-letter English word, and each step changes only one letter from the previous word.\n\nClues:\n1. A four-letter word meaning a covering for your head.\n2. Change one letter to form a word meaning a small animal that chases mice.\n3. Change one letter to form a word meaning a flying mammal.\n4. Change one letter to form a word meaning a wooden stick or rod.\n\nProvide the sequence of words."
    },
]

CONCURRENCY_LEVELS = [1, 2, 4, 8]


def extract_final_answer(text: str) -> str:
    """Extract answer from 'FINAL: <value>' format"""
    if not text:
        return ""
    
    # Look for FINAL: pattern
    match = re.search(r'FINAL:\s*(\S+)', text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    # Fallback: return last line or number
    lines = text.strip().split('\n')
    if lines:
        return lines[-1].strip()
    return ""


def evaluate_answer(response_text: str, expected: str, eval_type: str) -> dict:
    """
    Evaluate response against expected answer
    Returns: dict with is_correct, extracted_answer, reasoning
    """
    extracted = extract_final_answer(response_text)
    
    is_correct = False
    reasoning = ""
    
    if eval_type == "manual_review":
        # For manual review, we can't auto-evaluate
        # Mark as needs_review and provide expected for comparison
        is_correct = None  # None means needs manual review
        reasoning = "Requires manual review. Compare extracted answer with expected."
    
    elif eval_type == "numeric":
        # Extract numbers from both
        expected_num = re.findall(r'\d+\.?\d*', expected)
        extracted_num = re.findall(r'\d+\.?\d*', extracted)
        
        if expected_num and extracted_num:
            is_correct = abs(float(expected_num[0]) - float(extracted_num[0])) < 0.01
            reasoning = f"Expected {expected}, got {extracted}"
        else:
            reasoning = f"Could not extract numeric answer. Response: {extracted[:100]}"
    
    elif eval_type == "exact_match":
        is_correct = extracted.lower() == expected.lower()
        reasoning = f"Expected '{expected}', got '{extracted}'"
    
    return {
        "is_correct": is_correct,
        "extracted_answer": extracted,
        "expected_answer": expected,
        "reasoning": reasoning,
        "evaluation_type": eval_type
    }


def run_reasoning_test(
    client: BenchmarkClient,
    model: str,
    concurrency: int,
    num_iterations: int,
    max_tokens: int,
    target_gpu_util: float = 95.0
) -> tuple:
    """Run reasoning benchmark test"""
    
    print(f"\n  Testing concurrency: {concurrency}")
    
    latencies = []
    ttfts = []
    tpots = []
    input_tokens = 0
    output_tokens = 0
    successful = 0
    failed = 0
    correct = 0
    errors = []
    category_results = {}
    detailed_io = []
    
    gpu_util_start, gpu_mem_start = get_gpu_stats()
    start_time = time.perf_counter()
    request_counter = [0]
    
    def worker(worker_id: int, prompt_list: list) -> list:
        local_client = BenchmarkClient(base_url=client.base_url)
        results = []
        local_io = []
        
        for prompt_data in prompt_list:
            request_counter[0] += 1
            req_id = request_counter[0]
            
            messages = [
                {"role": "system", "content": "You are a precise reasoning assistant. Follow instructions carefully and provide answers in the exact format requested."},
                {"role": "user", "content": prompt_data["prompt"]}
            ]
            
            response, latency, ttft, tpot = local_client.chat_completion(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.1,  # Low temp for consistent reasoning
                stream=False
            )
            
            answer_text = ""
            if response:
                answer_text = response.get('choices', [{}])[0].get('message', {}).get('content', '')
            
            # Evaluate answer
            eval_result = evaluate_answer(
                answer_text,
                prompt_data["expected_answer"],
                prompt_data["evaluation_type"]
            )
            
            # Get token counts
            input_tok = 0
            output_tok = 0
            if response:
                usage = response.get('usage', {})
                input_tok = usage.get('prompt_tokens', 0)
                output_tok = usage.get('completion_tokens', 0)
                if output_tok == 0 and answer_text:
                    output_tok = max(1, int(len(answer_text.split()) * 1.3))
            
            result = {
                'success': response is not None,
                'correct': eval_result['is_correct'],
                'category': prompt_data["category"],
                'prompt_id': prompt_data["id"],
                'latency': latency,
                'ttft': ttft,
                'tpot': tpot,
                'input_tokens': input_tok,
                'output_tokens': output_tok,
                'evaluation': eval_result
            }

            # Store sample IO (all for reasoning test)
            local_io.append({
                "request_id": req_id,
                "test_name": "Reasoning Benchmark",
                "prompt_id": prompt_data["id"],
                "category": prompt_data["category"],
                "input": prompt_data["prompt"],
                "output": answer_text,
                "expected": prompt_data["expected_answer"],
                "extracted": eval_result["extracted_answer"],
                "is_correct": eval_result["is_correct"],
                "evaluation_type": eval_result["evaluation_type"],
                "latency_ms": round(latency, 2)
            })
            
            results.append(result)
            time.sleep(0.05)
        
        return results, local_io
    
    # Distribute prompts among workers
    all_prompts = REASONING_PROMPTS * num_iterations
    
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        # Split prompts evenly
        chunk_size = (len(all_prompts) + concurrency - 1) // concurrency
        chunks = [all_prompts[i:i+chunk_size] for i in range(0, len(all_prompts), chunk_size)]
        
        futures = [executor.submit(worker, i, chunk) for i, chunk in enumerate(chunks)]
        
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

                        # Only count correctness for auto-evaluated items (not manual_review)
                        if r.get('correct') is not None:
                            if r['correct']:
                                correct += 1

                        cat = r['category']
                        if cat not in category_results:
                            category_results[cat] = {'total': 0, 'correct': 0, 'manual_review': 0}
                        category_results[cat]['total'] += 1
                        if r.get('correct') is True:
                            category_results[cat]['correct'] += 1
                        if r.get('evaluation', {}).get('evaluation_type') == 'manual_review':
                            category_results[cat]['manual_review'] += 1
                    else:
                        failed += 1
                detailed_io.extend(worker_io)
            except Exception as e:
                failed += 1
                errors.append(str(e))
    
    total_time = time.perf_counter() - start_time
    gpu_util_end, gpu_mem_end = get_gpu_stats()
    
    total_tokens = input_tokens + output_tokens
    accuracy = (correct / successful * 100) if successful > 0 else 0
    
    result = BenchmarkResult(
        test_name="Reasoning Benchmark",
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
    
    # Print category breakdown
    print(f"\n  Accuracy by category (auto-evaluated only):")
    for cat, stats in sorted(category_results.items()):
        auto_total = stats['total'] - stats['manual_review']
        if auto_total > 0:
            cat_acc = (stats['correct'] / auto_total * 100)
            print(f"    {cat}: {stats['correct']}/{auto_total} ({cat_acc:.1f}%) [{stats['manual_review']} manual review]")
        else:
            print(f"    {cat}: {stats['manual_review']} items (manual review)")

    # Calculate auto-evaluated accuracy
    auto_evaluated = sum(1 for io in detailed_io if io.get('is_correct') is not None)
    correct_auto = sum(1 for io in detailed_io if io.get('is_correct') is True)
    auto_accuracy = (correct_auto / auto_evaluated * 100) if auto_evaluated > 0 else 0
    
    print(f"\n  Overall (auto-evaluated): {correct_auto}/{auto_evaluated} ({auto_accuracy:.1f}%)")
    print(f"  Manual review items: {len(detailed_io) - auto_evaluated}")
    
    return result, detailed_io, category_results


def run_reasoning_benchmark(
    client: BenchmarkClient,
    model: str,
    concurrency_levels: list = None,
    num_iterations: int = 5,
    max_tokens: int = 512,
    target_gpu_util: float = 95.0,
    output_file: str = None
) -> list:
    """Run full reasoning benchmark"""
    
    if concurrency_levels is None:
        concurrency_levels = CONCURRENCY_LEVELS
    
    print(f"\n{'='*60}")
    print("REASONING BENCHMARK")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print(f"Prompt types: {len(REASONING_PROMPTS)}")
    print(f"Concurrency levels: {concurrency_levels}")
    print(f"Iterations: {num_iterations}")
    print(f"Max tokens: {max_tokens}")
    print(f"Target GPU utilization: {target_gpu_util}%")
    
    results = []
    all_detailed_io = []
    all_category_results = {}
    
    for concurrency in concurrency_levels:
        result, detailed_io, category_results = run_reasoning_test(
            client=client,
            model=model,
            concurrency=concurrency,
            num_iterations=num_iterations,
            max_tokens=max_tokens,
            target_gpu_util=target_gpu_util
        )
        results.append(result)
        all_detailed_io.extend(detailed_io)
        
        # Merge category results
        for cat, stats in category_results.items():
            if cat not in all_category_results:
                all_category_results[cat] = {'total': 0, 'correct': 0}
            all_category_results[cat]['total'] += stats['total']
            all_category_results[cat]['correct'] += stats['correct']
        
        print(f"\n  Concurrency {concurrency}: {result.output_tps:.2f} TPS, "
              f"{result.latency_median_ms:.1f} ms latency, "
              f"{result.gpu_utilization:.1f}% GPU")
        
        if result.gpu_utilization >= target_gpu_util:
            print(f"  ⚠ GPU utilization target reached")
            break
    
    print("\n")
    print_results_table(results)

    # Print overall accuracy summary
    print(f"\nACCURACY SUMMARY:")
    total_manual = sum(s.get('manual_review', 0) for s in all_category_results.values())
    total_all = sum(s['total'] for s in all_category_results.values())
    for cat, stats in sorted(all_category_results.items()):
        auto_total = stats['total'] - stats.get('manual_review', 0)
        if auto_total > 0:
            cat_acc = (stats['correct'] / auto_total * 100)
            print(f"  {cat}: {stats['correct']}/{auto_total} ({cat_acc:.1f}%) [{stats.get('manual_review', 0)} manual]")
        else:
            print(f"  {cat}: {stats.get('manual_review', 0)} items (manual review)")
    
    # Calculate overall auto-evaluated accuracy
    total_auto = total_all - total_manual
    total_correct = sum(s['correct'] for s in all_category_results.values())
    if total_auto > 0:
        print(f"  Overall (auto-evaluated): {total_correct}/{total_auto} ({total_correct/total_auto*100:.1f}%)")
    print(f"  Manual review items: {total_manual}")
    
    if output_file:
        save_results(results, output_file)
        
        # Save detailed IO with evaluation
        output_dir = os.path.dirname(output_file)
        if not output_dir:
            output_dir = "."
        os.makedirs(output_dir, exist_ok=True)
        io_file = os.path.join(output_dir, "detailed_io.json")
        with open(io_file, 'w') as f:
            json.dump({
                "model": model,
                "test_name": "Reasoning Benchmark",
                "timestamp": datetime.now().isoformat(),
                "total_requests": sum(r.total_requests for r in results),
                "overall_accuracy": f"{total_correct}/{total_all}",
                "category_accuracy": all_category_results,
                "detailed_io": all_detailed_io
            }, f, indent=2)
        print(f"\nDetailed I/O saved to: {io_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Reasoning Benchmark")
    parser.add_argument("--model", type=str, required=True, help="Model name to test")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="vLLM API URL")
    parser.add_argument("--concurrency", type=str, default="1,2,4,8", 
                        help="Comma-separated concurrency levels")
    parser.add_argument("--iterations", type=int, default=5, help="Iterations per prompt")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max tokens per response")
    parser.add_argument("--target-gpu-util", type=float, default=95.0, help="Target GPU utilization %")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file")
    
    args = parser.parse_args()
    
    concurrency_levels = [int(x.strip()) for x in args.concurrency.split(',')]
    
    client = BenchmarkClient(base_url=args.url)
    
    if not client.check_health():
        print("Error: vLLM server is not responding. Please start the server first.")
        sys.exit(1)
    
    run_reasoning_benchmark(
        client=client,
        model=args.model,
        concurrency_levels=concurrency_levels,
        num_iterations=args.iterations,
        max_tokens=args.max_tokens,
        target_gpu_util=args.target_gpu_util,
        output_file=args.output
    )


if __name__ == "__main__":
    main()
