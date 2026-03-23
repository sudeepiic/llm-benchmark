#!/usr/bin/env python3
"""
Benchmark local base and fine-tuned models on the real-estate sentiment dataset.
"""

import argparse
import importlib.metadata
import json
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


LABEL_RE = re.compile(r"\b(positive|negative|neutral)\b", re.IGNORECASE)
INST_RE = re.compile(r"<s>\s*\[INST\](.*?)\[/INST\]", re.DOTALL)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark local base and LoRA models on testingdataset.jsonl."
    )
    parser.add_argument(
        "--matrix",
        default="/home/syd/vllm-benchmarks/local_model_matrix.json",
    )
    parser.add_argument(
        "--test-file",
        default="/home/syd/testingdataset.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/syd/vllm-benchmarks/benchmark_results/local_sentiment",
    )
    parser.add_argument("--model-ids", default="")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--progress-every", type=int, default=10)
    return parser.parse_args()


def extract_label(text):
    match = LABEL_RE.search(text or "")
    return match.group(1).capitalize() if match else "Unknown"


def load_dataset(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            expected = extract_label(row.get("expected", ""))
            if expected == "Unknown":
                continue
            match = INST_RE.search(row.get("input", ""))
            prompt = match.group(1).strip() if match else row.get("input", "").strip()
            rows.append(
                {
                    "line": line_number,
                    "prompt": prompt,
                    "expected": expected,
                    "raw_input": row.get("input", ""),
                }
            )
    return rows


def load_matrix(path, selected_ids):
    matrix = json.loads(Path(path).read_text(encoding="utf-8"))
    if not selected_ids:
        return matrix
    wanted = {item.strip() for item in selected_ids.split(",") if item.strip()}
    return [item for item in matrix if item["id"] in wanted]


def build_quant_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=(
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        ),
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )


def get_runtime_metadata():
    metadata = {
        "backend": "transformers",
        "runner": "benchmark_local_models.py",
        "software": {},
    }
    for package in ("torch", "transformers", "peft", "bitsandbytes"):
        try:
            metadata["software"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    if torch.cuda.is_available():
        try:
            metadata["gpu"] = {
                "name": torch.cuda.get_device_name(0),
                "count": torch.cuda.device_count(),
            }
        except Exception:  # noqa: BLE001
            pass
    return metadata


def load_model(entry):
    tokenizer = AutoTokenizer.from_pretrained(
        entry["tokenizer_source"],
        local_files_only=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "local_files_only": True,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if entry.get("load_in_4bit", False):
        model_kwargs["quantization_config"] = build_quant_config()
    else:
        model_kwargs["torch_dtype"] = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )

    model = AutoModelForCausalLM.from_pretrained(entry["base_model"], **model_kwargs)
    if entry["kind"] == "adapter":
        model = PeftModel.from_pretrained(
            model,
            entry["adapter_dir"],
            local_files_only=True,
        )
    model.eval()
    return model, tokenizer


def run_single_model(entry, dataset, args):
    print(f"\n{'=' * 80}")
    print(f"Benchmarking: {entry['label']}")
    print(f"{'=' * 80}")

    model, tokenizer = load_model(entry)

    system_prompt = (
        "You are a real-estate sentiment classifier. "
        "Read the user content and return exactly one line in this format: "
        "'Sentiment: Positive' or 'Sentiment: Neutral' or 'Sentiment: Negative'. "
        "Do not add any explanation."
    )

    results = []
    correct = 0
    predicted_counts = Counter()
    expected_counts = Counter()
    start_time = time.perf_counter()

    for index, row in enumerate(dataset, start=1):
        expected_counts[row["expected"]] += 1
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": row["prompt"]},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_seq_length,
        ).to(model.device)

        item_start = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        latency_ms = (time.perf_counter() - item_start) * 1000
        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()
        predicted = extract_label(generated)
        predicted_counts[predicted] += 1
        is_correct = predicted == row["expected"]
        correct += int(is_correct)
        results.append(
            {
                "line": row["line"],
                "expected": row["expected"],
                "predicted": predicted,
                "correct": is_correct,
                "latency_ms": latency_ms,
                "generated": generated,
            }
        )

        if args.progress_every > 0 and (
            index % args.progress_every == 0 or index == len(dataset)
        ):
            print(
                f"{index}/{len(dataset)} expected={row['expected']} predicted={predicted} correct={is_correct}"
            )

    total_runtime = time.perf_counter() - start_time
    accuracy = correct / len(dataset) if dataset else 0.0
    summary = {
        "model_id": entry["id"],
        "label": entry["label"],
        "family": entry["family"],
        "kind": entry["kind"],
        "notes": entry.get("notes", ""),
        "timestamp": datetime.now().isoformat(),
        "labeled_rows": len(dataset),
        "correct": correct,
        "accuracy": accuracy,
        "max_new_tokens": args.max_new_tokens,
        "max_seq_length": args.max_seq_length,
        "runtime_seconds": total_runtime,
        "avg_latency_ms": (
            sum(item["latency_ms"] for item in results) / len(results) if results else 0.0
        ),
        "expected_counts": dict(expected_counts),
        "predicted_counts": dict(predicted_counts),
        "wrong": [item for item in results if not item["correct"]],
        "all_results": results,
        "runtime_metadata": get_runtime_metadata(),
    }

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main():
    args = parse_args()
    dataset = load_dataset(args.test_file)
    matrix = load_matrix(args.matrix, args.model_ids)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_manifest = []
    for entry in matrix:
        try:
            summary = run_single_model(entry, dataset, args)
            result_path = output_dir / f"{entry['id']}.json"
            result_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            run_manifest.append(
                {
                    "model_id": entry["id"],
                    "label": entry["label"],
                    "result_file": str(result_path),
                    "accuracy": summary["accuracy"],
                }
            )
        except Exception as exc:  # noqa: BLE001
            error_payload = {
                "model_id": entry["id"],
                "label": entry["label"],
                "timestamp": datetime.now().isoformat(),
                "error": repr(exc),
            }
            result_path = output_dir / f"{entry['id']}.error.json"
            result_path.write_text(json.dumps(error_payload, indent=2), encoding="utf-8")
            run_manifest.append(
                {
                    "model_id": entry["id"],
                    "label": entry["label"],
                    "result_file": str(result_path),
                    "error": repr(exc),
                }
            )
            print(f"FAILED: {entry['label']} -> {exc}")

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    print(f"\nSaved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
