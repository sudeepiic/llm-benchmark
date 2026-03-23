#!/usr/bin/env python3
"""
Generate one HTML report that combines local sentiment benchmarks and vLLM suite runs.
"""

import html
import json
import sys
from collections import defaultdict
from pathlib import Path


def load_matrix(matrix_path: Path):
    if not matrix_path.exists():
        return []
    return json.loads(matrix_path.read_text(encoding="utf-8"))


def build_model_aliases(matrix):
    aliases = {}
    for item in matrix:
        label = item.get("label") or item.get("id") or "Unknown"
        for key in ("id", "label", "base_model", "adapter_dir", "tokenizer_source"):
            value = item.get(key)
            if value:
                text = str(value).rstrip("/")
                if key != "base_model" or item.get("kind") == "base":
                    aliases[text] = label
                if key == "base_model" and item.get("kind") == "base":
                    aliases[Path(text).name] = label
                    if "/models--" in text and "/snapshots/" in text:
                        repo_part = text.split("/models--", 1)[1].split("/snapshots/", 1)[0]
                        repo_name = repo_part.replace("--", "/", 1).replace("--", "-")
                        aliases[repo_name] = label
                        aliases[repo_name.split("/")[-1]] = label
                    elif "/" in text:
                        aliases[text.split("/")[-1]] = label
    return aliases


def display_model_name(model_name, aliases):
    if not model_name:
        return "Unknown"
    model_text = str(model_name).rstrip("/")
    if model_text in aliases:
        return aliases[model_text]
    name = Path(model_text).name if "/" in model_text else model_text
    return aliases.get(name, name or model_text)


def load_dataset_lookup(dataset_path: Path):
    lookup = {}
    if not dataset_path.exists():
        return lookup

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            lookup[line_number] = {
                "input": row.get("input", ""),
                "expected": row.get("expected", ""),
            }
    return lookup


def load_local_results(results_dir: Path):
    results = []
    errors = []
    if not results_dir.exists():
        return results, errors

    for path in sorted(results_dir.glob("*.json")):
        if path.name == "manifest.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        data["artifact"] = str(path)
        if path.name.endswith(".error.json") or "error" in data:
            errors.append(data)
        else:
            results.append(data)
    return results, errors


def load_suite_runs(base_dir: Path):
    runs = []
    for result_dir in sorted(base_dir.glob("results_*")):
        run = {
            "name": result_dir.name,
            "path": str(result_dir),
            "results": [],
            "io_samples": [],
            "models": set(),
            "load_errors": [],
            "runtime_metadata": None,
        }

        for json_file in sorted(result_dir.glob("*.json")):
            try:
                payload = json.loads(json_file.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                run["load_errors"].append(f"{json_file.name}: {exc}")
                continue

            if json_file.name == "run_metadata.json":
                run["runtime_metadata"] = payload
                continue

            if json_file.name.startswith("detailed_io"):
                for io_item in payload.get("detailed_io", []):
                    sample = dict(io_item)
                    if payload.get("model") and not sample.get("model"):
                        sample["model"] = payload["model"]
                    sample["artifact"] = str(json_file)
                    run["io_samples"].append(sample)
                continue

            items = payload if isinstance(payload, list) else [payload]
            for item in items:
                entry = dict(item)
                entry["artifact"] = str(json_file)
                entry["run_name"] = result_dir.name
                run["results"].append(entry)
                if entry.get("model"):
                    run["models"].add(entry["model"])

        if run["results"] or run["io_samples"]:
            if len(run["models"]) == 1:
                raw_model_name = next(iter(run["models"]))
                for sample in run["io_samples"]:
                    sample.setdefault("model", raw_model_name)
            run["models"] = sorted(run["models"])
            runs.append(run)
    return runs


def build_family_rows(local_results):
    grouped = {}
    for item in local_results:
        family_key = item["family"]
        family = grouped.setdefault(family_key, {})
        family[item["kind"]] = item

    rows = []
    for family in sorted(grouped):
        base = grouped[family].get("base")
        adapter = grouped[family].get("adapter")
        delta = None
        if base and adapter:
            delta = adapter["accuracy"] - base["accuracy"]
        rows.append(
            {
                "family": family,
                "base": base,
                "adapter": adapter,
                "delta": delta,
            }
        )
    return rows


def build_suite_summary(suite_runs):
    by_key = defaultdict(list)
    for run in suite_runs:
        for item in run["results"]:
            key = (
                item.get("display_model", item.get("model", "Unknown")),
                item.get("test_name", "Unknown"),
            )
            by_key[key].append(item)

    rows = []
    for (model, test_name), items in sorted(by_key.items()):
        success_rates = []
        for item in items:
            total = max(item.get("total_requests", 0), 1)
            success_rates.append((item.get("successful_requests", 0) / total) * 100.0)
        rows.append(
            {
                "model": model,
                "test_name": test_name,
                "runs": len(items),
                "best_output_tps": max(item.get("output_tps", 0) for item in items),
                "best_input_tps": max(item.get("input_tps", 0) for item in items),
                "best_latency_ms": min(
                    (
                        item.get("latency_median_ms", 0)
                        for item in items
                        if item.get("latency_median_ms", 0) > 0
                    ),
                    default=0,
                ),
                "best_latency_p95_ms": min(
                    (
                        item.get("latency_p95_ms", 0)
                        for item in items
                        if item.get("latency_p95_ms", 0) > 0
                    ),
                    default=0,
                ),
                "best_latency_p99_ms": min(
                    (
                        item.get("latency_p99_ms", 0)
                        for item in items
                        if item.get("latency_p99_ms", 0) > 0
                    ),
                    default=0,
                ),
                "max_gpu_util": max(item.get("gpu_utilization", 0) for item in items),
                "avg_success_rate": sum(success_rates) / len(success_rates),
            }
        )
    return rows


def build_local_detail_payload(local_results):
    payload = {}
    for item in sorted(local_results, key=lambda row: (-row["accuracy"], row["model_id"])):
        payload[item["model_id"]] = {
            "label": item["label"],
            "family": item["family"],
            "kind": item["kind"],
            "accuracy": round(item["accuracy"] * 100.0, 2),
            "avg_latency_ms": round(item["avg_latency_ms"], 2),
            "predicted_counts": item.get("predicted_counts", {}),
            "rows": [
                {
                    "line": row.get("line"),
                    "latency": round(row.get("latency_ms", 0), 2),
                    "correct": bool(row.get("correct")),
                    "predicted": row.get("predicted", "Unknown"),
                    "expected": row.get("expected", "Unknown"),
                }
                for row in item.get("all_results", [])
            ],
        }
    return payload


def build_suite_detail_payload(suite_runs):
    payload = defaultdict(list)
    for run in suite_runs:
        for item in run["results"]:
            display_model = item.get("display_model", item.get("model", "Unknown"))
            payload[display_model].append(
                {
                    "test": item.get("test_name", "Unknown"),
                    "run": run["name"],
                    "concurrency": item.get("concurrency", "n/a"),
                    "context_length": item.get("context_length", "n/a"),
                    "output_tps": item.get("output_tps", 0),
                    "latency": item.get("latency_median_ms", 0),
                    "latency_p95": item.get("latency_p95_ms", 0),
                    "latency_p99": item.get("latency_p99_ms", 0),
                    "gpu_util": item.get("gpu_utilization", 0),
                }
            )
    return {model_name: rows for model_name, rows in sorted(payload.items())}


def build_suite_benchmark_payload(suite_runs):
    payload = defaultdict(list)
    for run in suite_runs:
        for item in run["results"]:
            test_name = item.get("test_name", "Unknown")
            payload[test_name].append(
                {
                    "model": item.get("display_model", item.get("model", "Unknown")),
                    "run": run["name"],
                    "concurrency": item.get("concurrency", "n/a"),
                    "context_length": item.get("context_length", "n/a"),
                    "output_tps": item.get("output_tps", 0),
                    "input_tps": item.get("input_tps", 0),
                    "latency_p50": item.get("latency_median_ms", 0),
                    "latency_p95": item.get("latency_p95_ms", 0),
                    "latency_p99": item.get("latency_p99_ms", 0),
                    "gpu_util": item.get("gpu_utilization", 0),
                }
            )
    return {name: rows for name, rows in sorted(payload.items())}


def render_metadata_block(title, metadata):
    if not metadata:
        return "<p>No runtime metadata found.</p>"

    software = metadata.get("software", {})
    gpu = metadata.get("gpu", [])
    lines = []
    if metadata.get("backend"):
        lines.append(f"<div><strong>Backend:</strong> {html.escape(str(metadata['backend']))}</div>")
    if metadata.get("runner"):
        lines.append(f"<div><strong>Runner:</strong> {html.escape(str(metadata['runner']))}</div>")
    if metadata.get("server_entrypoint"):
        lines.append(f"<div><strong>Server:</strong> {html.escape(str(metadata['server_entrypoint']))}</div>")
    if metadata.get("url"):
        lines.append(f"<div><strong>URL:</strong> {html.escape(str(metadata['url']))}</div>")
    if metadata.get("server_max_model_len") is not None:
        lines.append(f"<div><strong>Server Max Context:</strong> {html.escape(str(metadata['server_max_model_len']))}</div>")
    if metadata.get("benchmark_overrides"):
        override_text = ", ".join(
            f"{html.escape(str(name))}={html.escape(str(value))}"
            for name, value in sorted(metadata["benchmark_overrides"].items())
        )
        lines.append(f"<div><strong>Suite Config:</strong> {override_text}</div>")
    if metadata.get("note"):
        lines.append(f"<div><strong>Note:</strong> {html.escape(str(metadata['note']))}</div>")
    if software:
        lines.append(
            "<div><strong>Software:</strong> "
            + ", ".join(f"{html.escape(name)} {html.escape(str(version))}" for name, version in sorted(software.items()))
            + "</div>"
        )
    if gpu:
        if isinstance(gpu, list):
            gpu_text = "; ".join(html.escape(str(item)) for item in gpu)
        else:
            gpu_text = html.escape(str(gpu))
        lines.append(f"<div><strong>GPU:</strong> {gpu_text}</div>")
    return f"""
        <div class="meta-card">
          <h3>{html.escape(title)}</h3>
          {''.join(lines)}
        </div>
    """


def render_stack_overview(local_results, suite_runs):
    local_cards = []
    for item in sorted(local_results, key=lambda row: row["label"]):
        metadata = item.get("runtime_metadata")
        if metadata:
            local_cards.append(render_metadata_block(item["label"], metadata))
    if not local_cards and local_results:
        local_cards.append(
            """
            <div class="meta-card">
              <h3>Local Sentiment Benchmarks</h3>
              <div><strong>Backend:</strong> transformers + peft local inference</div>
              <div><strong>Runner:</strong> benchmark_local_models.py</div>
              <div><strong>Note:</strong> Legacy result JSON files were created before runtime metadata capture was added.</div>
            </div>
            """
        )

    suite_cards = []
    for run in suite_runs:
        if run.get("runtime_metadata"):
            suite_cards.append(render_metadata_block(run["name"], run["runtime_metadata"]))
    if not suite_cards and suite_runs:
        suite_cards.append(
            """
            <div class="meta-card">
              <h3>Legacy vLLM Suite Runs</h3>
              <div><strong>Backend:</strong> vLLM OpenAI-compatible API server</div>
              <div><strong>Runner:</strong> run_all_benchmarks.py</div>
              <div><strong>Note:</strong> Older `results_*` directories did not include explicit runtime metadata files.</div>
            </div>
            """
        )

    local_html = "".join(local_cards) if local_cards else "<p>No local runtime metadata found.</p>"
    suite_html = "".join(suite_cards) if suite_cards else "<p>No vLLM runtime metadata found.</p>"
    return f"""
      <div class="section">
        <h2>Execution Stack</h2>
        <p class="lead"></p>
        <h3>Local Benchmarks</h3>
        <div class="meta-grid">{local_html}</div>
        <h3 style="margin-top:20px;">vLLM Suite Runs</h3>
        <div class="meta-grid">{suite_html}</div>
      </div>
    """


def build_local_io_samples(local_results, dataset_lookup):
    samples = []
    for item in sorted(local_results, key=lambda row: (-row["accuracy"], row["model_id"])):
        rows = item.get("all_results", [])
        if not rows:
            continue

        selected = []
        wrong_rows = [row for row in rows if not row.get("correct")]
        correct_rows = [row for row in rows if row.get("correct")]
        selected.extend(wrong_rows[:2])
        if correct_rows:
            selected.append(correct_rows[0])
        if not selected:
            selected.extend(rows[:3])

        seen_lines = set()
        for row in selected:
            line_number = row.get("line")
            if line_number in seen_lines:
                continue
            seen_lines.add(line_number)
            dataset_row = dataset_lookup.get(line_number, {})
            samples.append(
                {
                    "model": item["label"],
                    "source": "local",
                    "test_name": "Local sentiment classification",
                    "run_name": item["model_id"],
                    "ref": line_number,
                    "latency_ms": round(row.get("latency_ms", 0), 2),
                    "input": dataset_row.get("input", f"Dataset line {line_number}"),
                    "meta": f"Expected: {row.get('expected', dataset_row.get('expected', 'n/a'))} | Predicted: {row.get('predicted', 'n/a')}",
                    "status": "correct" if row.get("correct") else "wrong",
                    "output": row.get("generated", "n/a"),
                }
            )
    return samples


def build_suite_io_samples(suite_runs):
    grouped = defaultdict(list)
    for run in suite_runs:
        for item in run["io_samples"]:
            display_model = item.get("display_model", item.get("model", "Unknown"))
            grouped[display_model].append((run["name"], item))

    samples = []
    for model_name in sorted(grouped):
        selected = []
        used_keys = set()

        def append_sample(run_name, item):
            sample_key = (run_name, item.get("test_name", "Unknown"), item.get("prompt_id"))
            if sample_key in used_keys:
                return
            used_keys.add(sample_key)
            test_name = item.get("test_name", "Unknown")
            meta_parts = []
            if test_name == "Reasoning Benchmark":
                meta_parts.extend(
                    [
                        f"Category: {item.get('category', 'n/a')}",
                        f"Prompt: {item.get('prompt_id', 'n/a')}",
                        f"Expected: {item.get('expected', 'n/a')}",
                        f"Extracted: {item.get('extracted', 'n/a')}",
                        f"Correct: {item.get('is_correct', 'n/a')}",
                    ]
                )
                status = "correct" if item.get("is_correct") is True else "wrong"
            else:
                meta_parts.extend(
                    [
                        f"Benchmark: {item.get('benchmark_id', 'n/a')}",
                        f"Output tokens: {item.get('output_tokens', 'n/a')}",
                    ]
                )
                status = "captured"
            selected.append(
                {
                    "model": model_name,
                    "source": "suite",
                    "test_name": test_name,
                    "run_name": run_name,
                    "ref": item.get("request_id", "n/a"),
                    "latency_ms": item.get("latency_ms", "n/a"),
                    "input": item.get("input", "n/a"),
                    "meta": " | ".join(meta_parts),
                    "status": status,
                    "output": item.get("output", item.get("output_tokens", "n/a")),
                }
            )

        reasoning_item = next(
            ((run_name, item) for run_name, item in grouped[model_name] if item.get("test_name") == "Reasoning Benchmark"),
            None,
        )
        if reasoning_item:
            append_sample(*reasoning_item)

        seen_tests = {sample["test_name"] for sample in selected}
        for run_name, item in grouped[model_name]:
            test_name = item.get("test_name", "Unknown")
            if test_name in seen_tests:
                continue
            append_sample(run_name, item)
            seen_tests.add(test_name)
            if len(selected) >= 4:
                break

        samples.extend(selected)
    return samples


def build_suite_reasoning_payload(suite_runs):
    grouped = defaultdict(list)
    for run in suite_runs:
        for item in run["io_samples"]:
            if item.get("test_name") != "Reasoning Benchmark":
                continue
            is_correct = item.get("is_correct")
            if not isinstance(is_correct, bool):
                continue
            model_name = item.get("display_model", item.get("model", "Unknown"))
            grouped[model_name].append(
                {
                    "run": run["name"],
                    "category": item.get("category", "unknown"),
                    "prompt_id": item.get("prompt_id", "n/a"),
                    "latency_ms": item.get("latency_ms", 0),
                    "is_correct": is_correct,
                }
            )

    rows = []
    payload = {}
    for model_name in sorted(grouped):
        items = grouped[model_name]
        total = len(items)
        correct = sum(1 for item in items if item["is_correct"])
        avg_latency = sum(float(item.get("latency_ms", 0) or 0) for item in items) / total if total else 0
        categories = defaultdict(list)
        for item in items:
            categories[item["category"]].append(item)
        category_rows = []
        for category in sorted(categories):
            category_items = categories[category]
            category_total = len(category_items)
            category_correct = sum(1 for item in category_items if item["is_correct"])
            category_rows.append(
                {
                    "category": category,
                    "total": category_total,
                    "correct": category_correct,
                    "accuracy": round((category_correct / category_total) * 100.0, 2) if category_total else 0,
                }
            )
        row = {
            "model": model_name,
            "total": total,
            "correct": correct,
            "accuracy": round((correct / total) * 100.0, 2) if total else 0,
            "avg_latency_ms": round(avg_latency, 2),
            "categories": category_rows,
        }
        rows.append(row)
        payload[model_name] = row
    return rows, payload


def render_local_table(local_results):
    rows = []
    for item in sorted(local_results, key=lambda row: (-row["accuracy"], row["model_id"])):
        rows.append(
            f"""
            <tr>
                <td><strong>{html.escape(item['label'])}</strong><div class="path-note">{html.escape(item['model_id'])}</div></td>
                <td>{html.escape(item['kind'])}</td>
                <td>{html.escape(item['family'])}</td>
                <td>{item['correct']} / {item['labeled_rows']}</td>
                <td>{item['accuracy'] * 100:.1f}%</td>
                <td>{item['avg_latency_ms']:.1f}</td>
                <td>{item['runtime_seconds']:.1f}</td>
                <td>{item['predicted_counts'].get('Unknown', 0)}</td>
            </tr>
            """
        )
    return "".join(rows)


def render_family_table(family_rows):
    rows = []
    for row in family_rows:
        base = row["base"]
        adapter = row["adapter"]
        delta = row["delta"]
        rows.append(
            f"""
            <tr>
                <td><strong>{html.escape(row['family'])}</strong></td>
                <td>{html.escape(base['label']) if base else 'n/a'}</td>
                <td>{f"{base['accuracy'] * 100:.1f}%" if base else 'n/a'}</td>
                <td>{html.escape(adapter['label']) if adapter else 'n/a'}</td>
                <td>{f"{adapter['accuracy'] * 100:.1f}%" if adapter else 'n/a'}</td>
                <td>{f"{delta * 100:+.1f}%" if delta is not None else 'n/a'}</td>
            </tr>
            """
        )
    return "".join(rows)


def render_suite_table(suite_rows):
    rows = []
    for row in sorted(suite_rows, key=lambda item: (item["model"], item["test_name"])):
        rows.append(
            f"""
            <tr>
                <td><strong>{html.escape(row['model'])}</strong></td>
                <td>{html.escape(row['test_name'])}</td>
                <td>{row['runs']}</td>
                <td>{row['best_output_tps']:.2f}</td>
                <td>{row['best_input_tps']:.2f}</td>
                <td>{row['best_latency_ms']:.1f}</td>
                <td>{row['best_latency_p95_ms']:.1f}</td>
                <td>{row['best_latency_p99_ms']:.1f}</td>
                <td>{row['max_gpu_util']:.1f}%</td>
                <td>{row['avg_success_rate']:.1f}%</td>
            </tr>
            """
        )
    return "".join(rows)


def render_error_table(local_errors):
    if not local_errors:
        return "<p>No error artifacts found.</p>"

    rows = []
    for item in sorted(local_errors, key=lambda row: row["model_id"]):
        rows.append(
            f"""
            <tr>
                <td><strong>{html.escape(item['label'])}</strong><div class="path-note">{html.escape(item['model_id'])}</div></td>
                <td><code>{html.escape(item['error'])}</code></td>
                <td class="path-note">{html.escape(item['artifact'])}</td>
            </tr>
            """
        )
    return (
        """
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Error</th>
                    <th>Artifact</th>
                </tr>
            </thead>
            <tbody>
        """
        + "".join(rows)
        + """
            </tbody>
        </table>
        """
    )


def render_suite_runs(suite_runs):
    if not suite_runs:
        return "<p>No `results_*` suite runs found.</p>"

    blocks = []
    for run in suite_runs:
        model_text = ", ".join(run["models"]) if run["models"] else "Unknown"
        row_html = []
        for item in sorted(
            run["results"], key=lambda row: (row.get("test_name", ""), row.get("concurrency", 0))
        ):
            row_html.append(
                f"""
                <tr>
                    <td>{html.escape(item.get('test_name', 'n/a'))}</td>
                    <td>{item.get('concurrency', 'n/a')}</td>
                    <td>{item.get('context_length', 'n/a')}</td>
                    <td>{item.get('output_tps', 0):.2f}</td>
                    <td>{item.get('input_tps', 0):.2f}</td>
                    <td>{item.get('latency_median_ms', 0):.1f}</td>
                    <td>{item.get('gpu_utilization', 0):.1f}%</td>
                </tr>
                """
            )
        blocks.append(
            f"""
            <div class="run-card">
                <div class="run-head">
                    <div>
                        <h3>{html.escape(run['name'])}</h3>
                        <p>{html.escape(model_text)}</p>
                    </div>
                    <div class="run-badges">
                        <span>{len(run['results'])} result rows</span>
                        <span>{len(run['io_samples'])} IO samples</span>
                    </div>
                </div>
                {render_metadata_block("Runtime", run.get("runtime_metadata"))}
                <table>
                    <thead>
                        <tr>
                            <th>Test</th>
                            <th>Concurrency</th>
                            <th>Context</th>
                            <th>Output TPS</th>
                            <th>Input TPS</th>
                            <th>P50 Latency</th>
                            <th>GPU Util</th>
                        </tr>
                    </thead>
                    <tbody>
                        {''.join(row_html)}
                    </tbody>
                </table>
            </div>
            """
        )
    return "".join(blocks)


def render_sample_cards(samples, empty_message):
    if not samples:
        return f"<p>{empty_message}</p>"

    cards = []
    for item in samples:
        cards.append(
            f"""
            <div class="sample-card">
                <div class="sample-head">
                    <span>{html.escape(item.get('model', 'unknown model'))}</span>
                    <span>{html.escape(item.get('test_name', 'unknown test'))}</span>
                </div>
                <div class="sample-meta">Source: {html.escape(item.get('source', 'n/a'))} | Run: {html.escape(item.get('run_name', 'n/a'))} | Ref: {html.escape(str(item.get('ref', 'n/a')))} | Latency: {html.escape(str(item.get('latency_ms', 'n/a')))} ms | Status: {html.escape(item.get('status', 'n/a'))}</div>
                <div class="sample-block">
                    <strong>Input</strong>
                    <pre>{html.escape(str(item.get('input', 'n/a')))}</pre>
                </div>
                <div class="sample-block">
                    <strong>Expected / Metadata</strong>
                    <pre>{html.escape(str(item.get('meta', 'n/a')))}</pre>
                </div>
                <div class="sample-block output">
                    <strong>Output</strong>
                    <pre>{html.escape(str(item.get('output', 'n/a')))}</pre>
                </div>
            </div>
            """
        )
    return f'<div class="sample-grid">{"".join(cards)}</div>'


def render_reasoning_table(reasoning_rows):
    if not reasoning_rows:
        return '<div class="empty-state">No reasoning benchmark IO results were found in the suite artifacts.</div>'

    rows = []
    for item in sorted(reasoning_rows, key=lambda row: (-row["accuracy"], row["model"])):
        category_text = ", ".join(
            f'{html.escape(cat["category"])} {cat["accuracy"]:.1f}% ({cat["correct"]}/{cat["total"]})'
            for cat in item.get("categories", [])
        )
        rows.append(
            f"""
            <tr>
              <td>{html.escape(item['model'])}</td>
              <td>{item['accuracy']:.1f}%</td>
              <td>{item['correct']}/{item['total']}</td>
              <td>{item['avg_latency_ms']:.1f} ms</td>
              <td>{category_text or 'n/a'}</td>
            </tr>
            """
        )
    return f"""
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Reasoning Accuracy</th>
            <th>Correct / Total</th>
            <th>Avg Sample Latency</th>
            <th>Category Breakdown</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>
    """


def render_blocked_model_cards(local_errors):
    if not local_errors:
        return "<p>No blocked local models at the moment.</p>"

    cards = []
    for item in sorted(local_errors, key=lambda row: row["model_id"]):
        cards.append(
            f"""
            <div class="sample-card">
                <div class="sample-head">
                    <span>{html.escape(item['label'])}</span>
                    <span>blocked</span>
                </div>
                <div class="sample-meta">{html.escape(item['model_id'])}</div>
                <div class="sample-block output">
                    <strong>Error</strong>
                    <pre>{html.escape(str(item['error']))}</pre>
                </div>
            </div>
            """
        )
    return f'<div class="sample-grid">{"".join(cards)}</div>'


def build_model_explorer_payload(
    matrix, local_results, local_errors, suite_runs, local_io_samples, suite_io_samples, suite_reasoning_payload
):
    payload = {}

    def ensure(label):
        return payload.setdefault(
            label,
            {
                "label": label,
                "declared": False,
                "family": None,
                "kind": None,
                "local": None,
                "suite": {"rows": [], "runs": [], "metadata": []},
                "reasoning": None,
                "errors": [],
                "samples": {"local": [], "suite": []},
            },
        )

    for item in matrix:
        label = item.get("label") or item.get("id") or "Unknown"
        entry = ensure(label)
        entry["declared"] = True
        entry["family"] = item.get("family") or entry["family"]
        entry["kind"] = item.get("kind") or entry["kind"]

    for item in local_results:
        entry = ensure(item["label"])
        entry["family"] = item.get("family") or entry["family"]
        entry["kind"] = item.get("kind") or entry["kind"]
        entry["local"] = {
            "model_id": item.get("model_id"),
            "accuracy": round(item.get("accuracy", 0) * 100.0, 2),
            "avg_latency_ms": round(item.get("avg_latency_ms", 0), 2),
            "runtime_seconds": round(item.get("runtime_seconds", 0), 2),
            "correct": item.get("correct", 0),
            "labeled_rows": item.get("labeled_rows", 0),
            "predicted_counts": item.get("predicted_counts", {}),
            "rows": [
                {
                    "line": row.get("line"),
                    "latency": round(row.get("latency_ms", 0), 2),
                    "correct": bool(row.get("correct")),
                    "predicted": row.get("predicted", "Unknown"),
                    "expected": row.get("expected", "Unknown"),
                }
                for row in item.get("all_results", [])
            ],
            "runtime_metadata": item.get("runtime_metadata"),
        }

    for item in local_errors:
        entry = ensure(item["label"])
        entry["family"] = item.get("family") or entry["family"]
        entry["kind"] = item.get("kind") or entry["kind"]
        entry["errors"].append(
            {
                "model_id": item.get("model_id"),
                "error": item.get("error"),
                "artifact": item.get("artifact"),
            }
        )

    for run in suite_runs:
        for model_name in run["models"]:
            entry = ensure(model_name)
            if run["name"] not in entry["suite"]["runs"]:
                entry["suite"]["runs"].append(run["name"])
            if run.get("runtime_metadata"):
                entry["suite"]["metadata"].append(
                    {
                        "run": run["name"],
                        "metadata": run["runtime_metadata"],
                    }
                )
        for row in run["results"]:
            label = row.get("display_model", row.get("model", "Unknown"))
            entry = ensure(label)
            entry["suite"]["rows"].append(
                {
                    "test": row.get("test_name", "Unknown"),
                    "run": run["name"],
                    "concurrency": row.get("concurrency", "n/a"),
                    "context_length": row.get("context_length", "n/a"),
                    "output_tps": row.get("output_tps", 0),
                    "input_tps": row.get("input_tps", 0),
                    "latency": row.get("latency_median_ms", 0),
                    "latency_p95": row.get("latency_p95_ms", 0),
                    "latency_p99": row.get("latency_p99_ms", 0),
                    "gpu_util": row.get("gpu_utilization", 0),
                }
            )

    for sample in local_io_samples:
        ensure(sample["model"])["samples"]["local"].append(sample)
    for sample in suite_io_samples:
        ensure(sample["model"])["samples"]["suite"].append(sample)
    for model_name, reasoning in suite_reasoning_payload.items():
        ensure(model_name)["reasoning"] = reasoning

    return {label: payload[label] for label in sorted(payload)}


def build_learnings_payload(model_explorer_payload, suite_overview_rows, local_errors):
    overview = []
    total_models = len(model_explorer_payload)
    suite_models = [label for label, entry in model_explorer_payload.items() if entry["suite"]["rows"]]
    local_models = [label for label, entry in model_explorer_payload.items() if entry["local"]]
    blocked_models = [item["label"] for item in local_errors]

    overview.append(f"{total_models} models are tracked in the report.")
    overview.append(f"{len(suite_models)} models have suite coverage: {', '.join(sorted(suite_models)) if suite_models else 'none'}.")
    overview.append(f"{len(local_models)} models have local accuracy results.")
    if blocked_models:
        overview.append(
            f"{len(blocked_models)} models are blocked locally: {', '.join(sorted(blocked_models))}."
        )

    best_suite = sorted(suite_overview_rows, key=lambda row: row["best_output_tps"], reverse=True)
    if best_suite:
        top = best_suite[0]
        overview.append(
            f"Best observed suite throughput is {top['best_output_tps']:.2f} output TPS from {top['label']}."
        )

    cards = []
    for label in sorted(model_explorer_payload):
        entry = model_explorer_payload[label]
        status = (
            "suite + local"
            if entry["suite"]["rows"] and entry["local"]
            else "local only"
            if entry["local"]
            else "blocked / no local run"
        )
        points = []

        local = entry.get("local")
        if local:
            points.append(
                f"Local accuracy {local['accuracy']:.2f}% ({local['correct']}/{local['labeled_rows']}) with {local['avg_latency_ms']:.2f} ms average latency."
            )

        suite_rows = entry["suite"]["rows"]
        if suite_rows:
            tests = sorted({row["test"] for row in suite_rows})
            points.append(f"Suite coverage: {', '.join(tests)}.")
            points.append(
                f"Best suite output TPS {max(row.get('output_tps', 0) for row in suite_rows):.2f}; max observed GPU util {max(row.get('gpu_util', 0) for row in suite_rows):.1f}%."
            )
            notes = []
            metadata_contexts = []
            for item in entry["suite"]["metadata"]:
                metadata = item.get("metadata") or {}
                if metadata.get("server_max_model_len") is not None:
                    metadata_contexts.append(int(metadata["server_max_model_len"]))
                if metadata.get("note"):
                    notes.append(str(metadata["note"]))
            if metadata_contexts:
                points.append(f"Highest working tested context in suite: {max(metadata_contexts)} tokens.")
            else:
                context_rows = [row for row in suite_rows if row.get("test") == "Concurrency vs Context Length"]
                if context_rows:
                    max_context = max(
                        row.get("context_length", 0)
                        for row in context_rows
                        if isinstance(row.get("context_length", 0), (int, float))
                    )
                    if max_context:
                        points.append(f"Highest working tested context in suite: {int(max_context)} tokens.")
            if notes:
                for note in dict.fromkeys(notes):
                    points.append(note)
        elif entry["kind"] == "adapter":
            points.append("No suite artifact is attached for this adapter model.")
        elif not entry["errors"]:
            points.append("No suite artifact is attached for this model yet.")

        if entry["errors"]:
            for err in entry["errors"]:
                points.append(f"Blocked by: {err.get('error', 'unknown error')}")

        cards.append({"label": label, "status": status, "points": points})

    return {"overview": overview, "cards": cards}


def render_learnings_tab(learnings_payload):
    overview_html = "".join(f"<li>{html.escape(item)}</li>" for item in learnings_payload["overview"])
    card_html = []
    for card in learnings_payload["cards"]:
        points_html = "".join(f"<li>{html.escape(point)}</li>" for point in card["points"])
        card_html.append(
            f"""
            <div class="learning-card">
              <div class="learning-head">
                <h3>{html.escape(card['label'])}</h3>
                <span class="learning-status">{html.escape(card['status'])}</span>
              </div>
              <ul class="learning-list">{points_html}</ul>
            </div>
            """
        )
    return f"""
      <div class="section">
        <h2>Overview Learnings</h2>
        <ul class="learning-list">{overview_html}</ul>
      </div>
      <div class="section">
        <h2>Per-Model Learnings</h2>
        <div class="learning-grid">
          {''.join(card_html)}
        </div>
      </div>
    """


def generate_report(base_dir: Path, output_file: Path):
    local_dir = base_dir / "local_sentiment"
    matrix_path = base_dir.parent / "local_model_matrix.json"
    dataset_path = base_dir.parent.parent / "testingdataset.jsonl"

    matrix = load_matrix(matrix_path)
    model_aliases = build_model_aliases(matrix)
    dataset_lookup = load_dataset_lookup(dataset_path)
    local_results, local_errors = load_local_results(local_dir)
    suite_runs = load_suite_runs(base_dir)

    for run in suite_runs:
        run["models"] = [display_model_name(model_name, model_aliases) for model_name in run["models"]]
        for item in run["results"]:
            item["display_model"] = display_model_name(item.get("model"), model_aliases)
        for item in run["io_samples"]:
            item["display_model"] = display_model_name(item.get("model"), model_aliases)

    family_rows = build_family_rows(local_results)
    suite_rows = build_suite_summary(suite_runs)
    local_io_samples = build_local_io_samples(local_results, dataset_lookup)
    suite_io_samples = build_suite_io_samples(suite_runs)
    suite_benchmark_payload = build_suite_benchmark_payload(suite_runs)
    suite_reasoning_rows, suite_reasoning_payload = build_suite_reasoning_payload(suite_runs)
    model_explorer_payload = build_model_explorer_payload(
        matrix, local_results, local_errors, suite_runs, local_io_samples, suite_io_samples, suite_reasoning_payload
    )

    suite_models = sorted(
        {
            item.get("display_model", item.get("model", "Unknown"))
            for run in suite_runs
            for item in run["results"]
        }
    )

    local_chart_rows = [
        {
            "label": item["label"],
            "accuracy": round(item["accuracy"] * 100.0, 2),
            "runtime": round(item["runtime_seconds"], 2),
            "latency": round(item["avg_latency_ms"], 2),
        }
        for item in sorted(local_results, key=lambda row: (-row["accuracy"], row["model_id"]))
    ]
    suite_overview_rows = []
    for model_name in suite_models:
        rows = model_explorer_payload.get(model_name, {}).get("suite", {}).get("rows", [])
        if not rows:
            continue
        suite_overview_rows.append(
            {
                "label": model_name,
                "best_output_tps": round(max(row.get("output_tps", 0) for row in rows), 2),
                "best_latency": round(
                    min((row.get("latency", 0) for row in rows if row.get("latency", 0) > 0), default=0), 2
                ),
                "best_latency_p95": round(
                    min((row.get("latency_p95", 0) for row in rows if row.get("latency_p95", 0) > 0), default=0), 2
                ),
                "best_latency_p99": round(
                    min((row.get("latency_p99", 0) for row in rows if row.get("latency_p99", 0) > 0), default=0), 2
                ),
                "max_gpu_util": round(max(row.get("gpu_util", 0) for row in rows), 2),
            }
        )
    suite_backed_models = [label for label in sorted(model_explorer_payload) if model_explorer_payload[label]["suite"]["rows"]]
    non_suite_models = [label for label in sorted(model_explorer_payload) if not model_explorer_payload[label]["suite"]["rows"]]
    all_model_labels = suite_backed_models + non_suite_models
    learnings_payload = build_learnings_payload(model_explorer_payload, suite_overview_rows, local_errors)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Unified Benchmark Report</title>
  <style>
    :root {{
      --bg: #f5f5f7;
      --panel: #ffffff;
      --ink: #1f2937;
      --muted: #6b7280;
      --line: #d1d5db;
      --accent: #1f4f82;
      --accent-soft: #e8eef6;
      --good: #1f6b46;
      --warn: #8a5a14;
      --shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: var(--bg); color: var(--ink); }}
    .shell {{ max-width: 1500px; margin: 0 auto; padding: 28px; }}
    .hero {{
      background: var(--panel);
      color: var(--ink);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 24px 28px;
      box-shadow: var(--shadow);
    }}
    .hero h1 {{ margin: 0 0 10px; font-size: 2rem; }}
    .hero p {{ margin: 0; max-width: 920px; color: var(--muted); }}
    .summary {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 16px;
      margin: 22px 0 0;
    }}
    .metric {{
      background: #f9fafb;
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 16px;
    }}
    .metric .value {{ font-size: 2rem; font-weight: 700; }}
    .metric .label {{ margin-top: 4px; font-size: 0.92rem; color: var(--muted); }}
    .tabs {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 22px 0; }}
    .tab-btn {{
      border: 1px solid var(--line);
      border-radius: 10px;
      background: var(--panel);
      color: var(--ink);
      padding: 10px 16px;
      cursor: pointer;
      font: inherit;
    }}
    .tab-btn.active {{ background: var(--accent); color: white; border-color: var(--accent); }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 22px;
      box-shadow: var(--shadow);
      margin-bottom: 22px;
    }}
    .section h2 {{ margin: 0 0 14px; font-size: 1.45rem; }}
    .section p.lead {{ margin: 0 0 18px; color: var(--muted); }}
    .section-head {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      margin-bottom: 16px;
    }}
    .chart-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 18px;
    }}
    .chart-grid-two {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px;
    }}
    .chart-card {{
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 16px;
    }}
    .chart-card h3 {{ margin: 0 0 6px; font-size: 1rem; color: var(--ink); }}
    .chart-note {{
      margin: 0 0 12px;
      font-size: 0.88rem;
      color: #4f5d6a;
      line-height: 1.45;
    }}
    .chart-frame {{
      position: relative;
      height: 340px;
    }}
    .chart-frame.tall {{
      height: 380px;
    }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: 12px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
    th {{ font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
    tr:hover td {{ background: #f9fafb; }}
    .path-note {{ margin-top: 4px; font-size: 0.8rem; color: var(--muted); word-break: break-all; }}
    .run-card, .model-card, .sample-card {{
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 18px;
      margin-bottom: 16px;
    }}
    .model-card h3 {{ margin: 0 0 14px; }}
    .run-head {{
      display: flex;
      justify-content: space-between;
      gap: 14px;
      align-items: flex-start;
      margin-bottom: 14px;
    }}
    .run-head h3 {{ margin: 0 0 4px; }}
    .run-head p {{ margin: 0; color: var(--muted); }}
    .run-badges {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .run-badges span {{
      background: var(--accent-soft);
      color: var(--accent);
      border-radius: 999px;
      padding: 7px 10px;
      font-size: 0.82rem;
    }}
    .meta-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
    }}
    .meta-card {{
      background: #f9fafb;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 14px;
      margin-bottom: 14px;
    }}
    .meta-card h3 {{
      margin: 0 0 10px;
      font-size: 0.95rem;
    }}
    .meta-card div {{
      margin: 6px 0;
      color: var(--muted);
      font-size: 0.9rem;
      word-break: break-word;
    }}
    .sample-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
    }}
    .explorer-toolbar {{
      display: flex;
      flex-direction: column;
      gap: 12px;
      margin-bottom: 18px;
    }}
    .explorer-toolbar .label {{
      font-size: 0.9rem;
      color: var(--muted);
    }}
    .model-tab-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }}
    .model-tab {{
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #fff;
      color: var(--ink);
      padding: 10px 14px;
      cursor: pointer;
      font: inherit;
      line-height: 1.2;
    }}
    .model-tab.has-suite {{
      border-color: #8fb3d9;
      background: #f4f8fc;
    }}
    .model-tab.active {{
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
    }}
    .model-tab .tab-meta {{
      display: block;
      margin-top: 4px;
      font-size: 0.75rem;
      opacity: 0.78;
    }}
    .explorer-summary {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .selected-model-title {{
      margin: 0 0 12px;
      font-size: 1.25rem;
    }}
    .mini-stat {{
      background: #f9fafb;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 14px;
    }}
    .mini-stat .label {{
      color: var(--muted);
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .mini-stat .value {{
      margin-top: 6px;
      font-size: 1.15rem;
      font-weight: 700;
    }}
    .empty-state {{
      background: #f9fafb;
      border: 1px dashed var(--line);
      border-radius: 12px;
      padding: 16px;
      color: var(--muted);
    }}
    .sample-head {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      font-size: 0.85rem;
      color: var(--muted);
      margin-bottom: 8px;
    }}
    .sample-meta {{ font-size: 0.84rem; color: var(--muted); margin-bottom: 12px; }}
    .sample-block {{
      background: #f9fafb;
      border-radius: 10px;
      padding: 12px;
      margin-top: 10px;
    }}
    .sample-block.output {{ background: #eef6ff; }}
    pre {{
      margin: 8px 0 0;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: 'SFMono-Regular', Consolas, monospace;
      font-size: 0.84rem;
    }}
    code {{
      font-family: 'SFMono-Regular', Consolas, monospace;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .note {{
      padding: 14px 16px;
      background: #f9fafb;
      border: 1px solid var(--line);
      border-radius: 10px;
      color: var(--muted);
    }}
    .coverage-note {{
      margin-top: 14px;
      padding: 14px 16px;
      background: #f9fafb;
      border: 1px dashed var(--line);
      border-radius: 12px;
      color: var(--muted);
    }}
    .benchmark-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 18px;
    }}
    .benchmark-block {{
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 16px;
    }}
    .benchmark-block h3 {{
      margin: 0 0 12px;
      font-size: 1.05rem;
    }}
    .benchmark-note {{
      margin: 0 0 14px;
      color: #4f5d6a;
      font-size: 0.9rem;
      line-height: 1.45;
    }}
    .benchmark-chart-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 16px;
    }}
    .compare-controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      margin-bottom: 16px;
    }}
    .compare-controls label {{
      font-size: 0.9rem;
      color: var(--muted);
    }}
    .compare-select {{
      min-width: min(100%, 460px);
      border: 1px solid var(--line);
      border-radius: 10px;
      background: #fff;
      color: var(--ink);
      padding: 10px 14px;
      font: inherit;
    }}
    .compare-metric-stack {{
      display: grid;
      gap: 18px;
    }}
    .compare-metric-section {{
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 16px;
      background: #fff;
    }}
    .compare-metric-head {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
      margin-bottom: 14px;
    }}
    .compare-metric-head h3 {{
      margin: 0 0 6px;
      font-size: 1.05rem;
    }}
    .compare-metric-head p {{
      margin: 0;
      color: var(--muted);
      font-size: 0.92rem;
      line-height: 1.45;
    }}
    .compare-model-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 14px;
    }}
    .compare-model-toggle {{
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #fff;
      color: var(--ink);
      padding: 8px 12px;
      cursor: pointer;
      font: inherit;
      line-height: 1.2;
    }}
    .compare-model-toggle.active {{
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
    }}
    .compare-model-toggle-meta {{
      display: block;
      margin-top: 4px;
      font-size: 0.74rem;
      opacity: 0.78;
    }}
    .learning-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
    }}
    .learning-card {{
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 16px;
    }}
    .learning-head {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: baseline;
      margin-bottom: 12px;
    }}
    .learning-head h3 {{
      margin: 0;
      font-size: 1rem;
    }}
    .learning-status {{
      background: var(--accent-soft);
      color: var(--accent);
      border-radius: 999px;
      padding: 6px 10px;
      font-size: 0.8rem;
      white-space: nowrap;
    }}
    .learning-list {{
      margin: 0;
      padding-left: 18px;
      color: var(--ink);
    }}
    .learning-list li {{
      margin: 0 0 8px;
    }}
    @media (max-width: 760px) {{
      .shell {{ padding: 16px; }}
      .hero {{ padding: 22px; }}
      .hero h1 {{ font-size: 1.8rem; }}
      .run-head {{ flex-direction: column; }}
      th, td {{ font-size: 0.92rem; }}
      .chart-grid-two {{ grid-template-columns: 1fr; }}
      .chart-frame, .chart-frame.tall {{ height: 300px; }}
    }}
  </style>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head>
<body>
  <div class="shell">
    <div class="hero">
      <h1>Unified Benchmark Report</h1>
      <p></p>
      <div class="summary">
        <div class="metric"><div class="value">{len(matrix)}</div><div class="label">Declared Matrix Entries</div></div>
        <div class="metric"><div class="value">{len(local_results)}</div><div class="label">Local Successes</div></div>
        <div class="metric"><div class="value">{len(local_errors)}</div><div class="label">Local Error Artifacts</div></div>
        <div class="metric"><div class="value">{len(suite_runs)}</div><div class="label">Suite Run Directories</div></div>
        <div class="metric"><div class="value">{len(all_model_labels)}</div><div class="label">Models In Explorer</div></div>
      </div>
    </div>

    <div class="tabs">
      <button class="tab-btn active" data-tab="overview">Overview</button>
      <button class="tab-btn" data-tab="compare">Compare Graphs</button>
      <button class="tab-btn" data-tab="learnings">Learnings</button>
      <button class="tab-btn" data-tab="explorer">Model Explorer</button>
      <button class="tab-btn" data-tab="suite">vLLM Suite</button>
      <button class="tab-btn" data-tab="errors">Errors</button>
    </div>

    <div id="overview" class="tab-panel active">
      <div class="section">
        <h2>Coverage Summary</h2>
        <div class="note">Current suite models discovered from `results_*`: {html.escape(", ".join(suite_models) if suite_models else "none")}</div>
      </div>
      {render_stack_overview(local_results, suite_runs)}
      <div class="section">
        <div class="section-head">
          <div>
            <h2>Overview Charts</h2>
          </div>
        </div>
        <div class="chart-grid-two">
          <div class="chart-card">
            <h3>Local Model Accuracy</h3>
            <div class="chart-frame"><canvas id="localAccuracyChart"></canvas></div>
          </div>
          <div class="chart-card">
            <h3>Local Average Latency</h3>
            <div class="chart-frame"><canvas id="localLatencyChart"></canvas></div>
          </div>
        </div>
      </div>
      <div class="section">
        <h2>Base vs Fine-Tuned By Family</h2>
        <table>
          <thead>
            <tr>
              <th>Family</th>
              <th>Base Model</th>
              <th>Base Accuracy</th>
              <th>Adapter Model</th>
              <th>Adapter Accuracy</th>
              <th>Delta</th>
            </tr>
          </thead>
          <tbody>
            {render_family_table(family_rows)}
          </tbody>
        </table>
      </div>
    </div>

    <div id="compare" class="tab-panel">
      <div class="section">
        <div class="section-head">
          <div>
            <h2>All-Model Comparison</h2>
            <p class="lead">Each metric stays on the page. Use the global model toggles here to show or hide models across every comparison graph in this tab.</p>
          </div>
        </div>
        <div id="compareModelToggles" class="compare-model-strip"></div>
        <div id="compareMetricSections" class="compare-metric-stack"></div>
      </div>
    </div>

    <div id="learnings" class="tab-panel">
      {render_learnings_tab(learnings_payload)}
    </div>

    <div id="explorer" class="tab-panel">
      <div class="section">
        <div class="section-head">
          <div>
            <h2>Model Explorer</h2>
          </div>
        </div>
        <div class="explorer-toolbar">
          <div class="label">Model</div>
          <div class="model-tab-strip">
            {"".join(
                f'<button class="model-tab{" has-suite" if model_explorer_payload[label]["suite"]["rows"] else ""}" '
                f'type="button" data-model="{html.escape(label)}">{html.escape(label)}'
                f'<span class="tab-meta">{"Suite + Local" if model_explorer_payload[label]["suite"]["rows"] else ("Local only" if model_explorer_payload[label]["local"] else "Blocked / No local run")}</span>'
                f'</button>'
                for label in all_model_labels
            )}
          </div>
        </div>
        <h3 id="selectedModelTitle" class="selected-model-title"></h3>
        <div id="modelSummary" class="explorer-summary"></div>
        <div id="modelStatusNote" class="note"></div>
        <div id="suiteCoverageNotice" class="coverage-note" style="display:none;"></div>
        <div class="chart-grid-two" style="margin-top:18px;">
          <div class="chart-card">
            <h3>Local Latency By Dataset Row</h3>
            <div class="chart-frame tall"><canvas id="explorerLocalLatencyChart"></canvas></div>
            <div id="explorerLocalLatencyEmpty" class="empty-state" style="display:none;"></div>
          </div>
          <div class="chart-card">
            <h3>Local Prediction Distribution</h3>
            <div class="chart-frame tall"><canvas id="explorerLocalPredChart"></canvas></div>
            <div id="explorerLocalPredEmpty" class="empty-state" style="display:none;"></div>
          </div>
          <div class="chart-card" id="explorerSuiteTpsCard">
            <h3>Suite Output TPS</h3>
            <div class="chart-frame tall"><canvas id="explorerSuiteTpsChart"></canvas></div>
            <div id="explorerSuiteTpsEmpty" class="empty-state" style="display:none;"></div>
          </div>
          <div class="chart-card" id="explorerSuiteLatencyCard">
            <h3>Suite Latency Percentiles</h3>
            <div class="chart-frame tall"><canvas id="explorerSuiteLatencyChart"></canvas></div>
            <div id="explorerSuiteLatencyEmpty" class="empty-state" style="display:none;"></div>
          </div>
        </div>
        <div id="explorerBenchmarkCharts" class="benchmark-grid" style="margin-top:18px;"></div>
      </div>
      <div class="section">
        <h2>Backend And Software</h2>
        <div id="modelMetadata" class="meta-grid"></div>
      </div>
      <div class="section">
        <h2>Selected Model IO</h2>
        <div id="modelSamples"></div>
      </div>
      <div class="section">
        <h2>Selected Model Errors</h2>
        <div id="modelErrors"></div>
      </div>
    </div>

    <div id="suite" class="tab-panel">
      <div class="section">
        <h2>Suite Charts</h2>
        <p class="lead">High-level suite comparisons stay here. Use the tables below for exact values.</p>
        <div class="chart-grid-two">
          <div class="chart-card">
            <h3>Best Suite Output TPS By Model</h3>
            <p class="chart-note">Highest observed output throughput for each suite-backed model.</p>
            <div class="chart-frame"><canvas id="suiteTpsChart"></canvas></div>
          </div>
          <div class="chart-card">
            <h3>Best Suite Latency Percentiles By Model</h3>
            <p class="chart-note">Best observed P50, P95, and P99 latency for each suite-backed model.</p>
            <div class="chart-frame"><canvas id="suiteLatencyChart"></canvas></div>
          </div>
          <div class="chart-card">
            <h3>Suite Reasoning Accuracy By Model</h3>
            <p class="chart-note">Accuracy is computed from captured reasoning benchmark IO samples.</p>
            <div class="chart-frame"><canvas id="suiteReasoningChart"></canvas></div>
          </div>
        </div>
      </div>
      <div class="section">
        <h2>Suite Aggregate Table</h2>
        <p class="lead">Use this table for exact benchmark-family values by model.</p>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Test</th>
              <th>Rows</th>
              <th>Best Output TPS</th>
              <th>Best Input TPS</th>
              <th>Best P50 Latency</th>
              <th>Best P95 Latency</th>
              <th>Best P99 Latency</th>
              <th>Max GPU Util</th>
              <th>Avg Success</th>
            </tr>
          </thead>
          <tbody>
            {render_suite_table(suite_rows)}
          </tbody>
        </table>
      </div>
      <div class="section">
        <h2>Benchmark-Specific Charts</h2>
        <p class="lead">These charts show the full sweep for each benchmark family, including concurrency, context, multi-turn, single Q&A, and reasoning performance.</p>
        <div id="suiteBenchmarkCharts" class="benchmark-grid"></div>
      </div>
      <div class="section">
        <h2>Reasoning Accuracy</h2>
        <p class="lead">Per-model reasoning correctness derived from `detailed_io_reasoning.json` samples captured by the suite.</p>
        {render_reasoning_table(suite_reasoning_rows)}
      </div>
    </div>

    <div id="errors" class="tab-panel">
      <div class="section">
        <h2>Blocked or Failed Entries</h2>
        {render_error_table(local_errors)}
      </div>
      <div class="section">
        <h2>Blocked Model Cards</h2>
        {render_blocked_model_cards(local_errors)}
      </div>
    </div>
  </div>

  <script>
    const localRows = {json.dumps(local_chart_rows)};
    const suiteOverviewRows = {json.dumps(suite_overview_rows)};
    const suiteReasoningRows = {json.dumps(suite_reasoning_rows)};
    const modelExplorer = {json.dumps(model_explorer_payload)};
    const modelNames = {json.dumps(all_model_labels)};
    const suiteBackedModels = {json.dumps(suite_backed_models)};
    const suiteBenchmarkData = {json.dumps(suite_benchmark_payload)};

    let localAccuracyChart = null;
    let localLatencyChart = null;
    let suiteTpsChart = null;
    let suiteLatencyChart = null;
    let suiteReasoningChart = null;
    let compareMetricCharts = [];
    let compareSelectedModels = new Set();

    function resizeAllCharts() {{
      [
        localAccuracyChart,
        localLatencyChart,
        suiteTpsChart,
        suiteLatencyChart,
        suiteReasoningChart,
        explorerLocalLatencyChart,
        explorerLocalPredChart,
        explorerSuiteTpsChart,
        explorerSuiteLatencyChart
      ].filter(Boolean).forEach((chart) => chart.resize());
      compareMetricCharts.forEach((chart) => chart && chart.resize());
      suiteBenchmarkCharts.forEach((chart) => chart.resize());
      explorerBenchmarkCharts.forEach((chart) => chart.resize());
    }}

    function activateTab(tabName) {{
      document.querySelectorAll('.tab-btn').forEach((item) => item.classList.toggle('active', item.dataset.tab === tabName));
      document.querySelectorAll('.tab-panel').forEach((item) => item.classList.toggle('active', item.id === tabName));
      if (tabName === 'explorer' && currentModel) {{
        renderModelExplorer(currentModel);
      }}
      if (tabName === 'suite') {{
        destroyChartList(suiteBenchmarkCharts);
        suiteBenchmarkCharts = renderBenchmarkBlocks('suiteBenchmarkCharts', suiteBenchmarkData, 'suite-benchmark');
      }}
      if (tabName === 'compare') {{
        renderAllCompareMetricSections();
      }}
      requestAnimationFrame(() => resizeAllCharts());
    }}

    for (const button of document.querySelectorAll('.tab-btn')) {{
      button.addEventListener('click', () => activateTab(button.dataset.tab));
    }}

    localAccuracyChart = new Chart(document.getElementById('localAccuracyChart'), {{
      type: 'bar',
      data: {{
        labels: localRows.map((row) => row.label),
        datasets: [{{
          label: 'Accuracy %',
          data: localRows.map((row) => row.accuracy),
          backgroundColor: 'rgba(188, 79, 43, 0.82)',
          borderRadius: 8
        }}]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{
          x: {{ ticks: {{ autoSkip: false, maxRotation: 35, minRotation: 35 }} }},
          y: {{ beginAtZero: true, max: 100 }}
        }}
      }}
    }});

    localLatencyChart = new Chart(document.getElementById('localLatencyChart'), {{
      type: 'bar',
      data: {{
        labels: localRows.map((row) => row.label),
        datasets: [{{
          label: 'Avg Latency ms',
          data: localRows.map((row) => row.latency),
          backgroundColor: 'rgba(47, 108, 143, 0.82)',
          borderRadius: 8
        }}]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{
          x: {{ ticks: {{ autoSkip: false, maxRotation: 35, minRotation: 35 }} }},
          y: {{ beginAtZero: true }}
        }}
      }}
    }});

    suiteTpsChart = new Chart(document.getElementById('suiteTpsChart'), {{
      type: 'bar',
      data: {{
        labels: suiteOverviewRows.map((row) => row.label),
        datasets: [{{
          label: 'Output TPS',
          data: suiteOverviewRows.map((row) => row.best_output_tps),
          backgroundColor: 'rgba(47, 108, 143, 0.82)',
          borderRadius: 6
        }}]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{ x: {{ ticks: {{ maxRotation: 35, minRotation: 35 }} }}, y: {{ beginAtZero: true }} }}
      }}
    }});

    suiteLatencyChart = new Chart(document.getElementById('suiteLatencyChart'), {{
      type: 'bar',
      data: {{
        labels: suiteOverviewRows.map((row) => row.label),
        datasets: [{{
          label: 'P50 Latency ms',
          data: suiteOverviewRows.map((row) => row.best_latency),
          backgroundColor: 'rgba(188, 79, 43, 0.82)',
          borderRadius: 6
        }}, {{
          label: 'P95 Latency ms',
          data: suiteOverviewRows.map((row) => row.best_latency_p95),
          backgroundColor: 'rgba(214, 140, 69, 0.78)',
          borderRadius: 6
        }}, {{
          label: 'P99 Latency ms',
          data: suiteOverviewRows.map((row) => row.best_latency_p99),
          backgroundColor: 'rgba(120, 120, 120, 0.78)',
          borderRadius: 6
        }}]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ display: true }} }},
        scales: {{ x: {{ ticks: {{ maxRotation: 35, minRotation: 35 }} }}, y: {{ beginAtZero: true }} }}
      }}
    }});

    suiteReasoningChart = new Chart(document.getElementById('suiteReasoningChart'), {{
      type: 'bar',
      data: {{
        labels: suiteReasoningRows.map((row) => row.model),
        datasets: [{{
          label: 'Reasoning Accuracy %',
          data: suiteReasoningRows.map((row) => row.accuracy),
          backgroundColor: 'rgba(79, 125, 57, 0.82)',
          borderRadius: 6
        }}]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{ x: {{ ticks: {{ maxRotation: 35, minRotation: 35 }} }}, y: {{ beginAtZero: true, max: 100 }} }}
      }}
    }});

    let explorerLocalLatencyChart = null;
    let explorerLocalPredChart = null;
    let explorerSuiteTpsChart = null;
    let explorerSuiteLatencyChart = null;
    let suiteBenchmarkCharts = [];
    let explorerBenchmarkCharts = [];
    let currentModel = modelNames[0] || null;

    function escapeHtml(value) {{
      return String(value ?? '')
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#39;');
    }}

    function setChartState(canvasId, emptyId, hasData, message) {{
      const canvas = document.getElementById(canvasId);
      const empty = document.getElementById(emptyId);
      canvas.style.display = hasData ? 'block' : 'none';
      empty.style.display = hasData ? 'none' : 'block';
      empty.textContent = hasData ? '' : message;
    }}

    function renderMiniStat(label, value) {{
      return `<div class="mini-stat"><div class="label">${{escapeHtml(label)}}</div><div class="value">${{escapeHtml(value)}}</div></div>`;
    }}

    function destroyChartList(charts) {{
      charts.forEach((chart) => chart.destroy());
      charts.length = 0;
    }}

    const palette = [
      'rgba(47, 108, 143, 0.9)',
      'rgba(188, 79, 43, 0.9)',
      'rgba(79, 125, 57, 0.9)',
      'rgba(114, 92, 161, 0.9)',
      'rgba(120, 120, 120, 0.9)',
      'rgba(214, 140, 69, 0.9)'
    ];

    function uniqueNumericValues(rows, key) {{
      return [...new Set(rows.map((row) => Number(row[key])).filter((value) => Number.isFinite(value)))].sort((a, b) => a - b);
    }}

    function benchmarkChartSpec(testName, rows) {{
      const uniqueModels = [...new Set(rows.map((row) => row.model))];
      const concurrencyValues = uniqueNumericValues(rows, 'concurrency');
      const contextValues = uniqueNumericValues(rows, 'context_length');
      const modelName = uniqueModels.find((value) => value) || 'This model';

      if (testName.includes('Concurrency vs Context Length')) {{
        return {{
          mode: 'ordered',
          xKey: 'context_length',
          xLabel: 'Prompt tokens (actual)',
          note: 'Each line is one concurrency level. Compare points within the same line to see how longer prompts change throughput and latency.',
          seriesLabel: (row) => uniqueModels.length > 1
            ? `${{row.model || modelName}} | c${{row.concurrency ?? '?'}}`
            : `Concurrency ${{row.concurrency ?? '?'}}`,
          cards: {{
            tpsTitle: 'Throughput vs Prompt Length',
            tpsNote: 'Aggregate output TPS by prompt length for each concurrency level.',
            p95Title: 'P95 Latency vs Prompt Length',
            p95Note: 'Tail latency at the 95th percentile as prompts get longer.',
            p99Title: 'P99 Latency vs Prompt Length',
            p99Note: 'Worst-case tail latency at the 99th percentile as prompts get longer.'
          }}
        }};
      }}
      if (testName.includes('Multi-turn Conversation')) {{
        return {{
          mode: 'ordered',
          xKey: 'context_length',
          xLabel: 'Conversation turns',
          note: 'Each line is one concurrency level. Moving right shows how performance shifts as the conversation history grows.',
          seriesLabel: (row) => uniqueModels.length > 1
            ? `${{row.model || modelName}} | c${{row.concurrency ?? '?'}}`
            : `Concurrency ${{row.concurrency ?? '?'}}`,
          cards: {{
            tpsTitle: 'Throughput vs Conversation Length',
            tpsNote: 'Aggregate output TPS as the number of turns increases.',
            p95Title: 'P95 Latency vs Conversation Length',
            p95Note: '95th percentile latency as the running conversation becomes longer.',
            p99Title: 'P99 Latency vs Conversation Length',
            p99Note: '99th percentile latency as the running conversation becomes longer.'
          }}
        }};
      }}
      if (testName.includes('Concurrency Scaling') || testName.includes('Reasoning Benchmark')) {{
        return {{
          mode: 'ordered',
          xKey: 'concurrency',
          xLabel: 'Concurrency',
          note: 'Lines show scaling behavior as more requests run at the same time.',
          seriesLabel: (row) => row.model || modelName,
          cards: {{
            tpsTitle: 'Throughput vs Concurrency',
            tpsNote: 'Aggregate output TPS as more requests are served in parallel.',
            p95Title: 'P95 Latency vs Concurrency',
            p95Note: '95th percentile latency as concurrency increases.',
            p99Title: 'P99 Latency vs Concurrency',
            p99Note: '99th percentile latency as concurrency increases.'
          }}
        }};
      }}
      if (testName.includes('Single Q&A Performance')) {{
        return {{
          mode: 'categorical',
          note: 'Bars compare one-shot benchmark performance by model.',
          label: (row) => row.model,
          cards: {{
            tpsTitle: 'One-shot Throughput by Model',
            tpsNote: 'Aggregate output TPS for a single request.',
            latTitle: 'One-shot Latency by Model',
            latNote: 'P50, P95, and P99 latency for a single request.'
          }}
        }};
      }}
      if (contextValues.length > 1) {{
        return {{
          mode: 'ordered',
          xKey: 'context_length',
          xLabel: 'Context length',
          note: 'Ordered x-axis uses context length because that is the main changing variable.',
          seriesLabel: (row) => uniqueModels.length > 1
            ? `${{row.model || modelName}} | c${{row.concurrency ?? '?'}}`
            : `Concurrency ${{row.concurrency ?? '?'}}`,
          cards: {{
            tpsTitle: 'Throughput vs Context Length',
            tpsNote: 'Aggregate output TPS as context length changes.',
            p95Title: 'P95 Latency vs Context Length',
            p95Note: '95th percentile latency as context length changes.',
            p99Title: 'P99 Latency vs Context Length',
            p99Note: '99th percentile latency as context length changes.'
          }}
        }};
      }}
      if (concurrencyValues.length > 1) {{
        return {{
          mode: 'ordered',
          xKey: 'concurrency',
          xLabel: 'Concurrency',
          note: 'Ordered x-axis uses concurrency because that is the main changing variable.',
          seriesLabel: (row) => row.model || modelName,
          cards: {{
            tpsTitle: 'Throughput vs Concurrency',
            tpsNote: 'Aggregate output TPS as more requests run in parallel.',
            p95Title: 'P95 Latency vs Concurrency',
            p95Note: '95th percentile latency as concurrency increases.',
            p99Title: 'P99 Latency vs Concurrency',
            p99Note: '99th percentile latency as concurrency increases.'
          }}
        }};
      }}
      return {{
        mode: 'categorical',
        note: 'Bars compare categorical benchmark rows because there is no clear ordered x-axis.',
        label: (row) => row.model,
        cards: {{
          tpsTitle: 'Throughput by Category',
          tpsNote: 'Best aggregate output TPS for each category.',
          latTitle: 'Latency by Category',
          latNote: 'Best P50, P95, and P99 latency for each category.'
        }}
      }};
    }}

    function aggregateByLabel(rows, labelFn) {{
      const grouped = new Map();
      rows.forEach((row) => {{
        const label = labelFn(row);
        if (!grouped.has(label)) grouped.set(label, []);
        grouped.get(label).push(row);
      }});
      return grouped;
    }}

    function aggregateMetric(values, reducer) {{
      if (!values.length) return null;
      return reducer === 'min' ? Math.min(...values) : Math.max(...values);
    }}

    function buildMetricRows(rows, labelKey, valueKey, reducer = 'max', positiveOnly = false) {{
      return rows
        .map((row) => {{
          const value = Number(row[valueKey]);
          return {{
            label: row[labelKey],
            value,
          }};
        }})
        .filter((row) => Number.isFinite(row.value) && (!positiveOnly || row.value > 0));
    }}

    function buildGroupedMetricRows(rows, metricKey, reducer = 'max', positiveOnly = false) {{
      const grouped = aggregateByLabel(rows, (row) => row.model);
      return Array.from(grouped.entries())
        .map(([label, group]) => {{
          const values = group
            .map((row) => Number(row[metricKey]))
            .filter((value) => Number.isFinite(value) && (!positiveOnly || value > 0));
          return {{
            label,
            value: aggregateMetric(values, reducer),
          }};
        }})
        .filter((row) => row.label && Number.isFinite(row.value));
    }}

    function buildCompareMetricOptions() {{
      const options = [
        {{
          label: 'Local Accuracy (%)',
          note: 'Compares completed local sentiment benchmark accuracy across all models with local runs.',
          unit: '%',
          precision: 2,
          better: 'higher',
          axisLabel: 'Accuracy (%)',
          color: 'rgba(188, 79, 43, 0.82)',
          rows: buildMetricRows(localRows, 'label', 'accuracy')
        }},
        {{
          label: 'Local Average Latency (ms)',
          note: 'Compares average per-row latency from the local sentiment benchmark.',
          unit: 'ms',
          precision: 2,
          better: 'lower',
          axisLabel: 'Average latency (ms)',
          color: 'rgba(47, 108, 143, 0.82)',
          rows: buildMetricRows(localRows, 'label', 'latency')
        }},
        {{
          label: 'Best Suite Output TPS',
          note: 'Uses each model’s highest observed output throughput from the suite summary.',
          unit: 'TPS',
          precision: 2,
          better: 'higher',
          axisLabel: 'Output TPS',
          color: 'rgba(47, 108, 143, 0.82)',
          rows: buildMetricRows(suiteOverviewRows, 'label', 'best_output_tps', 'max', true)
        }},
        {{
          label: 'Best Suite P50 Latency (ms)',
          note: 'Uses each model’s lowest observed median latency from the suite summary.',
          unit: 'ms',
          precision: 2,
          better: 'lower',
          axisLabel: 'P50 latency (ms)',
          color: 'rgba(188, 79, 43, 0.82)',
          rows: buildMetricRows(suiteOverviewRows, 'label', 'best_latency', 'min', true)
        }},
        {{
          label: 'Best Suite P95 Latency (ms)',
          note: 'Uses each model’s lowest observed 95th percentile latency from the suite summary.',
          unit: 'ms',
          precision: 2,
          better: 'lower',
          axisLabel: 'P95 latency (ms)',
          color: 'rgba(214, 140, 69, 0.78)',
          rows: buildMetricRows(suiteOverviewRows, 'label', 'best_latency_p95', 'min', true)
        }},
        {{
          label: 'Best Suite P99 Latency (ms)',
          note: 'Uses each model’s lowest observed 99th percentile latency from the suite summary.',
          unit: 'ms',
          precision: 2,
          better: 'lower',
          axisLabel: 'P99 latency (ms)',
          color: 'rgba(120, 120, 120, 0.78)',
          rows: buildMetricRows(suiteOverviewRows, 'label', 'best_latency_p99', 'min', true)
        }},
        {{
          label: 'Suite Reasoning Accuracy (%)',
          note: 'Compares reasoning accuracy from captured suite IO samples.',
          unit: '%',
          precision: 2,
          better: 'higher',
          axisLabel: 'Reasoning accuracy (%)',
          color: 'rgba(79, 125, 57, 0.82)',
          rows: buildMetricRows(suiteReasoningRows, 'model', 'accuracy')
        }}
      ];

      Object.entries(suiteBenchmarkData).forEach(([testName, rows]) => {{
        options.push(
          {{
            label: `${{testName}}: Best Output TPS`,
            note: `For ${{testName}}, each bar shows the best observed output throughput for that model.`,
            unit: 'TPS',
            precision: 2,
            better: 'higher',
            axisLabel: 'Output TPS',
            color: 'rgba(47, 108, 143, 0.82)',
            rows: buildGroupedMetricRows(rows, 'output_tps', 'max', true)
          }},
          {{
            label: `${{testName}}: Best P50 Latency (ms)`,
            note: `For ${{testName}}, each bar shows the lowest observed median latency for that model.`,
            unit: 'ms',
            precision: 2,
            better: 'lower',
            axisLabel: 'P50 latency (ms)',
            color: 'rgba(188, 79, 43, 0.82)',
            rows: buildGroupedMetricRows(rows, 'latency_p50', 'min', true)
          }},
          {{
            label: `${{testName}}: Best P95 Latency (ms)`,
            note: `For ${{testName}}, each bar shows the lowest observed 95th percentile latency for that model.`,
            unit: 'ms',
            precision: 2,
            better: 'lower',
            axisLabel: 'P95 latency (ms)',
            color: 'rgba(214, 140, 69, 0.78)',
            rows: buildGroupedMetricRows(rows, 'latency_p95', 'min', true)
          }},
          {{
            label: `${{testName}}: Best P99 Latency (ms)`,
            note: `For ${{testName}}, each bar shows the lowest observed 99th percentile latency for that model.`,
            unit: 'ms',
            precision: 2,
            better: 'lower',
            axisLabel: 'P99 latency (ms)',
            color: 'rgba(120, 120, 120, 0.78)',
            rows: buildGroupedMetricRows(rows, 'latency_p99', 'min', true)
          }}
        );
      }});

      return options.filter((option) => option.rows.length);
    }}

    function formatMetricValue(value, unit, precision = 2) {{
      const number = Number(value);
      if (!Number.isFinite(number)) return 'n/a';
      const formatted = number.toFixed(precision);
      return unit ? `${{formatted}} ${{unit}}` : formatted;
    }}

    const compareMetricOptions = buildCompareMetricOptions();

    compareSelectedModels = new Set(
      [...new Set(compareMetricOptions.flatMap((option) => option.rows.map((row) => row.label)))]
    );

    function renderAllCompareMetricSections() {{
      renderCompareModelToggles();
      const container = document.getElementById('compareMetricSections');
      if (!compareMetricOptions.length) {{
        container.innerHTML = '<div class="empty-state">No comparison metrics are available for this report.</div>';
        destroyChartList(compareMetricCharts);
        compareMetricCharts = [];
        return;
      }}

      container.innerHTML = compareMetricOptions.map((option, index) => {{
        const rows = [...option.rows].sort((a, b) =>
          option.better === 'lower' ? a.value - b.value : b.value - a.value
        );
        return `
          <div class="compare-metric-section">
            <div class="compare-metric-head">
              <div>
                <h3>${{escapeHtml(option.label)}}</h3>
                <p id="compareMetricNote-${{index}}"></p>
              </div>
            </div>
            <div class="chart-card">
              <div class="chart-frame tall"><canvas id="compareMetricChart-${{index}}"></canvas></div>
              <div id="compareMetricEmpty-${{index}}" class="empty-state" style="display:none;"></div>
            </div>
          </div>
        `;
      }}).join('');

      destroyChartList(compareMetricCharts);
      compareMetricCharts = new Array(compareMetricOptions.length).fill(null);
      compareMetricOptions.forEach((_, index) => renderCompareMetricChart(index));
    }}

    function renderCompareModelToggles() {{
      const container = document.getElementById('compareModelToggles');
      const modelRows = Array.from(
        new Map(
          compareMetricOptions
            .flatMap((option) => option.rows)
            .map((row) => [row.label, row])
        ).values()
      ).sort((a, b) => a.label.localeCompare(b.label));

      if (!modelRows.length) {{
        container.innerHTML = '';
        return;
      }}

      container.innerHTML = modelRows.map((row) => `
        <button
          type="button"
          class="compare-model-toggle${{compareSelectedModels.has(row.label) ? ' active' : ''}}"
          data-compare-model="${{escapeHtml(row.label)}}"
        >
          ${{escapeHtml(compactModelLabel(row.label))}}
        </button>
      `).join('');

      container.querySelectorAll('.compare-model-toggle').forEach((button) => {{
        button.addEventListener('click', () => {{
          const modelName = button.dataset.compareModel;
          if (compareSelectedModels.has(modelName)) {{
            if (compareSelectedModels.size === 1) {{
              return;
            }}
            compareSelectedModels.delete(modelName);
          }} else {{
            compareSelectedModels.add(modelName);
          }}
          renderCompareModelToggles();
          compareMetricOptions.forEach((_, index) => renderCompareMetricChart(index));
        }});
      }});
    }}

    function renderCompareMetricChart(index) {{
      const option = compareMetricOptions[index];
      const note = document.getElementById(`compareMetricNote-${{index}}`);

      if (compareMetricCharts[index]) {{
        compareMetricCharts[index].destroy();
        compareMetricCharts[index] = null;
      }}

      if (!option) {{
        return;
      }}

      const filteredRows = option.rows.filter((row) => compareSelectedModels.has(row.label));
      const sortedRows = [...filteredRows].sort((a, b) =>
        option.better === 'lower' ? a.value - b.value : b.value - a.value
      );
      const hiddenCount = option.rows.length - sortedRows.length;

      setChartState(
        `compareMetricChart-${{index}}`,
        `compareMetricEmpty-${{index}}`,
        sortedRows.length > 0,
        `No models are currently selected for ${{option.label}}.`
      );

      note.textContent = `${{option.note}} Showing ${{sortedRows.length}} of ${{option.rows.length}} model${{option.rows.length === 1 ? '' : 's'}}${{hiddenCount ? `; ${{hiddenCount}} hidden.` : '.'}}`;

      if (!sortedRows.length) {{
        return;
      }}

      compareMetricCharts[index] = new Chart(document.getElementById(`compareMetricChart-${{index}}`), {{
        type: 'bar',
        data: {{
          labels: sortedRows.map((row) => compactModelLabel(row.label)),
          datasets: [{{
            label: option.label,
            data: sortedRows.map((row) => row.value),
            backgroundColor: option.color,
            borderRadius: 6
          }}]
        }},
        options: {{
          responsive: true,
          maintainAspectRatio: false,
          indexAxis: 'y',
          plugins: {{
            legend: {{ display: false }},
            tooltip: {{
              callbacks: {{
                title: (items) => sortedRows[items[0].dataIndex]?.label || '',
                label: (item) => formatMetricValue(item.raw, option.unit, option.precision)
              }}
            }}
          }},
          scales: {{
            x: {{
              beginAtZero: true,
              title: {{ display: true, text: option.axisLabel || option.label }}
            }},
            y: {{
              ticks: {{ autoSkip: false }}
            }}
          }}
        }}
      }});
    }}

    function buildOrderedSeries(rows, spec, metricKey, reducer) {{
      const grouped = aggregateByLabel(rows, spec.seriesLabel);
      const allX = uniqueNumericValues(rows, spec.xKey);
      const datasets = [];
      Array.from(grouped.entries()).forEach(([label, groupRows], index) => {{
        const byX = new Map();
        groupRows.forEach((row) => {{
          const x = Number(row[spec.xKey]);
          if (!Number.isFinite(x)) return;
          if (!byX.has(x)) byX.set(x, []);
          byX.get(x).push(Number(row[metricKey]));
        }});
        const data = allX.map((x) => {{
          const vals = (byX.get(x) || []).filter((value) => Number.isFinite(value) && value > 0);
          return aggregateMetric(vals, reducer);
        }});
        const color = palette[index % palette.length];
        datasets.push({{
          label,
          data,
          borderColor: color,
          backgroundColor: color.replace('0.9', '0.18'),
          tension: 0.2,
          fill: false,
          pointRadius: 2,
          pointHoverRadius: 4
        }});
      }});
      return {{ labels: allX.map(String), datasets }};
    }}

    function compactModelLabel(label) {{
      return String(label || '')
        .replace(/ Unsloth 4bit/g, ' Unsloth')
        .replace(/-Distill-/g, '-')
        .replace(/ Base$/g, '')
        .replace(/ Fine-Tuned$/g, ' FT')
        .replace(/\\s+/g, ' ')
        .trim();
    }}

    function buildCategoricalBars(rows) {{
      const grouped = aggregateByLabel(rows, (row) => row.model);
      const labels = Array.from(grouped.keys());
      return {{
        labels,
        displayLabels: labels.map((label) => compactModelLabel(label)),
        tps: labels.map((label) => aggregateMetric(grouped.get(label).map((row) => Number(row.output_tps)).filter((value) => Number.isFinite(value)), 'max')),
        p50: labels.map((label) => aggregateMetric(grouped.get(label).map((row) => Number(row.latency_p50 ?? row.latency)).filter((value) => Number.isFinite(value) && value > 0), 'min')),
        p95: labels.map((label) => aggregateMetric(grouped.get(label).map((row) => Number(row.latency_p95)).filter((value) => Number.isFinite(value) && value > 0), 'min')),
        p99: labels.map((label) => aggregateMetric(grouped.get(label).map((row) => Number(row.latency_p99)).filter((value) => Number.isFinite(value) && value > 0), 'min'))
      }};
    }}

    function summarizeSuiteRowsByTest(rows) {{
      const grouped = rows.reduce((acc, row) => {{
        if (!acc[row.test]) acc[row.test] = [];
        acc[row.test].push(row);
        return acc;
      }}, {{}});
      return Object.entries(grouped).map(([test, group]) => {{
        const positive = (key) => group
          .map((row) => Number(row[key]))
          .filter((value) => Number.isFinite(value) && value > 0);
        const out = positive('output_tps');
        const p50 = positive('latency');
        const p95 = positive('latency_p95');
        const p99 = positive('latency_p99');
        return {{
          test,
          output_tps: out.length ? Math.max(...out) : 0,
          latency: p50.length ? Math.min(...p50) : 0,
          latency_p95: p95.length ? Math.min(...p95) : 0,
          latency_p99: p99.length ? Math.min(...p99) : 0,
        }};
      }});
    }}

    function renderBenchmarkBlocks(containerId, payload, prefix) {{
      const container = document.getElementById(containerId);
      const entries = Object.entries(payload || {{}});
      if (!entries.length) {{
        container.innerHTML = '<div class="empty-state">No benchmark-specific suite rows are available.</div>';
        return [];
      }}
      container.innerHTML = entries.map(([testName, rows], index) => {{
        const spec = benchmarkChartSpec(testName, rows);
        const frameClass = testName.includes('Single Q&A Performance') ? 'chart-frame tall' : 'chart-frame';
        const cards = spec.mode === 'ordered'
          ? `
            <div class="chart-card">
              <h3>${{escapeHtml(spec.cards?.tpsTitle || 'Output TPS Trend')}}</h3>
              <p class="chart-note">${{escapeHtml(spec.cards?.tpsNote || '')}}</p>
              <div class="${{frameClass}}"><canvas id="${{prefix}}-tps-${{index}}"></canvas></div>
            </div>
            <div class="chart-card">
              <h3>${{escapeHtml(spec.cards?.p95Title || 'P95 Latency Trend')}}</h3>
              <p class="chart-note">${{escapeHtml(spec.cards?.p95Note || '')}}</p>
              <div class="${{frameClass}}"><canvas id="${{prefix}}-p95-${{index}}"></canvas></div>
            </div>
            <div class="chart-card">
              <h3>${{escapeHtml(spec.cards?.p99Title || 'P99 Latency Trend')}}</h3>
              <p class="chart-note">${{escapeHtml(spec.cards?.p99Note || '')}}</p>
              <div class="${{frameClass}}"><canvas id="${{prefix}}-p99-${{index}}"></canvas></div>
            </div>
          `
          : `
            <div class="chart-card">
              <h3>${{escapeHtml(spec.cards?.tpsTitle || 'Output TPS Comparison')}}</h3>
              <p class="chart-note">${{escapeHtml(spec.cards?.tpsNote || '')}}</p>
              <div class="${{frameClass}}"><canvas id="${{prefix}}-tps-${{index}}"></canvas></div>
            </div>
            <div class="chart-card">
              <h3>${{escapeHtml(spec.cards?.latTitle || 'Latency Percentiles')}}</h3>
              <p class="chart-note">${{escapeHtml(spec.cards?.latNote || '')}}</p>
              <div class="${{frameClass}}"><canvas id="${{prefix}}-lat-${{index}}"></canvas></div>
            </div>
          `;
        return `
        <div class="benchmark-block">
          <h3>${{escapeHtml(testName)}}</h3>
          <p class="benchmark-note">${{escapeHtml(spec.note)}}</p>
          <div class="benchmark-chart-grid">
            ${{cards}}
          </div>
        </div>
      `;
      }}).join('');

      const charts = [];
      entries.forEach(([testName, rows], index) => {{
        const spec = benchmarkChartSpec(testName, rows);
        if (spec.mode === 'ordered') {{
          const tpsSeries = buildOrderedSeries(rows, spec, 'output_tps', 'max');
          const p95Series = buildOrderedSeries(rows, spec, 'latency_p95', 'min');
          const p99Series = buildOrderedSeries(rows, spec, 'latency_p99', 'min');
          const commonOptions = {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ display: true }} }},
            scales: {{
              x: {{ title: {{ display: true, text: spec.xLabel }} }},
              y: {{ beginAtZero: true }}
            }}
          }};
          charts.push(new Chart(document.getElementById(`${{prefix}}-tps-${{index}}`), {{
            type: 'line',
            data: tpsSeries,
            options: {{
              ...commonOptions,
              scales: {{
                x: {{ title: {{ display: true, text: spec.xLabel }} }},
                y: {{ beginAtZero: true, title: {{ display: true, text: 'Output TPS' }} }}
              }}
            }}
          }}));
          charts.push(new Chart(document.getElementById(`${{prefix}}-p95-${{index}}`), {{
            type: 'line',
            data: p95Series,
            options: {{
              ...commonOptions,
              scales: {{
                x: {{ title: {{ display: true, text: spec.xLabel }} }},
                y: {{ beginAtZero: true, title: {{ display: true, text: 'P95 latency (ms)' }} }}
              }}
            }}
          }}));
          charts.push(new Chart(document.getElementById(`${{prefix}}-p99-${{index}}`), {{
            type: 'line',
            data: p99Series,
            options: {{
              ...commonOptions,
              scales: {{
                x: {{ title: {{ display: true, text: spec.xLabel }} }},
                y: {{ beginAtZero: true, title: {{ display: true, text: 'P99 latency (ms)' }} }}
              }}
            }}
          }}));
        }} else {{
          const bars = buildCategoricalBars(rows);
          const horizontal = testName.includes('Single Q&A Performance');
          charts.push(new Chart(document.getElementById(`${{prefix}}-tps-${{index}}`), {{
            type: 'bar',
            data: {{
              labels: horizontal ? bars.displayLabels : bars.labels,
              datasets: [{{
                label: 'Output TPS',
                data: bars.tps,
                backgroundColor: 'rgba(47, 108, 143, 0.82)',
                borderRadius: 6
              }}]
            }},
            options: {{
              responsive: true,
              maintainAspectRatio: false,
              plugins: {{
                legend: {{ display: false }},
                tooltip: horizontal ? {{
                  callbacks: {{
                    title: (items) => bars.labels[items[0].dataIndex] || ''
                  }}
                }} : undefined
              }},
              indexAxis: horizontal ? 'y' : 'x',
              scales: {{
                x: horizontal
                  ? {{ beginAtZero: true, title: {{ display: true, text: 'Output TPS' }} }}
                  : {{ ticks: {{ autoSkip: false, maxRotation: 25, minRotation: 25 }} }},
                y: horizontal
                  ? {{ ticks: {{ autoSkip: false }} }}
                  : {{ beginAtZero: true, title: {{ display: true, text: 'Output TPS' }} }}
              }}
            }}
          }}));
          charts.push(new Chart(document.getElementById(`${{prefix}}-lat-${{index}}`), {{
            type: 'bar',
            data: {{
              labels: horizontal ? bars.displayLabels : bars.labels,
              datasets: [{{
                label: 'P50',
                data: bars.p50,
                backgroundColor: 'rgba(188, 79, 43, 0.82)',
                borderRadius: 6
              }}, {{
                label: 'P95',
                data: bars.p95,
                backgroundColor: 'rgba(214, 140, 69, 0.78)',
                borderRadius: 6
              }}, {{
                label: 'P99',
                data: bars.p99,
                backgroundColor: 'rgba(120, 120, 120, 0.78)',
                borderRadius: 6
              }}]
            }},
            options: {{
              responsive: true,
              maintainAspectRatio: false,
              plugins: {{
                legend: {{ display: true }},
                tooltip: horizontal ? {{
                  callbacks: {{
                    title: (items) => bars.labels[items[0].dataIndex] || ''
                  }}
                }} : undefined
              }},
              indexAxis: horizontal ? 'y' : 'x',
              scales: {{
                x: horizontal
                  ? {{ beginAtZero: true, title: {{ display: true, text: 'Latency (ms)' }} }}
                  : {{ ticks: {{ autoSkip: false, maxRotation: 25, minRotation: 25 }} }},
                y: horizontal
                  ? {{ ticks: {{ autoSkip: false }} }}
                  : {{ beginAtZero: true, title: {{ display: true, text: 'Latency (ms)' }} }}
              }}
            }}
          }}));
        }}
      }});
      return charts;
    }}

    function renderMetadataCards(entry) {{
      const cards = [];
      const localMeta = entry.local && entry.local.runtime_metadata;
      if (localMeta) {{
        const software = Object.entries(localMeta.software || {{}}).map(([name, version]) => `${{name}} ${{version}}`).join(', ');
        const gpu = Array.isArray(localMeta.gpu) ? localMeta.gpu.join('; ') : (localMeta.gpu || 'n/a');
        cards.push(`
          <div class="meta-card">
            <h3>Local Runtime</h3>
            <div><strong>Backend:</strong> ${{escapeHtml(localMeta.backend || 'n/a')}}</div>
            <div><strong>Runner:</strong> ${{escapeHtml(localMeta.runner || 'n/a')}}</div>
            <div><strong>Software:</strong> ${{escapeHtml(software || 'n/a')}}</div>
            <div><strong>GPU:</strong> ${{escapeHtml(gpu)}}</div>
          </div>
        `);
      }} else if (entry.local) {{
        cards.push(`
          <div class="meta-card">
            <h3>Local Runtime</h3>
            <div><strong>Backend:</strong> transformers + peft local inference</div>
            <div><strong>Runner:</strong> benchmark_local_models.py</div>
            <div><strong>Note:</strong> This result was generated before per-run software metadata capture was added.</div>
          </div>
        `);
      }}

      for (const runMeta of entry.suite.metadata || []) {{
        const meta = runMeta.metadata || {{}};
        const software = Object.entries(meta.software || {{}}).map(([name, version]) => `${{name}} ${{version}}`).join(', ');
        const gpu = Array.isArray(meta.gpu) ? meta.gpu.join('; ') : (meta.gpu || 'n/a');
        cards.push(`
          <div class="meta-card">
            <h3>Suite Runtime: ${{escapeHtml(runMeta.run)}}</h3>
            <div><strong>Backend:</strong> ${{escapeHtml(meta.backend || 'n/a')}}</div>
            <div><strong>Runner:</strong> ${{escapeHtml(meta.runner || 'n/a')}}</div>
            <div><strong>Server:</strong> ${{escapeHtml(meta.server_entrypoint || 'n/a')}}</div>
            <div><strong>Software:</strong> ${{escapeHtml(software || 'n/a')}}</div>
            <div><strong>GPU:</strong> ${{escapeHtml(gpu)}}</div>
          </div>
        `);
      }}

      return cards.length ? cards.join('') : '<div class="empty-state">No runtime metadata is available for this model.</div>';
    }}

    function renderSamples(entry) {{
      const samples = [...(entry.samples.local || []), ...(entry.samples.suite || [])].sort((a, b) => {{
        const aPriority = a.test_name === 'Reasoning Benchmark' ? 0 : 1;
        const bPriority = b.test_name === 'Reasoning Benchmark' ? 0 : 1;
        return aPriority - bPriority;
      }});
      if (!samples.length) {{
        return '<div class="empty-state">No IO samples were captured for this model.</div>';
      }}
      return `<div class="sample-grid">${{samples.map((item) => `
        <div class="sample-card">
          <div class="sample-head">
            <span>${{escapeHtml(item.model || 'unknown model')}}</span>
            <span>${{escapeHtml(item.test_name || 'unknown test')}}</span>
          </div>
          <div class="sample-meta">Source: ${{escapeHtml(item.source || 'n/a')}} | Run: ${{escapeHtml(item.run_name || 'n/a')}} | Ref: ${{escapeHtml(item.ref || 'n/a')}} | Latency: ${{escapeHtml(item.latency_ms || 'n/a')}} ms | Status: ${{escapeHtml(item.status || 'n/a')}}</div>
          <div class="sample-block">
            <strong>Input</strong>
            <pre>${{escapeHtml(item.input || 'n/a')}}</pre>
          </div>
          <div class="sample-block">
            <strong>Expected / Metadata</strong>
            <pre>${{escapeHtml(item.meta || 'n/a')}}</pre>
          </div>
          <div class="sample-block output">
            <strong>Output</strong>
            <pre>${{escapeHtml(item.output || 'n/a')}}</pre>
          </div>
        </div>
      `).join('')}}</div>`;
    }}

    function renderErrors(entry) {{
      if (!entry.errors.length) {{
        return '<div class="empty-state">No blocked-state artifact is attached to this model.</div>';
      }}
      return `<div class="sample-grid">${{entry.errors.map((item) => `
        <div class="sample-card">
          <div class="sample-head">
            <span>${{escapeHtml(entry.label)}}</span>
            <span>blocked</span>
          </div>
          <div class="sample-meta">${{escapeHtml(item.model_id || 'n/a')}}</div>
          <div class="sample-block output">
            <strong>Error</strong>
            <pre>${{escapeHtml(item.error || 'n/a')}}</pre>
          </div>
        </div>
      `).join('')}}</div>`;
    }}

    function renderModelExplorer(modelName) {{
      const entry = modelExplorer[modelName];
      if (!entry) {{
        return;
      }}
      currentModel = modelName;
      document.querySelectorAll('.model-tab').forEach((button) => {{
        button.classList.toggle('active', button.dataset.model === modelName);
      }});
      document.getElementById('selectedModelTitle').textContent = `Selected Model: ${{entry.label}}`;

      const summary = [];
      summary.push(renderMiniStat('Declared In Matrix', entry.declared ? 'Yes' : 'No'));
      summary.push(renderMiniStat('Family', entry.family || 'n/a'));
      summary.push(renderMiniStat('Kind', entry.kind || 'n/a'));
      if (entry.local) {{
        summary.push(renderMiniStat('Local Accuracy', `${{entry.local.accuracy.toFixed(1)}}%`));
        summary.push(renderMiniStat('Local Avg Latency', `${{entry.local.avg_latency_ms.toFixed(1)}} ms`));
      }} else {{
        summary.push(renderMiniStat('Local Status', entry.errors.length ? 'Blocked' : 'No local run'));
      }}
      if (entry.reasoning) {{
        summary.push(renderMiniStat('Reasoning Accuracy', `${{entry.reasoning.accuracy.toFixed(1)}}%`));
        summary.push(renderMiniStat('Reasoning Cases', `${{entry.reasoning.correct}} / ${{entry.reasoning.total}}`));
      }} else {{
        summary.push(renderMiniStat('Reasoning Status', 'No reasoning IO'));
      }}
      summary.push(renderMiniStat('Suite Rows', String((entry.suite.rows || []).length)));
      summary.push(renderMiniStat('Suite Runs', String((entry.suite.runs || []).length)));
      document.getElementById('modelSummary').innerHTML = summary.join('');

      const notes = [];
      if (entry.local) {{
        notes.push(`Local benchmark present: ${{entry.local.correct}} / ${{entry.local.labeled_rows}} correct.`);
      }} else if (entry.errors.length) {{
        notes.push('Local benchmark is currently blocked; see the error section below.');
      }} else {{
        notes.push('No local benchmark artifact is attached to this model.');
      }}
      if ((entry.suite.rows || []).length) {{
        notes.push(`vLLM suite coverage is present across ${{entry.suite.runs.length}} run directory entries.`);
      }} else {{
        notes.push('No vLLM suite rows are attached to this model.');
      }}
      if (entry.reasoning) {{
        notes.push(`Reasoning benchmark accuracy: ${{entry.reasoning.correct}} / ${{entry.reasoning.total}} correct.`);
      }}
      document.getElementById('modelStatusNote').textContent = notes.join(' ');

      document.getElementById('modelMetadata').innerHTML = renderMetadataCards(entry);
      document.getElementById('modelSamples').innerHTML = renderSamples(entry);
      document.getElementById('modelErrors').innerHTML = renderErrors(entry);

      const localRows = (entry.local && entry.local.rows) || [];
      const predictedCounts = (entry.local && entry.local.predicted_counts) || {{}};
      const suiteRows = entry.suite.rows || [];
      const suiteRowsByTest = suiteRows.reduce((acc, row) => {{
        if (!acc[row.test]) acc[row.test] = [];
        acc[row.test].push(row);
        return acc;
      }}, {{}});
      const suiteCoverageNotice = document.getElementById('suiteCoverageNotice');
      const suiteTpsCard = document.getElementById('explorerSuiteTpsCard');
      const suiteLatencyCard = document.getElementById('explorerSuiteLatencyCard');

      if (explorerLocalLatencyChart) explorerLocalLatencyChart.destroy();
      if (explorerLocalPredChart) explorerLocalPredChart.destroy();
      if (explorerSuiteTpsChart) explorerSuiteTpsChart.destroy();
      if (explorerSuiteLatencyChart) explorerSuiteLatencyChart.destroy();
      destroyChartList(explorerBenchmarkCharts);

      setChartState('explorerLocalLatencyChart', 'explorerLocalLatencyEmpty', localRows.length > 0, 'No local row-level latency data for this model.');
      setChartState('explorerLocalPredChart', 'explorerLocalPredEmpty', Object.keys(predictedCounts).length > 0, 'No local prediction distribution is available for this model.');
      setChartState('explorerSuiteTpsChart', 'explorerSuiteTpsEmpty', suiteRows.length > 0, 'No suite throughput rows are available for this model.');
      setChartState('explorerSuiteLatencyChart', 'explorerSuiteLatencyEmpty', suiteRows.length > 0, 'No suite latency rows are available for this model.');
      if (suiteRows.length > 0) {{
        suiteCoverageNotice.style.display = 'none';
        suiteCoverageNotice.textContent = '';
        suiteTpsCard.style.display = 'block';
        suiteLatencyCard.style.display = 'block';
        explorerBenchmarkCharts = renderBenchmarkBlocks('explorerBenchmarkCharts', suiteRowsByTest, 'explorer-benchmark');
      }} else {{
        suiteCoverageNotice.style.display = 'block';
        suiteCoverageNotice.textContent = suiteBackedModels.length
          ? `No vLLM suite artifacts are attached to this model. Suite data currently exists for: ${{suiteBackedModels.join(', ')}}.`
          : 'No vLLM suite artifacts are currently available in this report.';
        suiteTpsCard.style.display = 'none';
        suiteLatencyCard.style.display = 'none';
        document.getElementById('explorerBenchmarkCharts').innerHTML = '<div class="empty-state">No benchmark-specific suite charts are available for this model.</div>';
      }}

      if (localRows.length > 0) {{
        explorerLocalLatencyChart = new Chart(document.getElementById('explorerLocalLatencyChart'), {{
          type: 'line',
          data: {{
            labels: localRows.map((row) => `#${{row.line}}`),
            datasets: [{{
              label: 'Latency ms',
              data: localRows.map((row) => row.latency),
              borderColor: 'rgba(47, 108, 143, 0.95)',
              backgroundColor: 'rgba(47, 108, 143, 0.14)',
              fill: true,
              tension: 0.18,
              pointRadius: 1.5,
              pointHoverRadius: 4
            }}]
          }},
          options: {{
            responsive: true,
            maintainAspectRatio: false,
            scales: {{
              x: {{ ticks: {{ autoSkip: true, maxTicksLimit: 16, maxRotation: 0 }} }},
              y: {{ beginAtZero: true }}
            }}
          }}
        }});
      }}

      if (Object.keys(predictedCounts).length > 0) {{
        explorerLocalPredChart = new Chart(document.getElementById('explorerLocalPredChart'), {{
          type: 'bar',
          data: {{
            labels: Object.keys(predictedCounts),
            datasets: [{{
              label: 'Predictions',
              data: Object.values(predictedCounts),
              backgroundColor: [
                'rgba(79, 125, 57, 0.82)',
                'rgba(188, 79, 43, 0.82)',
                'rgba(47, 108, 143, 0.82)',
                'rgba(90, 90, 90, 0.72)'
              ],
              borderRadius: 6
            }}]
          }},
          options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ display: false }} }},
            scales: {{ y: {{ beginAtZero: true, ticks: {{ precision: 0 }} }} }}
          }}
        }});
      }}

      if (suiteRows.length > 0) {{
        const suiteSummaryRows = summarizeSuiteRowsByTest(suiteRows);
        const labels = suiteSummaryRows.map((row) => row.test);
        explorerSuiteTpsChart = new Chart(document.getElementById('explorerSuiteTpsChart'), {{
          type: 'bar',
          data: {{
            labels,
            datasets: [{{
              label: 'Output TPS',
              data: suiteSummaryRows.map((row) => row.output_tps),
              backgroundColor: 'rgba(47, 108, 143, 0.82)',
              borderRadius: 6
            }}]
          }},
          options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ display: false }} }},
            indexAxis: 'y',
            scales: {{
              x: {{ beginAtZero: true }},
              y: {{ ticks: {{ autoSkip: false }} }}
            }}
          }}
        }});

        explorerSuiteLatencyChart = new Chart(document.getElementById('explorerSuiteLatencyChart'), {{
          type: 'bar',
          data: {{
            labels,
            datasets: [{{
              label: 'P50 Latency ms',
              data: suiteSummaryRows.map((row) => row.latency),
              backgroundColor: 'rgba(188, 79, 43, 0.82)',
              borderRadius: 6
            }}, {{
              label: 'P95 Latency ms',
              data: suiteSummaryRows.map((row) => row.latency_p95),
              backgroundColor: 'rgba(214, 140, 69, 0.78)',
              borderRadius: 6
            }}, {{
              label: 'P99 Latency ms',
              data: suiteSummaryRows.map((row) => row.latency_p99),
              backgroundColor: 'rgba(120, 120, 120, 0.78)',
              borderRadius: 6
            }}]
          }},
          options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ display: true }} }},
            indexAxis: 'y',
            scales: {{
              x: {{ beginAtZero: true }},
              y: {{ ticks: {{ autoSkip: false }} }}
            }}
          }}
        }});
      }}
    }}

    document.querySelectorAll('.model-tab').forEach((button) => {{
      button.addEventListener('click', () => renderModelExplorer(button.dataset.model));
    }});
    window.addEventListener('resize', () => resizeAllCharts());
    activateTab('overview');
  </script>
</body>
</html>
"""

    output_file.write_text(html_content, encoding="utf-8")
    print(f"Unified report saved to: {output_file}")


def main():
    base_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "benchmark_results"
    output_file = Path(sys.argv[2]) if len(sys.argv) > 2 else base_dir / "unified_report.html"
    generate_report(base_dir, output_file)


if __name__ == "__main__":
    main()
