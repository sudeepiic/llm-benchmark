#!/usr/bin/env python3
"""
Generate an HTML comparison report for local model benchmark results.
"""

import json
import sys
from datetime import datetime
from pathlib import Path


def load_results(results_dir: Path):
    results = []
    errors = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name == "manifest.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if path.name.endswith(".error.json") or "error" in data:
            errors.append(data)
        else:
            results.append(data)
    return results, errors


def build_family_rows(results):
    families = {}
    for item in results:
        family = families.setdefault(item["family"], {})
        family[item["kind"]] = item

    rows = []
    worth = []
    not_worth = []
    for family, data in sorted(families.items()):
        base = data.get("base")
        adapter = data.get("adapter")
        if not base and not adapter:
            continue
        base_acc = base["accuracy"] if base else None
        adapter_acc = adapter["accuracy"] if adapter else None
        delta = None
        recommendation = "No adapter result"
        if base_acc is not None and adapter_acc is not None:
            delta = adapter_acc - base_acc
            if delta >= 0.05:
                recommendation = "Worth fine-tuning"
                worth.append((delta, family, base, adapter))
            elif delta <= -0.02:
                recommendation = "Do not fine-tune"
                not_worth.append((delta, family, base, adapter))
            else:
                recommendation = "No meaningful gain"
        rows.append(
            {
                "family": family,
                "base": base,
                "adapter": adapter,
                "delta": delta,
                "recommendation": recommendation,
            }
        )
    worth.sort(key=lambda item: item[0], reverse=True)
    not_worth.sort(key=lambda item: item[0])
    return rows, worth, not_worth


def render_family_rows(rows):
    html_rows = []
    for row in rows:
        base = row["base"]
        adapter = row["adapter"]
        delta = row["delta"]
        html_rows.append(
            f"""
            <tr>
                <td><strong>{row['family']}</strong></td>
                <td>{base['label'] if base else 'n/a'}</td>
                <td>{f"{base['accuracy'] * 100:.1f}%" if base else 'n/a'}</td>
                <td>{adapter['label'] if adapter else 'n/a'}</td>
                <td>{f"{adapter['accuracy'] * 100:.1f}%" if adapter else 'n/a'}</td>
                <td>{f"{delta * 100:+.1f}%" if delta is not None else 'n/a'}</td>
                <td>{row['recommendation']}</td>
            </tr>
            """
        )
    return "".join(html_rows)


def render_recommendation_list(items, empty_message):
    if not items:
        return f"<p>{empty_message}</p>"
    lines = []
    for delta, family, base, adapter in items:
        lines.append(
            f"<p><strong>{family}</strong>: {base['label']} {base['accuracy'] * 100:.1f}% -> {adapter['label']} {adapter['accuracy'] * 100:.1f}% ({delta * 100:+.1f}%)</p>"
        )
    return "".join(lines)


def render_table_rows(results):
    rows = []
    for item in sorted(results, key=lambda x: x["accuracy"], reverse=True):
        rows.append(
            f"""
            <tr>
                <td><strong>{item['label']}</strong></td>
                <td>{item['kind']}</td>
                <td>{item['family']}</td>
                <td>{item['correct']} / {item['labeled_rows']}</td>
                <td>{item['accuracy'] * 100:.1f}%</td>
                <td>{item['avg_latency_ms']:.1f}</td>
                <td>{item['runtime_seconds']:.1f}</td>
                <td>{item['predicted_counts'].get('Unknown', 0)}</td>
                <td>{item.get('notes', '')}</td>
            </tr>
            """
        )
    return "".join(rows)


def render_wrong_examples(results):
    blocks = []
    for item in sorted(results, key=lambda x: x["accuracy"], reverse=True):
        samples = item["wrong"][:5]
        sample_html = ""
        for sample in samples:
            sample_html += f"""
            <div class="sample">
                <div><strong>Line:</strong> {sample['line']}</div>
                <div><strong>Expected:</strong> {sample['expected']}</div>
                <div><strong>Predicted:</strong> {sample['predicted']}</div>
                <pre>{sample['generated'][:1000]}</pre>
            </div>
            """
        blocks.append(
            f"""
            <section class="model-block">
                <h3>{item['label']}</h3>
                <p>Accuracy: {item['accuracy'] * 100:.1f}% | Unknown predictions: {item['predicted_counts'].get('Unknown', 0)}</p>
                {sample_html or '<p>No wrong examples captured.</p>'}
            </section>
            """
        )
    return "".join(blocks)


def render_runtime_metadata(results):
    cards = []
    for item in sorted(results, key=lambda x: x["label"]):
        metadata = item.get("runtime_metadata")
        if not metadata:
            continue
        software = metadata.get("software", {})
        gpu = metadata.get("gpu", {})
        software_text = ", ".join(
            f"{name} {version}" for name, version in sorted(software.items())
        ) or "n/a"
        gpu_text = gpu.get("name", "n/a") if isinstance(gpu, dict) else str(gpu)
        cards.append(
            f"""
            <div class="sample">
              <div><strong>{item['label']}</strong></div>
              <div><strong>Backend:</strong> {metadata.get('backend', 'n/a')}</div>
              <div><strong>Runner:</strong> {metadata.get('runner', 'n/a')}</div>
              <div><strong>Software:</strong> {software_text}</div>
              <div><strong>GPU:</strong> {gpu_text}</div>
            </div>
            """
        )
    if cards:
        return "".join(cards)
    if results:
        return (
            "<p>Runtime metadata was not captured in the older result JSON files. "
            "These local benchmarks were run through `benchmark_local_models.py` using local Transformers-based inference.</p>"
        )
    return "<p>No runtime metadata found.</p>"


def generate_report(results_dir: Path, output_file: Path):
    results, errors = load_results(results_dir)
    family_rows, worth, not_worth = build_family_rows(results)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Local Model Benchmark Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 0; background: #f5f5f7; color: #222; }}
    .wrap {{ max-width: 1400px; margin: 0 auto; padding: 32px; }}
    .hero {{ background: #fff; color: #111827; padding: 24px 32px; border-radius: 12px; border: 1px solid #d1d5db; box-shadow: 0 10px 24px rgba(15,23,42,0.08); }}
    .hero p {{ color: #6b7280; }}
    .card {{ background: #fff; border-radius: 12px; padding: 24px; margin-top: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e5e7eb; text-align: left; vertical-align: top; }}
    th {{ background: #eef2f7; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }}
    .stat {{ background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
    .stat .value {{ font-size: 28px; font-weight: 700; }}
    .model-block {{ margin-bottom: 28px; }}
    .sample {{ background: #f8fafc; border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; margin: 12px 0; }}
    pre {{ white-space: pre-wrap; word-break: break-word; margin: 8px 0 0; font-size: 13px; }}
    .error {{ color: #991b1b; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>Local Sentiment Benchmark Report</h1>
      <p>Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
      <p>Results directory: {results_dir}</p>
    </div>

    <div class="grid" style="margin-top:24px;">
      <div class="stat">
        <div class="value">{len(results)}</div>
        <div>Successful model runs</div>
      </div>
      <div class="stat">
        <div class="value">{max((r['accuracy'] for r in results), default=0) * 100:.1f}%</div>
        <div>Best accuracy</div>
      </div>
      <div class="stat">
        <div class="value">{sum(1 for r in results if r['kind'] == 'adapter')}</div>
        <div>Fine-tuned models</div>
      </div>
      <div class="stat">
        <div class="value">{sum(1 for r in results if r['kind'] == 'base')}</div>
        <div>Base models</div>
      </div>
    </div>

    <div class="card">
      <h2>Backend And Software</h2>
      {render_runtime_metadata(results)}
    </div>

    <div class="card">
      <h2>Summary Table</h2>
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Kind</th>
            <th>Family</th>
            <th>Score</th>
            <th>Accuracy</th>
            <th>Avg Latency (ms)</th>
            <th>Total Runtime (s)</th>
            <th>Unknown</th>
            <th>Notes</th>
          </tr>
        </thead>
        <tbody>
          {render_table_rows(results)}
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>Fine-Tuning Decisions</h2>
      <div class="grid">
        <div>
          <h3>Worth Fine-Tuning</h3>
          {render_recommendation_list(worth, "No family currently shows a meaningful gain from fine-tuning.")}
        </div>
        <div>
          <h3>Do Not Fine-Tune</h3>
          {render_recommendation_list(not_worth, "No family currently shows a clear regression after fine-tuning.")}
        </div>
      </div>
      <table style="margin-top:20px;">
        <thead>
          <tr>
            <th>Family</th>
            <th>Base Model</th>
            <th>Base Accuracy</th>
            <th>Fine-Tuned Model</th>
            <th>Fine-Tuned Accuracy</th>
            <th>Delta</th>
            <th>Recommendation</th>
          </tr>
        </thead>
        <tbody>
          {render_family_rows(family_rows)}
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>Wrong Prediction Samples</h2>
      {render_wrong_examples(results)}
    </div>

    <div class="card">
      <h2>Run Errors</h2>
      {"".join(f"<p class='error'><strong>{e.get('label', e.get('model_id'))}:</strong> {e.get('error')}</p>" for e in errors) or "<p>No run errors.</p>"}
    </div>
  </div>
</body>
</html>
"""

    output_file.write_text(html, encoding="utf-8")
    print(f"Saved report to {output_file}")


def main():
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "/home/syd/vllm-benchmarks/benchmark_results/local_sentiment"
    )
    output_file = Path(sys.argv[2]) if len(sys.argv) > 2 else results_dir / "local_model_report.html"
    generate_report(results_dir, output_file)


if __name__ == "__main__":
    main()
